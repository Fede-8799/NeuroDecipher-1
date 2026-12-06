"""Resumable, label-free EM-style training for the Lineare B adapter."""

import random
from dataclasses import asdict, dataclass

import numpy as np
import torch

from mit2019.flow import distance_matrix, flow_round, lexical_costs, solve_global_flow, uniform_flow, update_flow
from mit2019.objective import flow_objective


@dataclass(frozen=True)
class Schedule:
    rounds: int
    epochs_per_round: int
    final_demand: int
    increment: int
    warmup_rounds: int
    known_batch_size: int = 0
    source_chunk_size: int = 8
    learning_rate: float = 5e-3
    lag_mode: str = "lag2"

    def __post_init__(self):
        if min(self.rounds, self.epochs_per_round, self.final_demand, self.increment,
               self.warmup_rounds, self.source_chunk_size) < 1:
            raise ValueError("Expected strictly positive round and chunk parameters")
        if self.known_batch_size < 0 or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Invalid batch size or learning rate")
        if self.lag_mode not in ("off", "lag1", "lag2"):
            raise ValueError("Invalid lag mode")


def reset_parameters(model):
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim >= 2 and param.numel():
                torch.nn.init.xavier_uniform_(param)
            elif param.ndim == 1:
                # The TACL convolutions have no LSTM forget gates.
                param.zero_()


class FlowTraining:
    def __init__(self, model, glyph_ids, lengths, forms, schedule, seed):
        self.model, self.glyph_ids, self.lengths, self.forms = model, glyph_ids, lengths, forms
        self.schedule = schedule
        self.batch_size = schedule.known_batch_size or len(forms)
        self.flow = uniform_flow(len(lengths), len(forms), schedule.final_demand)
        self.sampler = torch.Generator().manual_seed(seed)
        self.solver_rng = random.Random(seed)
        self.optimizer = self._reset()
        self.rounds_done = self.epochs_done = self.updates = 0
        self.pending_batches = []
        self.history = []
        self.distances = None

    def _reset(self):
        reset_parameters(self.model)
        return torch.optim.Adam(self.model.parameters(), lr=self.schedule.learning_rate)

    def _score_blocks(self):
        for glyph_ids, lengths in zip(self.glyph_ids.split(self.schedule.source_chunk_size),
                                     self.lengths.split(self.schedule.source_chunk_size)):
            yield self.model.score_words(glyph_ids, lengths, self.schedule.lag_mode)

    @torch.no_grad()
    def _score(self):
        blocks = list(self._score_blocks())
        return (torch.cat([part.log_probs for part in blocks]),
                torch.cat([part.source_penalties for part in blocks]).sum())

    def _differentiate_objective(self, columns, flow):
        # First differentiate the objective on the small table of model outputs.
        # Then replay each DP block with the same dropout RNG, accumulating its
        # exact vector-Jacobian product without retaining the whole DP graph.
        rng = torch.get_rng_state()
        logs, alignment = self._score()
        logs.requires_grad_()
        alignment.requires_grad_()
        loss, nll, reg = flow_objective(logs[:, columns], flow.to(logs), alignment)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite flow-conditioned objective")
        score_gradient, penalty_gradient = torch.autograd.grad(loss, (logs, alignment))
        torch.set_rng_state(rng)
        offset = 0
        for part in self._score_blocks():
            end = offset + len(part.log_probs)
            torch.autograd.backward((part.log_probs, part.source_penalties.sum()),
                                    (score_gradient[offset:end], penalty_gradient))
            offset = end
        return loss, nll, reg

    def _update(self):
        if not self.pending_batches:
            indices = (torch.arange(len(self.forms)) if self.batch_size >= len(self.forms)
                       else torch.randperm(len(self.forms), generator=self.sampler))
            self.pending_batches = list(indices.split(self.batch_size))

        columns = self.pending_batches.pop(0)
        flow = torch.from_numpy(self.flow[:, columns.numpy()])
        if flow.sum() > 0:
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss, nll, reg = self._differentiate_objective(columns, flow)
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0, error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
            print(f"update={self.updates} round={self.rounds_done + 1} epoch={self.epochs_done + 1}"
                  f" loss={loss.item():.8g} nll={nll.item():.8g} alignment={reg.item():.8g}"
                  f" grad_norm={norm.item():.8g}", flush=True)
        if not self.pending_batches:
            self.epochs_done += 1

    @torch.no_grad()
    def _update_flow(self):
        self.model.eval()
        next_round = self.rounds_done + 1
        demand, use_edit = flow_round(next_round, self.schedule.increment,
                                      self.schedule.final_demand, self.schedule.warmup_rounds)
        if use_edit and self.distances is None:
            self.distances = distance_matrix(self.forms)
        scores, _ = self._score()
        log_probs = scores.double().numpy()
        # Recover normalized probabilities in float64 for the exact expectation.
        log_probs -= np.logaddexp.reduce(log_probs, axis=1, keepdims=True)
        costs = lexical_costs(log_probs, self.distances if use_edit else None)
        costs[~np.isfinite(log_probs)] = np.inf
        hard, diagnostics = solve_global_flow(costs, demand, self.solver_rng)
        self.flow = update_flow(self.flow, hard)
        self.history.append(dict(diagnostics, round=next_round, use_edit=use_edit))
        self.rounds_done = next_round
        self.epochs_done = 0
        if self.rounds_done < self.schedule.rounds:
            self.optimizer = self._reset()
        print(f"flow={self.history[-1]}", flush=True)

    def run(self, save, until_update=None):
        while self.rounds_done < self.schedule.rounds:
            if until_update is not None and self.updates >= until_update:
                return
            if self.epochs_done < self.schedule.epochs_per_round:
                self._update()
            else:
                self._update_flow()
            save()

    def state_dict(self):
        return {
            "schedule": asdict(self.schedule),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "flow": self.flow,
            "rounds_done": self.rounds_done,
            "epochs_done": self.epochs_done,
            "updates": self.updates,
            "pending_batches": self.pending_batches,
            "history": self.history,
            "solver_rng": self.solver_rng.getstate(),
            "sampler_rng": self.sampler.get_state(),
            "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state()),
        }

    def load_state_dict(self, state):
        if state["schedule"] != asdict(self.schedule):
            raise ValueError("Checkpoint schedule mismatch")
        flow = state["flow"]
        if (flow.shape != self.flow.shape or not np.isfinite(flow).all()
                or (flow < 0).any() or (flow.sum(axis=0) > 1.000001).any()
                or (flow.sum(axis=1) > 1.000001).any()):
            raise ValueError("Invalid checkpoint flow")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.flow = flow
        self.rounds_done = state["rounds_done"]
        self.epochs_done = state["epochs_done"]
        self.updates = state["updates"]
        self.pending_batches = state["pending_batches"]
        self.history = state["history"]
        self.solver_rng.setstate(state["solver_rng"])
        self.sampler.set_state(state["sampler_rng"])
        python_rng, numpy_rng, torch_rng = state["rng"]
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
