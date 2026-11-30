# Trainer reproducibility diagnosis

Date: 2026-11-30. Original MIT source, corpus, hyperparameters, and OR-Tools solver were left unchanged.

## Finding

The first divergence is in the first M-step, not during checkpoint restoration. In stage-boundary snapshots, both paths enter that M-step with identical model weights, optimizer state, RNG state, flow matrix, batch order, and trainer counters. On leaving the M-step, `encoder.weight_ih_l0` first differs by up to `2.4959445e-7`; Adam state differs as a consequence. The same multi-thread run setup also produces different final weights in two independent continuous runs, so the mismatch is not caused by a missing resume field.

Repeated continuous runs and the resume path are bitwise identical when run with one CPU thread. The requested one-thread plus PyTorch deterministic-algorithm configuration also passes both twin-run and interrupted/resumed comparisons. This isolates the observed cause to nondeterministic floating-point execution in the multi-thread CPU training step (gradient/update accumulation), whose small first-step differences grow during later optimization. No numerical tolerance was relaxed.

## State checks

- Python, NumPy, and PyTorch CPU RNG snapshots match at corresponding stage boundaries; CUDA RNG is not applicable in this CPU-only environment. The final uninterrupted and resumed checkpoints also have identical RNG states.
- Adam is identical on entry to the first M-step. Its later difference follows the first model-weight difference; it is bitwise identical in deterministic interrupted/resumed runs.
- The solver-produced flow/assignment matrix is bitwise identical at all compared boundaries. The `PYTHONHASHSEED=0` launch setting fixes Python hash iteration across processes; OR-Tools returned the same assignment for the compared runs. This is an observed result for this fixed workload, not a claim about all OR-Tools workloads. No solver replacement was used.
- Exact known-word batch order is identical in corresponding M-steps.
- Round, stage, epoch, and completion counters match at every compared boundary.

## Controlled comparison results

| Run condition | Result |
|---|---|
| Two continuous runs, 2 CPU threads, default algorithms | FAIL: weights differ; final flow and RNG equal |
| Two continuous runs, 1 CPU thread, deterministic algorithms enabled | PASS: full checkpoints equal |
| Interrupted/resumed versus continuous, 1 CPU thread, deterministic algorithms enabled | PASS: all compared checkpoint fields equal |
| Two continuous runs, 1 CPU thread, default algorithm setting | PASS: full checkpoints equal |
| Updated `bash smoke.sh` | PASS |

The infrastructure change adds explicit thread and deterministic-algorithm controls to `run.py` / `launch_resumable.py`, records opt-in stage snapshots, and runs the smoke gate deterministically with one CPU thread. No MIT package source, data, solver, or hyperparameter was edited. The 1,500-epoch run was not started.
