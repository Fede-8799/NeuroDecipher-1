"""The 2019 round schedule and global flow; cost construction uses TACL scores."""


import numpy as np
from ortools.graph.python import min_cost_flow
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein


def uniform_flow(source_count, known_count, final_demand):
    if not 1 <= final_demand <= min(source_count, known_count):
        raise ValueError("Final demand must fit both unpaired vocabularies")
    return np.full((source_count, known_count), final_demand / (source_count * known_count))


def flow_round(completed_rounds, increment, final_demand, warmup_rounds):
    demand = min(completed_rounds * increment, final_demand)
    use_edit = completed_rounds + 1 > warmup_rounds
    return demand, use_edit


def distance_matrix(forms):
    """Exact normalized Levenshtein over the native IPA units of known words."""
    edits = process.cdist(forms, forms, scorer=Levenshtein.distance, dtype=np.float64)
    lengths = np.array(list(map(len, forms)))
    return edits / (np.minimum.outer(lengths, lengths) + 1)


def lexical_costs(log_probs, distances=None):
    if distances is None:
        return -log_probs
    # Exact expectation for q(y|x) on its complete lexical support.
    # A candidate appears exactly once, including its zero self-distance.
    return np.exp(log_probs) @ distances


def _solve_global_graph(costs, selected, demand):
    rows, columns = costs.shape
    solver = min_cost_flow.SimpleMinCostFlow()
    source, sink = rows + columns, rows + columns + 1
    for i in range(rows):
        solver.add_arc_with_capacity_and_unit_cost(source, i, 1, 0)
    for j in selected:
        solver.add_arc_with_capacity_and_unit_cost(rows + int(j), sink, 1, 0)
    sources, target_offsets = np.nonzero(np.isfinite(costs[:, selected]))
    targets = selected[target_offsets]
    if not len(sources):
        return None
    units = np.trunc(costs[sources, targets] * 100).astype(np.int64)
    arcs = solver.add_arcs_with_capacity_and_unit_cost(
        sources, rows + targets, np.ones(len(sources), dtype=np.int64), units)
    solver.set_node_supply(source, demand)
    solver.set_node_supply(sink, -demand)
    status = solver.solve()
    if status == solver.INFEASIBLE:
        return None
    if status != solver.OPTIMAL:
        raise RuntimeError(f"OR-Tools returned {status}")
    flow = np.zeros_like(costs)
    flow[sources, targets] = solver.flows(arcs)
    if flow.sum() != demand or (flow.sum(axis=0) > 1).any() or (flow.sum(axis=1) > 1).any():
        raise RuntimeError("OR-Tools returned flow inconsistent with demand or capacities")
    return flow


def solve_global_flow(costs, demand, random_generator, top_k=5):
    """Global union of five quantized low-cost candidates, then unit capacity."""
    rows, columns = costs.shape
    if not 1 <= demand <= min(rows, columns) or not 1 <= top_k:
        raise ValueError("Unexpected demand or candidate count")
    if np.isnan(costs).any() or np.isneginf(costs).any() or (costs < 0).any():
        raise ValueError("Expected nonnegative costs or positive infinity")
    union = set()
    integer_costs = np.trunc(costs * 100)
    # Stable ties and stable node order are needed for deterministic replay.
    for row in integer_costs:
        finite = np.flatnonzero(np.isfinite(row))
        best = finite[np.argsort(row[finite], kind="stable")[:top_k]]
        union.update(best.tolist())
    before = len(union)
    if before < demand:
        union.update(random_generator.sample(sorted(set(range(columns)) - union), demand - before))
    selected = np.array(sorted(union), dtype=np.int64)
    flow = _solve_global_graph(costs, selected, demand)
    fallback = flow is None and len(selected) < columns
    if fallback:
        # Unlike the public generator, native DP can rule out specific edges.
        # Retry on every reachable edge at the same demand before reporting failure.
        flow = _solve_global_graph(costs, np.arange(columns), demand)
    if flow is None:
        raise RuntimeError(f"No feasible matching of demand {demand} on the full graph")
    return flow, {
        "demand": demand,
        "candidate_union": before,
        "supplemented": len(selected) - before,
        "full_graph_fallback": fallback,
        "mean_cost": float(costs[flow > 0].mean()),
    }


def update_flow(previous, hard, momentum=0.9):
    return momentum * previous + (1.0 - momentum) * hard
