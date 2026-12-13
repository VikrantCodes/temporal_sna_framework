"""Topology-aware temporal digital-twin experiment for historical event replay.

This module maintains evolving graph state, forecasts next-window structural metrics
from past states, chooses a forecast strategy using validation only, evaluates it on
chronological test windows, and runs isolated graph-copy what-if scenarios. It is a
research twin, not a production twin or causal intervention guarantee.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

METRIC_COLUMNS = [
    "window_event_count", "window_unique_nodes", "window_unique_edges",
    "window_density", "window_reciprocity", "window_average_degree",
    "window_degree_gini", "window_triangle_density",
    "cumulative_node_count", "cumulative_edge_count",
    "node_churn_rate", "edge_churn_rate", "largest_weak_component_fraction",
]


def _gini(values) -> float:
    x = np.asarray(list(values), dtype=float)
    if not len(x):
        return 0.0
    x = np.sort(np.maximum(x, 0.0))
    total = float(x.sum())
    if total <= 0:
        return 0.0
    n = len(x)
    return float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * total)) - (n + 1) / n)


def _graph_metrics(graph, event_count: int) -> dict[str, float]:
    import networkx as nx
    G = graph
    nodes, edges = G.number_of_nodes(), G.number_of_edges()
    density = float(nx.density(G)) if nodes > 1 else 0.0
    try:
        reciprocity = float(nx.reciprocity(G) or 0.0) if G.is_directed() and edges else (1.0 if edges else 0.0)
    except Exception:
        reciprocity = 0.0
    in_degrees = [float(v) for _, v in G.in_degree()] if G.is_directed() else [float(v) for _, v in G.degree()]
    out_degrees = [float(v) for _, v in G.out_degree()] if G.is_directed() else in_degrees
    degrees = [float(v) for _, v in G.degree()]
    undirected = G.to_undirected(as_view=False) if G.is_directed() else G.copy()
    largest_fraction = 0.0
    if undirected.number_of_nodes():
        largest = max((len(c) for c in nx.connected_components(undirected)), default=0)
        largest_fraction = largest / max(undirected.number_of_nodes(), 1)
    triangle_density = 0.0
    if 2 < undirected.number_of_nodes() <= 800:
        triangles = float(sum(nx.triangles(undirected).values()) / 3.0)
        n = undirected.number_of_nodes()
        possible = n * (n - 1) * (n - 2) / 6.0
        triangle_density = triangles / possible if possible else 0.0
    return {
        "window_event_count": float(event_count),
        "window_unique_nodes": float(nodes),
        "window_unique_edges": float(edges),
        "window_density": density,
        "window_reciprocity": reciprocity,
        "window_average_degree": float(np.mean(degrees)) if degrees else 0.0,
        "window_degree_gini": _gini(degrees),
        "window_triangle_density": float(triangle_density),
        "largest_weak_component_fraction": float(largest_fraction),
    }


def _build_states(events: list[Any], window_seconds: int, max_windows: int | None = None):
    import networkx as nx
    if not events:
        raise ValueError("No events were supplied to the topology twin")
    if window_seconds < 1:
        raise ValueError("window_seconds must be positive")
    ordered = sorted(events, key=lambda event: event.timestamp)
    first_ts = ordered[0].timestamp.timestamp()
    last_ts = ordered[-1].timestamp.timestamp()
    first_aligned = math.floor(first_ts / window_seconds) * window_seconds
    last_aligned = math.floor(last_ts / window_seconds) * window_seconds
    total_windows = int((last_aligned - first_aligned) // window_seconds) + 1
    if max_windows is not None:
        total_windows = min(total_windows, int(max_windows))
    if total_windows < 1:
        raise ValueError("No windows available for topology twin")
    window_edges: list[list[tuple[str, str, float]]] = [[] for _ in range(total_windows)]
    window_event_count = np.zeros(total_windows, dtype=int)
    for event in ordered:
        index = int((event.timestamp.timestamp() - first_aligned) // window_seconds)
        if 0 <= index < total_windows:
            window_edges[index].append((str(event.source_node), str(event.target_node), float(getattr(event, "weight", 1.0) or 1.0)))
            window_event_count[index] += 1

    cumulative = nx.DiGraph()
    previous_edges: set[tuple[str, str]] = set()
    previous_nodes: set[str] = set()
    rows: list[dict[str, Any]] = []
    last_window_graph = nx.DiGraph()
    for idx in range(total_windows):
        current = nx.DiGraph()
        for u, v, weight in window_edges[idx]:
            current.add_edge(u, v, weight=float(current.get_edge_data(u, v, {}).get("weight", 0.0)) + weight)
            cumulative.add_edge(u, v, weight=float(cumulative.get_edge_data(u, v, {}).get("weight", 0.0)) + weight)
        node_set = set(current.nodes())
        edge_set = set(current.edges())
        union_edges = previous_edges | edge_set
        union_nodes = previous_nodes | node_set
        metrics = _graph_metrics(current, int(window_event_count[idx]))
        metrics.update({
            "cumulative_node_count": float(cumulative.number_of_nodes()),
            "cumulative_edge_count": float(cumulative.number_of_edges()),
            "node_churn_rate": float(len(previous_nodes ^ node_set) / len(union_nodes)) if union_nodes else 0.0,
            "edge_churn_rate": float(len(previous_edges ^ edge_set) / len(union_edges)) if union_edges else 0.0,
            "window_index": idx,
            "window_start_utc": pd.to_datetime(first_aligned + idx * window_seconds, unit="s", utc=True).isoformat(),
        })
        rows.append(metrics)
        previous_edges, previous_nodes = edge_set, node_set
        last_window_graph = current
    return pd.DataFrame(rows), cumulative, last_window_graph, {
        "window_seconds": int(window_seconds),
        "n_windows": int(total_windows),
        "source_event_count": int(len(ordered)),
        "event_count_used": int(window_event_count.sum()),
        "start_utc": pd.to_datetime(first_aligned, unit="s", utc=True).isoformat(),
        "end_utc": pd.to_datetime(first_aligned + (total_windows - 1) * window_seconds, unit="s", utc=True).isoformat(),
        "timespan_seconds": int(max(0, total_windows - 1) * window_seconds),
        "max_windows_applied": max_windows,
    }


def _sequences(values: np.ndarray, lookback: int):
    X, target, previous = [], [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback:i].reshape(-1))
        target.append(values[i])
        previous.append(values[i - 1])
    return np.asarray(X), np.asarray(target), np.asarray(previous), np.arange(lookback, len(values), dtype=int)


def _what_if(cumulative_graph) -> dict[str, Any]:
    import networkx as nx
    def state(G):
        U = G.to_undirected(as_view=False) if G.is_directed() else G
        components = list(nx.connected_components(U)) if U.number_of_nodes() else []
        return {
            "nodes": int(G.number_of_nodes()), "edges": int(G.number_of_edges()),
            "density": float(nx.density(G)) if G.number_of_nodes() > 1 else 0.0,
            "weak_components": len(components),
            "largest_component_fraction": float(max((len(c) for c in components), default=0) / max(G.number_of_nodes(), 1)),
            "total_edge_weight": float(sum(float(d.get("weight", 1.0)) for _, _, d in G.edges(data=True))),
        }
    before = state(cumulative_graph)
    reports = [{"scenario": "NO_ACTION", "state": before, "deltas_vs_baseline": {k: 0.0 for k, v in before.items() if isinstance(v, (int, float))}}]
    graph_copy = cumulative_graph.copy()
    edges = list(graph_copy.edges(data=True))
    # Bound each intervention to <=1% of edges, at least one where possible, max 25.
    count = min(25, max(1, int(math.ceil(len(edges) * 0.01)))) if edges else 0
    degree = dict(graph_copy.degree())
    ranked = sorted(edges, key=lambda row: (-(degree.get(row[0], 0) + degree.get(row[1], 0)), -float(row[2].get("weight", 1.0)), repr(row[0]), repr(row[1])))
    remove_graph = graph_copy.copy()
    remove_graph.remove_edges_from([(u, v) for u, v, _ in ranked[:count]])
    after = state(remove_graph)
    deltas = {k: float(after[k] - before[k]) for k in before if isinstance(before[k], (int, float)) and isinstance(after.get(k), (int, float))}
    reports.append({"scenario": "REMOVE_TOP_DEGREE_EDGES_CAPPED_1_PERCENT", "edges_targeted": count, "state": after, "deltas_vs_baseline": deltas, "note": "graph-copy structural what-if only; not a learned policy or causal effect"})
    downweight = graph_copy.copy()
    downweight_count = min(25, max(1, int(math.ceil(len(edges) * 0.01)))) if edges else 0
    for u, v, _ in ranked[:downweight_count]:
        if downweight.has_edge(u, v):
            downweight[u][v]["weight"] = float(downweight[u][v].get("weight", 1.0)) * 0.5
    after_dw = state(downweight)
    reports.append({
        "scenario": "DOWNWEIGHT_TOP_DEGREE_EDGES_50_PERCENT", "edges_targeted": downweight_count,
        "state": after_dw, "deltas_vs_baseline": {k: float(after_dw[k] - before[k]) for k in before if isinstance(before[k], (int, float)) and isinstance(after_dw.get(k), (int, float))},
        "note": "graph-copy structural what-if only; edge weights are not deleted and this is not a causal outcome estimate",
    })
    return {"baseline": before, "scenarios": reports, "actual_graph_mutated": False}



def _block_bootstrap_skill_ci(
    model_mse_by_window: np.ndarray,
    persistence_mse_by_window: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    block_length: int | None = None,
    seed: int = 20261017,
) -> dict[str, Any]:
    """Block-bootstrap the normalized-RMSE skill interval on the test tail.

    Resampling contiguous test-window blocks partially respects temporal dependence;
    this is more conservative than treating each temporal window as iid. The bootstrap
    estimates uncertainty only and never selects models or thresholds.
    """
    model_loss = np.asarray(model_mse_by_window, dtype=float).reshape(-1)
    base_loss = np.asarray(persistence_mse_by_window, dtype=float).reshape(-1)
    if model_loss.size != base_loss.size or model_loss.size < 3:
        return {"status": "INCONCLUSIVE_INSUFFICIENT_TEST_WINDOWS", "n_test_windows": int(model_loss.size), "ci_95": None}
    if not np.isfinite(model_loss).all() or not np.isfinite(base_loss).all() or np.any(model_loss < 0) or np.any(base_loss < 0):
        return {"status": "INCONCLUSIVE_INVALID_TEST_LOSSES", "n_test_windows": int(model_loss.size), "ci_95": None}
    base_mean = float(np.mean(base_loss))
    if base_mean <= 1e-12:
        return {"status": "INCONCLUSIVE_ZERO_PERSISTENCE_ERROR", "n_test_windows": int(model_loss.size), "ci_95": None}
    n = int(model_loss.size)
    block = int(block_length or max(2, round(n ** (1.0 / 3.0))))
    block = max(1, min(block, n))
    rng = np.random.default_rng(int(seed))
    blocks_needed = int(math.ceil(n / block))
    offsets = np.arange(block, dtype=int)
    samples = np.empty(int(n_bootstrap), dtype=float)
    for b in range(int(n_bootstrap)):
        starts = rng.integers(0, n, size=blocks_needed)
        indexes = np.concatenate([((start + offsets) % n) for start in starts])[:n]
        model_rmse = math.sqrt(max(float(np.mean(model_loss[indexes])), 0.0))
        base_rmse = math.sqrt(max(float(np.mean(base_loss[indexes])), 0.0))
        samples[b] = 1.0 - model_rmse / base_rmse if base_rmse > 1e-12 else 0.0
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "status": "COMPUTED", "n_test_windows": n, "bootstrap_replicates": int(n_bootstrap),
        "method": "circular_moving_block_bootstrap_over_chronological_test_windows",
        "block_length_windows": block, "seed": int(seed),
        "ci_95": [float(low), float(high)],
    }


def _skill_gate(skill: float | None, ci: dict[str, Any]) -> dict[str, Any]:
    bounds = ci.get("ci_95") if isinstance(ci, dict) else None
    if skill is None or not isinstance(bounds, list) or len(bounds) != 2:
        status = "INCONCLUSIVE_HELDOUT_SKILL"
    elif float(bounds[0]) > 0.0:
        status = "PASS_HELDOUT_SKILL_WITH_CI"
    elif float(bounds[1]) < 0.0:
        status = "FAIL_HELDOUT_SKILL_WITH_CI"
    else:
        status = "INCONCLUSIVE_HELDOUT_SKILL"
    return {
        "status": status,
        "baseline": "persistence",
        "metric": "normalized RMSE skill: 1 - model RMSE / persistence RMSE",
        "point_estimate": float(skill) if skill is not None and math.isfinite(float(skill)) else None,
        "confidence_interval_95": bounds,
        "selection_partition": "validation_only",
        "test_partition_used_for_model_selection": False,
        "interpretation": (
            "Positive skill is supported only when the block-bootstrap 95% interval lies above zero. "
            "This remains a forecast claim for graph-state metrics, not anomaly detection or causal intervention validity."
        ),
    }

def run_topology_digital_twin(events: list[Any], output_dir: str | Path, *, window_seconds: int = 21600, max_windows: int | None = None, lookback: int = 4) -> dict[str, Any]:
    """Run chronological one-step graph-state forecast and graph-copy what-if.

    Split is by window chronology: 60% train, 20% validation, remaining test.
    Model family/regularization is selected on validation only; test is read once
    for final descriptive reporting and never used for model selection.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    states, cumulative_graph, _, source_meta = _build_states(events, window_seconds, max_windows)
    n = len(states)
    lookback = int(lookback)
    if lookback < 1:
        raise ValueError("lookback must be at least 1")
    if n < max(20, lookback + 10):
        # Emit diagnostic artifacts even for smoke-sized inputs.
        states.to_csv(output_dir / "topology_state_windows.csv", index=False)
        report = {
            "schema_version": "topology_digital_twin_v1", "status": "SKIPPED_INSUFFICIENT_WINDOWS",
            "n_windows": int(n), "minimum_windows_required": max(20, lookback + 10),
            "source": source_meta, "native_anomaly_labels_available": False,
            "scientific_gate": {"status": "INCONCLUSIVE_HELDOUT_SKILL", "reason": "insufficient chronological windows", "baseline": "persistence", "test_partition_used_for_model_selection": False},
            "what_if": _what_if(cumulative_graph),
            "limitations": ["Not enough chronological windows to estimate train/validation/test forecast skill."],
        }
        (output_dir / "topology_twin_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return report

    values = states[METRIC_COLUMNS].to_numpy(dtype=float)
    X, y, prev, target_ids = _sequences(values, lookback)
    n_train_windows = int(n * 0.60)
    n_validation_windows = int(n * 0.20)
    train_mask = target_ids < n_train_windows
    val_mask = (target_ids >= n_train_windows) & (target_ids < n_train_windows + n_validation_windows)
    test_mask = target_ids >= n_train_windows + n_validation_windows
    if train_mask.sum() < 8 or val_mask.sum() < 3 or test_mask.sum() < 3:
        raise ValueError("Chronological split is too short for topology twin validation")
    x_scaler = StandardScaler().fit(X[train_mask])
    y_scaler = StandardScaler().fit(y[train_mask])
    Xs = x_scaler.transform(X)
    ys = y_scaler.transform(y)
    ps = y_scaler.transform(prev)

    validation_candidates: list[dict[str, Any]] = [{
        "name": "persistence", "model": None,
        "validation_normalized_rmse": float(np.sqrt(np.mean(np.square(ys[val_mask] - ps[val_mask])))),
    }]
    fitted = {}
    for alpha in (1.0, 10.0, 50.0):
        estimator = Ridge(alpha=alpha)
        estimator.fit(Xs[train_mask], ys[train_mask])
        val_pred = estimator.predict(Xs[val_mask])
        score = float(np.sqrt(np.mean(np.square(ys[val_mask] - val_pred))))
        validation_candidates.append({"name": f"ridge_alpha_{alpha:g}", "model": estimator, "validation_normalized_rmse": score})
        fitted[f"ridge_alpha_{alpha:g}"] = estimator
    selected = min(validation_candidates, key=lambda row: (row["validation_normalized_rmse"], row["name"]))
    if selected["name"] == "persistence":
        pred_scaled = ps[test_mask]
    else:
        pred_scaled = selected["model"].predict(Xs[test_mask])
    observed_test_scaled = ys[test_mask]
    baseline_scaled = ps[test_mask]
    observed = y[test_mask]
    prediction = y_scaler.inverse_transform(pred_scaled)
    baseline = prev[test_mask]
    target_ids_test = target_ids[test_mask]
    details = []
    metric_report = {}
    for j, metric in enumerate(METRIC_COLUMNS):
        err = observed[:, j] - prediction[:, j]
        base_err = observed[:, j] - baseline[:, j]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(np.square(err))))
        base_rmse = float(np.sqrt(np.mean(np.square(base_err))))
        skill = float(1.0 - rmse / base_rmse) if base_rmse > 1e-12 else None
        metric_report[metric] = {"mae": mae, "rmse": rmse, "persistence_rmse": base_rmse, "skill_vs_persistence": skill}
        for k, wid in enumerate(target_ids_test.tolist()):
            details.append({
                "window_index": int(wid), "window_start_utc": states.iloc[int(wid)]["window_start_utc"],
                "metric": metric, "observed": float(observed[k, j]),
                "predicted": float(prediction[k, j]), "persistence_prediction": float(baseline[k, j]),
                "absolute_error": float(abs(err[k])),
            })
    overall_test = float(np.sqrt(np.mean(np.square(observed_test_scaled - pred_scaled))))
    overall_baseline = float(np.sqrt(np.mean(np.square(observed_test_scaled - baseline_scaled))))
    test_model_mse_by_window = np.mean(np.square(observed_test_scaled - pred_scaled), axis=1)
    test_persistence_mse_by_window = np.mean(np.square(observed_test_scaled - baseline_scaled), axis=1)
    overall_skill = float(1.0 - overall_test / overall_baseline) if overall_baseline > 1e-12 else None
    skill_ci = _block_bootstrap_skill_ci(
        test_model_mse_by_window, test_persistence_mse_by_window,
        n_bootstrap=2000, block_length=max(2, round(len(test_model_mse_by_window) ** (1.0 / 3.0))),
        seed=20261017,
    )
    scientific_gate = _skill_gate(overall_skill, skill_ci)
    states.to_csv(output_dir / "topology_state_windows.csv", index=False)
    pd.DataFrame(details).to_csv(output_dir / "topology_forecast_detail.csv", index=False)
    what_if = _what_if(cumulative_graph)
    report = {
        "schema_version": "topology_digital_twin_v1", "status": "COMPLETE_REVIEW_REQUIRED",
        "twin_type": "topology-aware graph-state forecast plus bounded graph-copy what-if",
        "source": source_meta, "n_windows": int(n), "lookback_windows": lookback,
        "chronological_splits": {"train_windows": [0, n_train_windows - 1], "validation_windows": [n_train_windows, n_train_windows + n_validation_windows - 1], "test_windows": [n_train_windows + n_validation_windows, n - 1]},
        "forecast_selection": {"selection_partition": "validation_only", "candidates": [{k: v for k, v in row.items() if k != "model"} for row in validation_candidates], "selected_model": selected["name"], "test_normalized_rmse": overall_test, "test_persistence_normalized_rmse": overall_baseline, "test_skill_vs_persistence": overall_skill, "test_skill_ci_95": skill_ci.get("ci_95"), "skill_uncertainty": skill_ci},
        "scientific_gate": scientific_gate,
        "per_metric_test_metrics": metric_report,
        "files": {"state_windows": "topology_state_windows.csv", "forecast_detail": "topology_forecast_detail.csv"},
        "what_if": what_if,
        "native_anomaly_labels_available": False,
        "causal_intervention_effects_validated": False,
        "interpretation": "A complete run means the specified forecasting and graph-copy evaluation executed. Model skill can be negative; this is valid evidence and is not rewritten as a pass on predictive quality.",
        "limitations": [
            "The twin forecasts window-level structural metrics, not every future edge or a semantically complete platform state.",
            "Graph-copy interventions are structural what-if simulations, not causal estimates of real-world effects.",
            "CollegeMsg has no native anomaly labels; the twin's forecast evaluation is unsupervised and does not validate abuse detection.",
            "The test split is chronological, but the Twin experiment is development evidence until its design is frozen before a new untouched evaluation.",
        ],
    }
    (output_dir / "topology_twin_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report

# TEMPORAL_SNA_V6_V13_TWIN_GATE_BRIDGE
# Wraps the local Twin implementation to persist an explicit held-out skill gate.
from app.research.topology_twin_runtime_bridge import wrap_run_topology_digital_twin as _temporal_sna_wrap_twin_v13
run_topology_digital_twin = _temporal_sna_wrap_twin_v13(run_topology_digital_twin)

