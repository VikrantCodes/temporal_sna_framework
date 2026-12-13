"""Known-ground-truth synthetic intervention outcomes for regression/evaluation research.

This experiment quantifies policy trade-offs inside a controlled graph generator. It is
simulation evidence only and is deliberately not labelled as observed real-world causal
intervention evidence.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np


def _edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _one_seed(seed: int, *, n_nodes: int = 120, max_target_fraction: float = 0.05, benign_cost_weight: float = 1.0) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    base = nx.barabasi_albert_graph(n_nodes, 2, seed=int(seed))
    benign_edges = {_edge(int(u), int(v)) for u, v in base.edges()}

    # Generate a burst from a subset selected without access to labels/policy outcomes.
    anomaly_nodes = rng.choice(np.arange(n_nodes), size=7, replace=False).astype(int).tolist()
    attack_edges: set[tuple[int, int]] = set()
    for i, u in enumerate(anomaly_nodes):
        for v in anomaly_nodes[i + 1:]:
            candidate = _edge(int(u), int(v))
            if candidate not in benign_edges:
                attack_edges.add(candidate)
    if len(attack_edges) < 6:
        raise RuntimeError("synthetic generator produced too few novel anomaly edges")

    observed = base.copy()
    observed.add_edges_from((u, v, {"weight": 1.0, "source": "benign"}) for u, v in benign_edges)
    observed.add_edges_from((u, v, {"weight": 1.0, "source": "synthetic_attack"}) for u, v in attack_edges)

    # Policy evidence uses only observable change against the pre-intervention graph.
    # Do not use attack_edges or their labels to select nodes/actions.
    observed_degree_delta = {
        node: max(0, int(observed.degree(node)) - int(base.degree(node)))
        for node in range(n_nodes)
    }
    target_count = max(1, int(math.ceil(n_nodes * max_target_fraction)))
    targeted = sorted(
        range(n_nodes),
        key=lambda node: (-observed_degree_delta[node], -observed.degree(node), node),
    )[:target_count]
    targeted_set = set(targeted)

    def assess(action: str) -> dict[str, Any]:
        graph = observed.copy()
        if action == "NO_ACTION":
            pass
        elif action == "NODE_ACTIVITY_THROTTLING":
            # Simulate a bounded throttle by removing links incident to the actors with the
            # largest observed event-window burst; original graph remains untouched.
            graph.remove_edges_from([(u, v) for u, v in list(graph.edges()) if u in targeted_set or v in targeted_set])
        elif action == "EDGE_DOWNWEIGHTING":
            for u, v in list(graph.edges()):
                if u in targeted_set or v in targeted_set:
                    graph[u][v]["weight"] = float(graph[u][v].get("weight", 1.0)) * 0.2
        elif action == "ORACLE_REMOVE_INJECTED_ATTACK_EDGES_UPPER_BOUND":
            # Oracle is an unattainable upper bound only, never a deployable policy.
            graph.remove_edges_from(list(attack_edges))
        else:
            raise ValueError(f"Unsupported synthetic outcome action: {action}")

        attack_weight = sum(float(graph[u][v].get("weight", 1.0)) for u, v in attack_edges if graph.has_edge(u, v))
        attack_load_ratio = attack_weight / max(len(attack_edges), 1)
        benign_weight = sum(float(graph[u][v].get("weight", 1.0)) for u, v in benign_edges if graph.has_edge(u, v))
        benign_retention = benign_weight / max(len(benign_edges), 1)
        benign_loss = max(0.0, 1.0 - benign_retention)
        utility = 1.0 - attack_load_ratio - float(benign_cost_weight) * benign_loss
        return {
            "action": action,
            "attack_edge_count": len(attack_edges),
            "attack_load_ratio_remaining": float(attack_load_ratio),
            "attack_load_reduction": float(1.0 - attack_load_ratio),
            "benign_edge_count": len(benign_edges),
            "benign_edge_weight_retention": float(benign_retention),
            "benign_edge_loss_fraction": float(benign_loss),
            "utility": float(utility),
            "nodes_targeted": int(len(targeted_set)) if action in {"NODE_ACTIVITY_THROTTLING", "EDGE_DOWNWEIGHTING"} else 0,
            "graph_nodes_after": int(graph.number_of_nodes()),
            "graph_edges_after": int(graph.number_of_edges()),
        }

    actions = [
        assess("NO_ACTION"),
        assess("NODE_ACTIVITY_THROTTLING"),
        assess("EDGE_DOWNWEIGHTING"),
        assess("ORACLE_REMOVE_INJECTED_ATTACK_EDGES_UPPER_BOUND"),
    ]
    return {
        "seed": int(seed),
        "n_nodes": int(n_nodes),
        "benign_edges": int(len(benign_edges)),
        "injected_attack_edges": int(len(attack_edges)),
        "attacker_node_ids_are_synthetic": True,
        "targeted_node_ids": targeted,
        "selection_evidence": "observed_degree_delta_vs_pre_burst_graph_only",
        "policy_selection_uses_attack_edge_labels": False,
        "actions": actions,
        "source_graph_mutated": False,
    }


def _bootstrap_mean_ci(values: list[float], *, seed: int, reps: int = 4000) -> list[float] | None:
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2 or not np.isfinite(arr).all():
        return None
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(arr), size=(reps, len(arr)))
    means = arr[indexes].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def run_synthetic_mitigation_outcome_study(
    output_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    n_nodes: int = 120,
    max_target_fraction: float = 0.05,
    benign_cost_weight: float = 1.0,
) -> dict[str, Any]:
    """Evaluate actions against generated labels and known simulator state transitions."""
    seeds = list(seeds or [1701, 1801, 1901, 2001, 2101, 2201, 2301, 2401, 2501, 2601])
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least three unique seeds")
    if n_nodes < 40:
        raise ValueError("n_nodes must be >= 40")
    if not 0 < max_target_fraction <= 0.2:
        raise ValueError("max_target_fraction must be in (0, 0.2]")
    if benign_cost_weight < 0:
        raise ValueError("benign_cost_weight must be non-negative")
    records = [_one_seed(seed, n_nodes=n_nodes, max_target_fraction=max_target_fraction, benign_cost_weight=benign_cost_weight) for seed in seeds]
    action_names = [row["action"] for row in records[0]["actions"]]
    summary = {}
    for action in action_names:
        per_seed = [next(a for a in row["actions"] if a["action"] == action) for row in records]
        summary[action] = {}
        for metric in ("attack_load_ratio_remaining", "attack_load_reduction", "benign_edge_loss_fraction", "utility"):
            values = [float(row[metric]) for row in per_seed]
            summary[action][metric] = {
                "mean": float(np.mean(values)),
                "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "bootstrap_ci_95": _bootstrap_mean_ci(values, seed=20261017 + len(metric) + len(action)),
                "per_seed": values,
            }
    no_action = summary["NO_ACTION"]["utility"]["mean"]
    for action in summary:
        summary[action]["utility"]["mean_delta_vs_no_action"] = float(summary[action]["utility"]["mean"] - no_action)
    report = {
        "schema_version": "synthetic_mitigation_outcomes_v1",
        "status": "SIMULATED_OUTCOMES_EVALUATED_REVIEW_REQUIRED",
        "evidence_type": "controlled_synthetic_ground_truth_known",
        "not_observed_real_world_intervention_outcomes": True,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "generator": {"n_nodes": int(n_nodes), "base_graph": "Barabasi-Albert m=2", "attack": "burst clique edges among seven chosen actors", "selection_uses_attack_labels": False},
        "policy": {"target_fraction": float(max_target_fraction), "benign_cost_weight": float(benign_cost_weight), "validation_or_test_data_used_for_policy_selection": False},
        "metrics": {"attack_load_reduction": "fraction of planted attack-edge weight removed or downweighted", "benign_edge_loss_fraction": "fraction of benign edge weight removed/downweighted", "utility": "attack load reduction - benign_cost_weight * benign_edge loss fraction"},
        "summary": summary,
        "per_seed": records,
        "causal_claim_boundary": "Effects are known only relative to this simulator's data-generating process; they do not establish real-platform causal benefit.",
    }
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "synthetic_mitigation_outcomes.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report
