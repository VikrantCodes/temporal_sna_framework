"""Shared, evidence-preserving audits for research execution.

These helpers distinguish code execution from empirical validity. In particular,
rule-based risk scores are only compared to synthetic injection labels as a proxy;
they are not independent impact-risk labels.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any, Iterable

import numpy as np


def _bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _finite(value: Any) -> float | None:
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError, OverflowError):
        return None


def strict_counterfactual_status(row: dict[str, Any], *, minimum_score: float = 0.05) -> dict[str, Any]:
    """Return raw and strict CF status without confusing skipped CF with acceptance."""
    # The caller may pass a CSV row whose `counterfactual` value is JSON text.
    import json
    payload: dict[str, Any] = dict(row)
    nested = payload.get("counterfactual")
    if isinstance(nested, str):
        try:
            nested = json.loads(nested)
        except Exception:
            nested = None
    if isinstance(nested, dict):
        # Nested evaluator result is the source of CF scores; top-level action can
        # remain the agent-selected action and therefore takes precedence.
        merged = dict(nested)
        for k, v in payload.items():
            if k == "counterfactual" or v is None:
                continue
            if isinstance(v, (float, int)) and math.isnan(float(v)):
                continue
            merged[k] = v
        payload = merged
    accepted = _bool(payload.get("accepted"))
    evaluated = _bool(payload.get("cf_evaluated", payload.get("counterfactual_evaluated", False)))
    action = str(payload.get("action", payload.get("selected_action", "")) or "").strip().upper()
    baseline = _finite(payload.get("baseline_score"))
    after = _finite(payload.get("counterfactual_score"))
    reduction = _finite(payload.get("reduction"))
    reduction_ratio = _finite(payload.get("reduction_ratio"))
    mitigation_score = _finite(payload.get("mitigation_score"))
    if reduction is None and baseline is not None and after is not None:
        reduction = baseline - after
    if reduction_ratio is None and reduction is not None and baseline is not None and abs(baseline) > 1e-12:
        reduction_ratio = reduction / abs(baseline)
    no_action = action in {"", "NO_ACTION"}
    positive_reduction = reduction is not None and reduction > 0.0
    score_pass = mitigation_score is not None and mitigation_score >= float(minimum_score)
    strict = bool(evaluated and accepted and not no_action and after is not None and positive_reduction and score_pass)
    reasons = []
    if not evaluated: reasons.append("counterfactual_not_evaluated")
    if not accepted: reasons.append("raw_acceptance_false")
    if no_action: reasons.append("no_action")
    if after is None: reasons.append("counterfactual_score_missing")
    if not positive_reduction: reasons.append("nonpositive_or_missing_reduction")
    if not score_pass: reasons.append("mitigation_score_below_or_missing_threshold")
    return {
        "raw_accepted": accepted,
        "counterfactual_evaluated": evaluated,
        "strict_verified_accept": strict,
        "action": action or None,
        "baseline_score": baseline,
        "counterfactual_score": after,
        "reduction": reduction,
        "reduction_ratio": reduction_ratio,
        "mitigation_score": mitigation_score,
        "strict_acceptance_threshold": float(minimum_score),
        "strict_status_reasons": reasons,
    }


def counterfactual_summary(rows: Iterable[dict[str, Any]], *, minimum_score: float = 0.05) -> dict[str, Any]:
    statuses = [strict_counterfactual_status(dict(r), minimum_score=minimum_score) for r in rows]
    n = len(statuses)
    raw = sum(x["raw_accepted"] for x in statuses)
    evaluated = sum(x["counterfactual_evaluated"] for x in statuses)
    strict = sum(x["strict_verified_accept"] for x in statuses)
    return {
        "n_decisions": n,
        "raw_accepted_count": int(raw),
        "counterfactual_evaluated_count": int(evaluated),
        "strict_verified_accept_count": int(strict),
        "accepted_without_counterfactual_count": int(sum(x["raw_accepted"] and not x["counterfactual_evaluated"] for x in statuses)),
        "strict_acceptance_rate_all_decisions": float(strict / n) if n else None,
        "counterfactual_evaluation_coverage": float(evaluated / n) if n else None,
        "strict_acceptance_rate_evaluated_only": float(strict / evaluated) if evaluated else None,
        "minimum_mitigation_score": float(minimum_score),
        "acceptance_semantics": "raw accepted is reported separately; strict verified acceptance requires evaluated CF, non-NO_ACTION, finite post-score, positive reduction, and mitigation_score >= threshold",
    }


def expected_calibration_error(labels, scores, n_bins: int = 10) -> dict[str, Any]:
    """Brier/ECE for probabilities; refuses to silently treat anomaly scores as probabilities."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(scores, dtype=float)
    keep = np.isfinite(y) & np.isfinite(p) & np.isin(y, [0.0, 1.0]) & (p >= 0.0) & (p <= 1.0)
    y, p = y[keep], p[keep]
    if not len(y):
        return {"n": 0, "status": "blocked_no_labeled_probability_rows", "brier": None, "ece": None, "bins": []}
    edges = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    bins = []
    ece = 0.0
    for i in range(len(edges) - 1):
        mask = (p >= edges[i]) & ((p <= edges[i+1]) if i == len(edges)-2 else (p < edges[i+1]))
        if not mask.any():
            continue
        confidence = float(np.mean(p[mask])); rate = float(np.mean(y[mask]))
        ece += float(mask.sum() / len(y)) * abs(confidence-rate)
        bins.append({"lower": float(edges[i]), "upper": float(edges[i+1]), "n": int(mask.sum()), "mean_score": confidence, "observed_positive_rate": rate})
    return {"n": int(len(y)), "status": "descriptive_only_unless_score_is_probability", "brier": float(np.mean((p-y)**2)), "ece": float(ece), "bins": bins}


def moving_block_bootstrap_skill(observed, prediction, persistence, *, n_bootstrap: int = 2000, block_length: int | None = None, seed: int = 42) -> dict[str, Any]:
    """Paired circular moving-block bootstrap CI for RMSE skill vs persistence.

    Rows are temporal windows and columns are target metrics. The same sampled
    windows are used for model and persistence errors to preserve pairedness.
    """
    y = np.asarray(observed, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    base = np.asarray(persistence, dtype=float)
    if y.ndim == 1: y = y[:, None]
    if pred.ndim == 1: pred = pred[:, None]
    if base.ndim == 1: base = base[:, None]
    if y.shape != pred.shape or y.shape != base.shape or y.shape[0] < 3:
        return {"status": "blocked_invalid_or_too_short_test", "n_windows": int(y.shape[0]) if y.ndim else 0, "skill": None, "ci_low": None, "ci_high": None}
    valid = np.isfinite(y).all(axis=1) & np.isfinite(pred).all(axis=1) & np.isfinite(base).all(axis=1)
    y, pred, base = y[valid], pred[valid], base[valid]
    n = len(y)
    if n < 3:
        return {"status": "blocked_too_few_finite_test_windows", "n_windows": n, "skill": None, "ci_low": None, "ci_high": None}
    def skill(indices):
        rmse = float(np.sqrt(np.mean(np.square(y[indices] - pred[indices]))))
        base_rmse = float(np.sqrt(np.mean(np.square(y[indices] - base[indices]))))
        return 1.0 - rmse / base_rmse if base_rmse > 1e-12 else float("nan")
    observed_skill = skill(np.arange(n))
    block = max(1, min(int(block_length or round(n ** (1/3))), n))
    rng = np.random.default_rng(int(seed))
    boot = []
    n_blocks = int(math.ceil(n / block))
    for _ in range(max(100, int(n_bootstrap))):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
        val = skill(idx)
        if math.isfinite(val): boot.append(val)
    if not boot:
        return {"status": "blocked_zero_baseline_error", "n_windows": n, "skill": observed_skill if math.isfinite(observed_skill) else None, "ci_low": None, "ci_high": None}
    low, high = np.quantile(np.asarray(boot, dtype=float), [0.025, 0.975])
    return {"status": "complete_descriptive", "n_windows": n, "n_bootstrap": len(boot), "block_length": block, "seed": int(seed), "skill": float(observed_skill), "ci_low": float(low), "ci_high": float(high), "skill_gate_pass": bool(low > 0.0), "gate_definition": "development gate only: lower endpoint of two-sided 95% moving-block bootstrap CI for RMSE skill vs persistence must exceed zero; confirmatory status requires protocol frozen before untouched holdout"}


class IncrementalStreamObserver:
    """Low-overhead event observer; single pass; summary only after stream exhaustion."""
    def __init__(self, *, capture_events: bool = False):
        self.capture_events = bool(capture_events)
        self.captured_events = []
        self.events = 0
        self.unique_edges: set[tuple[str, str]] = set()
        self.in_degree: Counter[str] = Counter()
        self.out_degree: Counter[str] = Counter()
        self.node_ids: set[str] = set()
        self.duplicate_edges = 0
        self.started = None
        self.ended = None
        self.update_seconds = []
        self.min_event_timestamp = None
        self.max_event_timestamp = None

    @staticmethod
    def _field(event, name):
        if isinstance(event, dict): return event.get(name)
        return getattr(event, name, None)

    def observe(self, event):
        t0 = time.perf_counter()
        if self.started is None: self.started = t0
        src = self._field(event, "source_node")
        dst = self._field(event, "target_node")
        if src is not None and dst is not None:
            edge = (str(src), str(dst))
            self.node_ids.update(edge)
            if edge in self.unique_edges:
                self.duplicate_edges += 1
            else:
                self.unique_edges.add(edge)
                self.out_degree[edge[0]] += 1
                self.in_degree[edge[1]] += 1
        ts = self._field(event, "timestamp")
        try:
            epoch = float(ts.timestamp()) if hasattr(ts, "timestamp") else float(ts)
            if math.isfinite(epoch):
                self.min_event_timestamp = epoch if self.min_event_timestamp is None else min(self.min_event_timestamp, epoch)
                self.max_event_timestamp = epoch if self.max_event_timestamp is None else max(self.max_event_timestamp, epoch)
        except (TypeError, ValueError, OSError, OverflowError):
            pass
        self.events += 1
        if self.capture_events:
            self.captured_events.append(event)
        self.ended = time.perf_counter()
        self.update_seconds.append(max(0.0, self.ended - t0))
        return event

    def observe_iter(self, events):
        for event in events:
            yield self.observe(event)

    def summary(self):
        elapsed = max(0.0, (self.ended or time.perf_counter()) - (self.started or time.perf_counter()))
        lat = np.asarray(self.update_seconds, dtype=float)
        span = None if self.min_event_timestamp is None or self.max_event_timestamp is None else max(0.0, self.max_event_timestamp-self.min_event_timestamp)
        return {
            "status": "complete" if self.events else "empty_stream",
            "measurement": "single-pass observer on normalized events consumed by replay; timings are processing time, not source-event age",
            "events_observed": int(self.events), "unique_directed_edges": int(len(self.unique_edges)),
            "unique_nodes": int(len(self.node_ids)), "duplicate_edge_events": int(self.duplicate_edges),
            "duplicate_edge_event_rate": float(self.duplicate_edges/self.events) if self.events else None,
            "processing_elapsed_seconds": float(elapsed), "observed_events_per_second": float(self.events/elapsed) if elapsed>0 else None,
            "mean_update_latency_ms": float(lat.mean()*1000) if len(lat) else None,
            "p50_update_latency_ms": float(np.quantile(lat,.5)*1000) if len(lat) else None,
            "p95_update_latency_ms": float(np.quantile(lat,.95)*1000) if len(lat) else None,
            "max_update_latency_ms": float(lat.max()*1000) if len(lat) else None,
            "source_timestamp_span_seconds": span,
            "max_in_degree": int(max(self.in_degree.values(), default=0)),
            "max_out_degree": int(max(self.out_degree.values(), default=0)),
            "architecture_note": "in-process replay observer; not evidence of Kafka/Flink or production streaming deployment",
        }
