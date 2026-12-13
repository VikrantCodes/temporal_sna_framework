"""Local-only agentic research evaluation using LM Studio.

This stage is advisory-only by default. It can optionally run the existing
counterfactual mitigation engine on a COPY of the graph; it never persists an
action to the production database and never sends data outside localhost.

Research refinements in this version:
- positive sampling is stratified by anomaly family when benchmark annotations
  are available, rather than relying only on chronological spread;
- target grounding is split into ``target_requested`` and
  ``target_grounded`` so NO_ACTION is not counted as grounded evidence;
- sampling metadata is persisted for auditability.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from urllib.parse import urlparse
from typing import Any

import numpy as np
import pandas as pd

from app.agent.monitoring_agent import MonitoringAgent
from app.agent.fallback_policy import decide_fallback
from app.mitigation import MitigationEvaluator, MitigationEngine


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LocalAgenticEvaluator:
    def __init__(self, config: dict, artifact_manager):
        self.config = config or {}
        self.artifacts = artifact_manager
        lm_cfg = dict(self.config.get("lm_studio", {}))
        base_url = str(lm_cfg.get("base_url", "http://127.0.0.1:1234"))
        host = urlparse(base_url).hostname
        if host not in LOCAL_HOSTS:
            raise ValueError(
                "Agentic research is local-only; refusing non-local LM Studio URL: "
                f"{base_url}"
            )

        # Public replay can intentionally run the constrained deterministic
        # fallback when no local model is loaded. That mode is named in config
        # and reported separately; it is never mislabelled as LLM inference.
        fallback_only = bool(self.config.get("fallback_only", False))
        allow_fallback = bool(self.config.get("allow_fallback_on_llm_error", fallback_only))
        if fallback_only:
            lm_cfg["enabled"] = False
        elif not lm_cfg.get("enabled", True):
            if not allow_fallback:
                raise ValueError(
                    "agentic.lm_studio.enabled is false and deterministic fallback was not enabled"
                )
            lm_cfg["enabled"] = False

        local_agent_cfg = {
            "enabled": True,
            "require_llm": not allow_fallback,
            "diagnostic_skip_llm": fallback_only,
            "lm_studio": lm_cfg,
        }
        self.agent = MonitoringAgent(local_agent_cfg)
        self.allow_fallback_on_llm_error = bool(allow_fallback)
        self.llm_error_fallback_count = 0
        self.execution_mode = "deterministic_fallback_only" if fallback_only else (
            "local_llm_with_deterministic_fallback" if allow_fallback else "local_llm_required"
        )

    @staticmethod
    def _node_evidence(feature_vector) -> set[str]:
        nodes: set[str] = set()
        for entries in (feature_vector.node_deltas or {}).values():
            for item in entries or []:
                node = item.get("node")
                if node is not None:
                    nodes.add(str(node))
        return nodes

    @staticmethod
    def _spread(items: list[int], k: int) -> list[int]:
        """Pick k items evenly spaced across a chronologically ordered list."""
        if k <= 0 or not items:
            return []
        if len(items) <= k:
            return list(items)
        pos = np.linspace(0, len(items) - 1, k).round().astype(int)
        return [items[i] for i in dict.fromkeys(pos.tolist())]

    @staticmethod
    def _allocate_quota(groups: dict[str, list[int]], total: int) -> dict[str, int]:
        """Allocate total selections across groups fairly, never exceeding group size."""
        names = sorted(groups)
        if total <= 0 or not names:
            return {name: 0 for name in names}
        total = min(total, sum(len(groups[name]) for name in names))
        quotas = {name: 0 for name in names}

        # Give one slot to each family first where possible, then distribute the
        # remainder round-robin. This guarantees family coverage when total >= n_families.
        remaining = total
        for name in names:
            if remaining <= 0:
                break
            if groups[name]:
                quotas[name] = 1
                remaining -= 1

        while remaining > 0:
            progressed = False
            for name in names:
                if remaining <= 0:
                    break
                if quotas[name] < len(groups[name]):
                    quotas[name] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
        return quotas

    @staticmethod
    def _load_benchmark_annotations(artifact_manager) -> dict[int, dict[str, Any]]:
        """Load authoritative per-window benchmark annotations when available."""
        run_dir = getattr(artifact_manager, "run_dir", None)
        if run_dir is None:
            return {}
        path = Path(run_dir) / "benchmark" / "window_annotations.json"
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(payload, list):
            return {}
        out: dict[int, dict[str, Any]] = {}
        for row in payload:
            if not isinstance(row, dict) or "window_id" not in row:
                continue
            try:
                wid = int(row["window_id"])
            except (TypeError, ValueError):
                continue
            out[wid] = row
        return out

    @classmethod
    def _choose_indices(
        cls,
        events,
        labels,
        test_idx: np.ndarray,
        sample_size: int,
        annotations: dict[int, dict[str, Any]] | None = None,
    ) -> tuple[list[int], dict[int, str]]:
        """Choose a balanced agentic sample.

        Half of the sample is positive and half negative. Positives are stratified
        by anomaly family when authoritative benchmark annotations are available.
        Negatives are split between high-baseline-score (hard) and spread clean windows.
        """
        test_idx = np.asarray(test_idx, dtype=int)
        positives = [int(i) for i in test_idx if labels[i] == 1]
        negatives = [int(i) for i in test_idx if labels[i] == 0]
        sample_size = max(0, min(int(sample_size), len(test_idx)))
        if sample_size == 0:
            return [], {}

        # Keep the intended 50/50 label balance whenever possible.
        half = min(len(positives), sample_size // 2)
        n_neg = min(len(negatives), sample_size - half)
        if half + n_neg < sample_size:
            extra_pos = min(len(positives) - half, sample_size - half - n_neg)
            half += extra_pos
        if half + n_neg < sample_size:
            extra_neg = min(len(negatives) - n_neg, sample_size - half - n_neg)
            n_neg += extra_neg

        selected: list[int] = []
        roles: dict[int, str] = {}

        # Positive: stratify by benchmark family when possible.
        groups: dict[str, list[int]] = {}
        ann_by_window = annotations or {}
        for i in positives:
            wid = int(getattr(events[i], "window_id", i))
            ann = ann_by_window.get(wid, {})
            families = ann.get("anomaly_types") or []
            family = str(families[0]) if families else "UNKNOWN"
            groups.setdefault(family, []).append(i)

        if annotations and groups and any(name != "UNKNOWN" for name in groups):
            quotas = cls._allocate_quota(groups, half)
            for family in sorted(groups):
                picks = cls._spread(sorted(groups[family]), quotas.get(family, 0))
                for i in picks:
                    selected.append(i)
                    roles[i] = "positive_family_stratified"
            # Fill any remainder caused by duplicate/uneven groups.
            remaining_pos = [i for i in positives if i not in set(selected)]
            for i in cls._spread(sorted(remaining_pos), half - len(selected)):
                selected.append(i)
                roles[i] = "positive_spread_fallback"
        else:
            for i in cls._spread(sorted(positives), half):
                selected.append(i)
                roles[i] = "positive_spread"

        # Negative: half hard, half chronologically spread.
        n_hard = n_neg // 2
        hard = sorted(negatives, key=lambda i: float(events[i].score), reverse=True)[:n_hard]
        hard_set = set(hard)
        rest = [i for i in negatives if i not in hard_set]
        chosen_rest = cls._spread(rest, n_neg - len(hard))
        for i in hard:
            selected.append(i)
            roles[i] = "negative_hard"
        for i in chosen_rest:
            selected.append(i)
            roles[i] = "negative_spread"

        # Stable chronological output for reproducible artifacts.
        selected = sorted(set(selected))
        roles = {i: roles[i] for i in selected if i in roles}
        return selected, roles

    def run(
        self,
        feature_vectors,
        snapshots,
        events,
        risks,
        labels,
        test_idx,
        *,
        sna_engine,
        extractor,
        anomaly_config,
        mitigation_config,
    ) -> dict[str, Any]:
        sample_size = int(self.config.get("sample_size", 24))
        do_cf = bool(self.config.get("counterfactual_check", False))
        annotations = self._load_benchmark_annotations(self.artifacts)
        indices, sample_roles = self._choose_indices(
            events,
            labels,
            np.asarray(test_idx, dtype=int),
            sample_size,
            annotations=annotations,
        )

        rows: list[dict[str, Any]] = []
        cf_engine = None
        if do_cf:
            from app.anomaly.engine import AnomalyEngine

            cf_anomaly = AnomalyEngine(anomaly_config)
            cf_evaluator = MitigationEvaluator(
                sna_engine, extractor, cf_anomaly, mitigation_config
            )
            cf_engine = MitigationEngine(cf_evaluator, mitigation_config)

        # Recreate baseline detector states as-of each window to preserve the same
        # pre-window state convention used by the production pipeline.
        from app.anomaly.engine import AnomalyEngine

        baseline_engine = AnomalyEngine(anomaly_config)
        baseline_states: dict[int, dict] = {}
        for fv in feature_vectors:
            baseline_states[int(fv.window_id)] = baseline_engine.snapshot()
            baseline_engine.process(fv)

        for idx in indices:
            fv = feature_vectors[idx]
            event = events[idx]
            risk = risks[idx]
            window_id = int(fv.window_id)
            node_evidence = self._node_evidence(fv)

            t0 = time.perf_counter()
            llm_error_fallback = False
            llm_error_detail = None
            try:
                decision = self.agent.decide(event, risk, fv.node_deltas)
            except Exception as exc:
                if not self.allow_fallback_on_llm_error:
                    raise
                # Network clients normally return a structured unavailable result, but
                # guard unexpected exceptions too (timeouts, malformed server response,
                # serialization errors). Count the attempted call and fallback separately.
                self.llm_error_fallback_count += 1
                if hasattr(self.agent, "n_fallback"):
                    self.agent.n_fallback += 1
                decision = decide_fallback(event, risk, fv.node_deltas)
                llm_error_fallback = True
                llm_error_detail = f"{type(exc).__name__}: {exc}"
            latency = time.perf_counter() - t0
            d = decision.to_dict()

            requested_targets = {str(x) for x in (d.get("targets") or [])}
            target_requested = bool(requested_targets)
            target_grounded = (
                bool(requested_targets.issubset(node_evidence))
                if target_requested
                else None
            )

            ann = annotations.get(window_id, {})
            anomaly_types = [str(x) for x in (ann.get("anomaly_types") or [])]
            partition = [str(x) for x in (ann.get("partitions") or [])]

            record: dict[str, Any] = {
                "window_id": window_id,
                "label": int(labels[idx]),
                "risk_level": risk.risk_level,
                "anomaly_score": float(event.score),
                "agent_latency_s": float(latency),
                "sample_role": sample_roles.get(idx, "unspecified"),
                "anomaly_types": anomaly_types,
                "partitions": partition,
                "target_requested": target_requested,
                "target_grounded": target_grounded,
                "evidence_node_count": int(len(node_evidence)),
                "decision": d,
                "llm_error_fallback": llm_error_fallback,
                "llm_error_detail": llm_error_detail,
            }

            if do_cf:
                baseline_metrics = {
                    "num_nodes": fv.meta.get("num_nodes"),
                    "num_edges": fv.meta.get("num_edges"),
                }
                fallback = decide_fallback(event, risk, fv.node_deltas)
                mitigation = cf_engine.evaluate(
                    primary_decision=decision,
                    snapshot=snapshots[idx],
                    baseline_event=event,
                    baseline_sna_metrics=baseline_metrics,
                    baseline_state=baseline_states[window_id],
                    risk=risk,
                    fallback_decisions=[fallback],
                )
                record["counterfactual"] = mitigation.to_dict()

            rows.append(record)

        df = pd.DataFrame(rows)
        if not df.empty:
            self.artifacts.write_dataframe("agentic_decisions.csv", df, "agentic")

        stats = self.agent.stats()
        requested_mask = df["target_requested"].eq(True) if not df.empty else pd.Series(dtype=bool)
        grounded_values = df.loc[requested_mask, "target_grounded"] if not df.empty else pd.Series(dtype=float)

        # Derive a lightweight action audit column before any grouped rates are computed.
        if not df.empty and "action" not in df.columns:
            df["action"] = df["decision"].apply(
                lambda x: x.get("action") if isinstance(x, dict) else None
            )
            self.artifacts.write_dataframe("agentic_decisions.csv", df, "agentic")

        positives_df = df[df["label"] == 1] if not df.empty else df
        negatives_df = df[df["label"] == 0] if not df.empty else df

        summary = {
            "enabled": True,
            "local_only": True,
            "execution_mode": self.execution_mode,
            "active_llm_inference": bool(stats.get("llm_calls", 0) > 0 and stats.get("llm_success", 0) > 0),
            "sample_size": len(indices),
            "sample_positive_count": int((df["label"] == 1).sum()) if not df.empty else 0,
            "sample_negative_count": int((df["label"] == 0).sum()) if not df.empty else 0,
            "sample_family_counts": {
                str(name): int(count)
                for name, count in (
                    df.loc[df["label"] == 1, "anomaly_types"].explode().value_counts().items()
                    if not df.empty
                    else []
                )
            },
            "sample_roles": {
                str(name): int(count)
                for name, count in (df["sample_role"].value_counts().items() if not df.empty else [])
            },
            "lm_success_rate": float(stats["llm_success"] / max(stats["llm_calls"], 1)),
            # Fallback rate is a fraction of decision rows, not an ill-defined
            # fallback/LLM-request ratio (which can exceed 100% in fallback-only mode).
            "fallback_rate": float(stats["fallback"] / max(len(indices), 1)),
            "target_grounding_rate_requested": (
                float(pd.Series(grounded_values).mean()) if len(grounded_values) else float("nan")
            ),
            "target_requested_count": int(requested_mask.sum()) if not df.empty else 0,
            "no_action_rate_clean": (
                float((negatives_df["action"] == "NO_ACTION").mean())
                if not negatives_df.empty else float("nan")
            ),
            "intervention_rate_clean": (
                float((negatives_df["action"] != "NO_ACTION").mean())
                if not negatives_df.empty else float("nan")
            ),
            "intervention_rate_anomalous": (
                float((positives_df["action"] != "NO_ACTION").mean())
                if not positives_df.empty else float("nan")
            ),
            "agent_stats": stats,
            "llm_error_fallback_count": int(self.llm_error_fallback_count),
            "counterfactual_check": do_cf,
        }
        self.artifacts.write_json("agentic_summary.json", summary, "agentic")
        return summary

# TEMPORAL_SNA_V6_V13_AGENTIC_ROLE_BRIDGE
# Runtime-only bridge: preserve this locally customized evaluator source.
from app.agent.lm_studio_client import LMStudioClient as _TemporalSnaLMStudioClientV13
from app.agent.lm_studio_runtime_patch import patch_lm_studio_client as _temporal_sna_patch_lm_client_v13
_temporal_sna_patch_lm_client_v13(_TemporalSnaLMStudioClientV13)
from app.research.agentic_role_bridge import install_agentic_role_bridge as _temporal_sna_install_roles_v13
_temporal_sna_install_roles_v13(LocalAgenticEvaluator)

