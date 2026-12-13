"""
Tier 3 Full Exporter
====================
Writes:
    tier3_<timestamp>/
    ├── manifest.json
    ├── tier3/
    │   ├── mitigation_results.csv
    │   ├── mitigation_summary.csv
    │   └── aggregate_summary.json
    └── figures/
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from experiments.tier3.config_full import (
    ACTIONS, LAMBDA_COST, ACCEPT_THRESHOLD, SEVERITIES, SEEDS,
)

logger = logging.getLogger(__name__)


class Tier3FullExporter:
    def __init__(self, experiment_id: str, root: str = "experiments/results"):
        self.experiment_id = experiment_id
        self.root = Path(root) / experiment_id
        self.tier3 = self.root / "tier3"
        self.figures = self.root / "figures"
        self.tier3.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)

    def write_all(self, rows: list, meta: dict, base_config: dict) -> dict:
        self._write_manifest(meta, base_config)
        self._write_results(rows)
        self._write_summary(rows)
        self._write_aggregate(rows, meta)
        return {
            "experiment_id": self.experiment_id,
            "root": str(self.root),
            "tier3_dir": str(self.tier3),
            "n_evaluations": len(rows),
        }

    def _write_manifest(self, meta, base_cfg):
        m = {
            "experiment_id": self.experiment_id,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "kind": "tier3_full",
            "dataset": base_cfg.get("dataset", {}).get("name"),
            "mode": "sample",
            "track_a_events": 5000,
            "track_b_events": 50000,
            "window_minutes": 15,
            "warmup_windows": 22,
            "lambda": LAMBDA_COST,
            "accept_threshold": ACCEPT_THRESHOLD,
            "actions": ACTIONS,
            "severities": SEVERITIES,
            "seeds": SEEDS,
            "n_configurations": meta.get("n_configurations"),
            "n_evaluations": meta.get("n_evaluations"),
            "runtime_seconds": meta.get("runtime_seconds"),
        }
        (self.root / "manifest.json").write_text(
            json.dumps(m, indent=2, default=str), encoding="utf-8"
        )

    def _write_results(self, rows):
        path = self.tier3 / "mitigation_results.csv"
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        keys = list(rows[0].to_dict().keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r.to_dict())

    def _write_summary(self, rows):
        groups: dict[tuple, list] = defaultdict(list)
        for r in rows:
            groups[(r.anomaly_type, r.track, r.action)].append(r)

        summary_rows = []
        for (atype, track, action), rs in sorted(groups.items()):
            n = len(rs)
            n_acc = sum(1 for r in rs if r.accepted)
            pos = sum(1 for r in rs if r.positive_reduction)
            neg = sum(1 for r in rs if r.negative_reduction)
            nc = sum(1 for r in rs if r.reduction == 0.0)
            acc_pos = (
                sum(1 for r in rs if r.accepted and r.positive_reduction) / n_acc
                if n_acc > 0 else 0.0
            )
            ratios = [r.reduction_ratio for r in rs]
            median_ratio = sorted(ratios)[len(ratios) // 2] if ratios else 0.0
            summary_rows.append({
                "anomaly_type": atype,
                "track": track,
                "action": action,
                "n_evaluations": n,
                "n_accepted": n_acc,
                "acceptance_rate": round(n_acc / n, 4) if n else 0.0,
                "positive_reduction_rate": round(pos / n, 4) if n else 0.0,
                "negative_reduction_rate": round(neg / n, 4) if n else 0.0,
                "no_change_rate": round(nc / n, 4) if n else 0.0,
                "accepted_positive_rate": round(acc_pos, 4),
                "mean_reduction_ratio": round(
                    sum(ratios) / n, 6) if n else 0.0,
                "median_reduction_ratio": round(median_ratio, 6),
                "mean_intervention_cost": round(
                    sum(r.intervention_cost for r in rs) / n, 6) if n else 0.0,
                "mean_mitigation_score": round(
                    sum(r.mitigation_score for r in rs) / n, 6) if n else 0.0,
                "mean_baseline_score": round(
                    sum(r.baseline_score for r in rs) / n, 6) if n else 0.0,
                "mean_counterfactual_score": round(
                    sum(r.counterfactual_score for r in rs) / n, 6) if n else 0.0,
                "baseline_saturated_rate": round(
                    sum(1 for r in rs if r.baseline_saturated) / n, 4),
                "counterfactual_saturated_rate": round(
                    sum(1 for r in rs if r.counterfactual_saturated) / n, 4),
            })

        path = self.tier3 / "mitigation_summary.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            if summary_rows:
                w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                w.writeheader()
                w.writerows(summary_rows)

    def _write_aggregate(self, rows, meta):
        n = len(rows)
        n_acc = sum(1 for r in rows if r.accepted)
        n_rej = n - n_acc
        n_na = sum(1 for r in rows if r.action == "NO_ACTION")
        by_action = defaultdict(lambda: {"n": 0, "acc": 0})
        by_sev = defaultdict(lambda: {"n": 0, "acc": 0})
        by_risk = defaultdict(lambda: {"n": 0, "acc": 0})
        by_track = defaultdict(lambda: {"n": 0, "acc": 0})

        for r in rows:
            for k, d in (("action", by_action), ("severity", by_sev),
                         ("risk_level", by_risk), ("track", by_track)):
                val = getattr(r, k)
                d[val]["n"] += 1
                if r.accepted:
                    d[val]["acc"] += 1

        agg = {
            "experiment_id": self.experiment_id,
            "kind": "tier3_full",
            "n_configurations": meta.get("n_configurations"),
            "n_evaluations": n,
            "n_accepted": n_acc,
            "n_rejected": n_rej,
            "n_no_action": n_na,
            "runtime_seconds": meta.get("runtime_seconds"),
            "by_action": {k: dict(v) for k, v in by_action.items()},
            "by_severity": {k: dict(v) for k, v in by_sev.items()},
            "by_risk_level": {k: dict(v) for k, v in by_risk.items()},
            "by_track": {k: dict(v) for k, v in by_track.items()},
        }
        (self.tier3 / "aggregate_summary.json").write_text(
            json.dumps(agg, indent=2, default=str), encoding="utf-8"
        )