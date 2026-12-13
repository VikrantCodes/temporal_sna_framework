"""
Tier 3 Pilot Exporter
=====================
Writes pilot output tree:
    tier3_pilot_<timestamp>/
    └── pilot/
        ├── manifest.json
        ├── runs.csv
        ├── summary.json
        ├── mitigation_results.csv
        └── mitigation_summary.csv
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from experiments.tier3.config import ACTIONS, LAMBDA_COST, ACCEPT_THRESHOLD

logger = logging.getLogger(__name__)


class Tier3PilotExporter:
    def __init__(self, experiment_id: str, root: str = "experiments/results"):
        self.experiment_id = experiment_id
        self.root = Path(root) / experiment_id
        self.pilot = self.root / "pilot"
        self.pilot.mkdir(parents=True, exist_ok=True)

    def write_all(self, rows: list, meta: dict, base_config: dict) -> dict:
        self._write_manifest(meta, base_config)
        self._write_results(rows)
        self._write_summary(rows)
        self._write_runs(rows)
        return {
            "experiment_id": self.experiment_id,
            "root": str(self.root),
            "pilot_dir": str(self.pilot),
            "n_evaluations": len(rows),
        }

    def _write_manifest(self, meta: dict, base_cfg: dict):
        m = {
            "experiment_id": self.experiment_id,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "kind": "tier3_pilot",
            "dataset": base_cfg.get("dataset", {}).get("name"),
            "mode": "sample",
            "lambda": LAMBDA_COST,
            "accept_threshold": ACCEPT_THRESHOLD,
            "actions": ACTIONS,
            "n_evaluations": meta.get("n_evaluations"),
            "runtime_seconds": meta.get("runtime_seconds"),
        }
        (self.pilot / "manifest.json").write_text(
            json.dumps(m, indent=2, default=str), encoding="utf-8"
        )

    def _write_results(self, rows: list):
        if not rows:
            (self.pilot / "mitigation_results.csv").write_text(
                "", encoding="utf-8"
            )
            return
        keys = list(rows[0].to_dict().keys())
        with (self.pilot / "mitigation_results.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r.to_dict())

    def _write_summary(self, rows: list):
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
                sum(1 for r in rs if r.accepted and r.positive_reduction)
                / n_acc if n_acc > 0 else 0.0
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

        with (self.pilot / "mitigation_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            if summary_rows:
                w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                w.writeheader()
                w.writerows(summary_rows)

    def _write_runs(self, rows: list):
        cfgs: dict[str, dict] = {}
        for r in rows:
            if r.run_id not in cfgs:
                cfgs[r.run_id] = {
                    "run_id": r.run_id,
                    "seed": r.seed,
                    "track": r.track,
                    "anomaly_type": r.anomaly_type,
                    "severity": r.severity,
                    "injection_id": r.injection_id,
                    "window_id": r.window_id,
                    "risk_level": r.risk_level,
                    "n_actions": 0,
                    "n_accepted": 0,
                }
            cfgs[r.run_id]["n_actions"] += 1
            if r.accepted:
                cfgs[r.run_id]["n_accepted"] += 1

        with (self.pilot / "runs.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            if cfgs:
                w = csv.DictWriter(
                    f, fieldnames=list(next(iter(cfgs.values())).keys())
                )
                w.writeheader()
                w.writerows(cfgs.values())

        s = {
            "n_configs": len(cfgs),
            "n_evaluations": len(rows),
            "n_accepted": sum(1 for r in rows if r.accepted),
            "n_rejected": sum(1 for r in rows if not r.accepted),
            "no_action_rows": sum(1 for r in rows if r.action == "NO_ACTION"),
        }
        (self.pilot / "summary.json").write_text(
            json.dumps(s, indent=2), encoding="utf-8"
        )