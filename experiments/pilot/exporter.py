"""
Pilot Exporter
==============
Writes pilot output tree:

    experiments/results/pilot_<timestamp>/
    ├── pilot/
    │   ├── manifest.json
    │   ├── runs.csv
    │   ├── summary.json
    │   ├── per_injection_results.csv
    │   ├── per_window_results.csv
    │   ├── structural_effect.csv
    │   ├── fusion_retention.csv
    │   └── threshold_study.csv
    └── tier2/            (empty — full run writes here later)

Frozen design §14.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.pilot.threshold_eval import (
    evaluate_all_thresholds,
    compute_fusion_retention,
)

logger = logging.getLogger(__name__)


class PilotExporter:
    def __init__(self, experiment_id: str, root: str = "experiments/results"):
        self.experiment_id = experiment_id
        self.root = Path(root) / experiment_id
        self.pilot_dir = self.root / "pilot"
        self.tier2_dir = self.root / "tier2"
        self.pilot_dir.mkdir(parents=True, exist_ok=True)
        self.tier2_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def write_all(
        self,
        results: list,
        meta: dict,
        base_config: dict,
        thresholds: list[float],
        detectors: list[str],
    ) -> dict:
        manifest = self._write_manifest(base_config, meta, thresholds, detectors)
        runs_rows = self._write_runs(results)
        per_inj_rows = self._write_per_injection(results, thresholds, detectors)
        per_win_rows = self._write_per_window(results, detectors)
        structural_rows = self._write_structural(results)
        fusion_rows = self._write_fusion_retention(results)
        threshold_rows = self._write_threshold_study(per_inj_rows)
        summary = self._write_summary(results, runs_rows, per_inj_rows, meta)

        return {
            "experiment_id": self.experiment_id,
            "root": str(self.root),
            "pilot_dir": str(self.pilot_dir),
            "manifest": str(self.pilot_dir / "manifest.json"),
            "runs": str(self.pilot_dir / "runs.csv"),
            "per_injection": str(self.pilot_dir / "per_injection_results.csv"),
            "per_window": str(self.pilot_dir / "per_window_results.csv"),
            "structural": str(self.pilot_dir / "structural_effect.csv"),
            "fusion": str(self.pilot_dir / "fusion_retention.csv"),
            "threshold_study": str(self.pilot_dir / "threshold_study.csv"),
            "summary": str(self.pilot_dir / "summary.json"),
            "counts": {
                "runs": len(runs_rows),
                "per_injection": len(per_inj_rows),
                "per_window": len(per_win_rows),
                "structural": len(structural_rows),
                "fusion": len(fusion_rows),
                "threshold_study": len(threshold_rows),
            },
        }

    # ------------------------------------------------------------------
    def _write_manifest(self, base_cfg, meta, thresholds, detectors) -> dict:
        manifest = {
            "experiment_id": self.experiment_id,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "kind": "pilot",
            "dataset": base_cfg["dataset"]["name"],
            "mode": "sample",
            "track_a_events": 5000,
            "track_b_events": 50000,
            "window_minutes": 15,
            "warmup_windows": 22,
            "tolerance": 2,
            "thresholds": thresholds,
            "detectors": detectors,
            "anomaly_types": ["EDGE_BURST", "COORDINATED_GROUP"],
            "severity": "medium",
            "seeds": [42, 100],
            "total_runs": meta.get("n_runs"),
            "total_runtime_seconds": meta.get("total_runtime_seconds"),
            "track_b_targets": meta.get("track_b_targets", {}),
        }
        with (self.pilot_dir / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)
        return manifest

    # ------------------------------------------------------------------
    def _write_runs(self, results: list) -> list[dict]:
        rows = []
        for r in results:
            row = r.to_dict()
            rows.append(row)
        self._write_csv("runs.csv", rows)
        return rows

    # ------------------------------------------------------------------
    def _write_per_injection(
        self,
        results: list,
        thresholds: list[float],
        detectors: list[str],
    ) -> list[dict]:
        rows: list[dict] = []
        for r in results:
            for det in detectors:
                scores = r.detector_scores.get(det, {})
                if not scores:
                    continue
                detections = evaluate_all_thresholds(
                    scores_by_window=scores,
                    thresholds=thresholds,
                    ground_truth_start=r.anomaly_start_window,
                    ground_truth_end=r.anomaly_end_window,
                    tolerance=2,
                )
                for dm in detections:
                    row = {
                        "run_id": r.run_id,
                        "seed": r.seed,
                        "track": r.track,
                        "anomaly_type": r.anomaly_type,
                        "severity": r.severity,
                        "injection_id": r.injection_id,
                        "anomaly_start_window": r.anomaly_start_window,
                        "anomaly_end_window": r.anomaly_end_window,
                        "target_window": r.target_window,
                        "detector": det,
                        **dm.to_dict(),
                    }
                    rows.append(row)
        self._write_csv("per_injection_results.csv", rows)
        return rows

    # ------------------------------------------------------------------
    def _write_per_window(self, results: list, detectors: list[str]) -> list[dict]:
        rows: list[dict] = []
        for r in results:
            for det in detectors:
                scores = r.detector_scores.get(det, {})
                for wid, sc in sorted(scores.items()):
                    rows.append({
                        "run_id": r.run_id,
                        "seed": r.seed,
                        "track": r.track,
                        "anomaly_type": r.anomaly_type,
                        "injection_id": r.injection_id,
                        "detector": det,
                        "window_id": wid,
                        "score": round(float(sc), 6),
                    })
        self._write_csv("per_window_results.csv", rows)
        return rows

    # ------------------------------------------------------------------
    def _write_structural(self, results: list) -> list[dict]:
        rows: list[dict] = []
        for r in results:
            d = r.structural_deltas
            rows.append({
                "run_id": r.run_id,
                "seed": r.seed,
                "track": r.track,
                "anomaly_type": r.anomaly_type,
                "severity": r.severity,
                "injection_id": r.injection_id,
                "position": "target",
                "delta_density": round(d.get("delta_density", 0.0), 8),
                "delta_avg_degree": round(d.get("delta_avg_degree", 0.0), 6),
                "delta_clustering": round(d.get("delta_clustering", 0.0), 6),
                "delta_modularity": round(d.get("delta_modularity", 0.0), 6),
                "delta_community_count": d.get("delta_community_count", 0),
                "delta_giant_component_ratio": round(
                    d.get("delta_giant_component_ratio", 0.0), 6
                ),
            })
        self._write_csv("structural_effect.csv", rows)
        return rows

    # ------------------------------------------------------------------
    def _write_fusion_retention(self, results: list) -> list[dict]:
        rows: list[dict] = []
        for r in results:
            z = r.detector_scores.get("zscore", {})
            e = r.detector_scores.get("ewma", {})
            f = r.detector_scores.get("fusion", {})
            if not (z and e and f):
                continue
            fr = compute_fusion_retention(
                zscore_scores=z,
                ewma_scores=e,
                fusion_scores=f,
                target_window=r.target_window,
                tolerance=2,
            )
            rows.append({
                "run_id": r.run_id,
                "seed": r.seed,
                "track": r.track,
                "anomaly_type": r.anomaly_type,
                "severity": r.severity,
                "injection_id": r.injection_id,
                **fr.to_dict(),
            })
        self._write_csv("fusion_retention.csv", rows)
        return rows

    # ------------------------------------------------------------------
    def _write_threshold_study(self, per_injection_rows: list[dict]) -> list[dict]:
        keys = [
            "run_id", "seed", "track", "anomaly_type", "severity",
            "injection_id", "detector", "threshold", "precision", "recall",
            "f1", "pr_auc", "false_alarm_rate", "detection_delay",
        ]
        rows = [{k: r.get(k) for k in keys} for r in per_injection_rows]
        self._write_csv("threshold_study.csv", rows)
        return rows

    # ------------------------------------------------------------------
    def _write_summary(
        self,
        results: list,
        runs_rows: list[dict],
        per_inj_rows: list[dict],
        meta: dict,
    ) -> dict:
        track_counts = {"A": 0, "B": 0}
        for r in results:
            track_counts[r.track] = track_counts.get(r.track, 0) + 1

        type_counts = {}
        for r in results:
            type_counts[r.anomaly_type] = type_counts.get(r.anomaly_type, 0) + 1

        detections_by_detector_thr: dict[str, dict[str, int]] = {}
        for row in per_inj_rows:
            det = row["detector"]
            thr = str(row["threshold"])
            detections_by_detector_thr.setdefault(det, {})
            detections_by_detector_thr[det].setdefault(thr, 0)
            if row.get("detected"):
                detections_by_detector_thr[det][thr] += 1

        summary = {
            "experiment_id": self.experiment_id,
            "kind": "pilot",
            "n_runs": len(results),
            "n_per_injection_rows": len(per_inj_rows),
            "expected_per_injection_rows": 8 * 5 * 3,
            "track_counts": track_counts,
            "anomaly_type_counts": type_counts,
            "vp_success_count": sum(1 for r in results if r.volume_preservation_success),
            "vp_applicable_count": sum(1 for r in results if r.track == "B"),
            "detections_by_detector_threshold": detections_by_detector_thr,
            "total_runtime_seconds": meta.get("total_runtime_seconds"),
            "track_b_targets": meta.get("track_b_targets", {}),
        }
        with (self.pilot_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        return summary

    # ------------------------------------------------------------------
    def _write_csv(self, name: str, rows: list[dict]) -> None:
        path = self.pilot_dir / name
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        keys: list[str] = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    keys.append(k)
                    seen.add(k)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for row in rows:
                flat = {
                    k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                    for k, v in row.items()
                }
                w.writerow(flat)