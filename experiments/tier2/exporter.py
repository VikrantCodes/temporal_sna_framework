"""
Tier 2 Exporter
===============
Writes the full Tier 2 output tree with 8 CSV + JSON files.

Frozen design §14.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.tier2.metrics import (
    evaluate_all_thresholds,
    compute_fusion_retention,
)

logger = logging.getLogger(__name__)


class Tier2Exporter:
    def __init__(self, experiment_id: str, root: str = "experiments/results"):
        self.experiment_id = experiment_id
        self.root = Path(root) / experiment_id
        self.tier2_dir = self.root / "tier2"
        self.figures_dir = self.root / "figures"
        self.tier2_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def write_all(
        self,
        results: list,
        meta: dict,
        base_config: dict,
        thresholds: list[float],
        detectors: list[str],
    ) -> dict:
        self._write_manifest(base_config, meta, thresholds, detectors)
        per_inj = self._write_per_injection(results, thresholds, detectors)
        self._write_per_window(results, detectors)
        self._write_detector_comparison(per_inj)
        self._write_detector_by_anomaly_type(per_inj)
        structural_count = self._write_structural(results)
        fusion_count = self._write_fusion(results)
        self._write_threshold_study(per_inj)
        self._write_track_comparison(per_inj)
        self._write_summary(results, per_inj, meta)

        return {
            "experiment_id": self.experiment_id,
            "root": str(self.root),
            "counts": {
                "runs": len(results),
                "per_injection": len(per_inj),
                "structural_rows": structural_count,
                "fusion_rows": fusion_count,
            },
        }

    # ------------------------------------------------------------------
    def _write_manifest(self, base_cfg, meta, thresholds, detectors):
        m = {
            "experiment_id": self.experiment_id,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "kind": "tier2",
            "dataset": base_cfg["dataset"]["name"],
            "mode": "sample",
            "track_a_events": 5000,
            "track_b_events": 50000,
            "window_minutes": 15,
            "warmup_windows": 22,
            "tolerance": 2,
            "thresholds": thresholds,
            "detectors": detectors,
            "track_a_types": [
                "NODE_ACTIVITY_BURST", "EDGE_BURST", "COORDINATED_GROUP",
                "COMMUNITY_PERTURBATION", "TEMPORAL_DRIFT",
                "NETWORK_STRUCTURAL_CHANGE",
            ],
            "track_b_types": [
                "EDGE_BURST", "COORDINATED_GROUP",
                "COMMUNITY_PERTURBATION", "NETWORK_STRUCTURAL_CHANGE",
            ],
            "severities": ["low", "medium", "high"],
            "seeds": [42, 100, 200, 300, 400],
            "total_runs": meta.get("n_runs"),
            "total_failures": meta.get("n_failures"),
            "total_runtime_seconds": meta.get("total_runtime_seconds"),
            "track_b_windows": {f"{k[0]}|{k[1]}": v
                                for k, v in (meta.get("track_b_windows") or {}).items()},
        }
        with (self.root / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(m, f, indent=2, default=str)

    # ------------------------------------------------------------------
    def _write_per_injection(self, results, thresholds, detectors) -> list[dict]:
        rows: list[dict] = []
        for r in results:
            for det in detectors:
                scores = r.detector_scores.get(det, {})
                if not scores:
                    continue
                dets = evaluate_all_thresholds(
                    scores_by_window=scores,
                    thresholds=thresholds,
                    gt_start=r.anomaly_start_window,
                    gt_end=r.anomaly_end_window,
                    tolerance=2,
                )
                for dm in dets:
                    rows.append({
                        "run_id": r.run_id,
                        "seed": r.seed,
                        "track": r.track,
                        "anomaly_type": r.anomaly_type,
                        "severity": r.severity,
                        "mode": r.mode or "",
                        "injection_id": r.injection_id,
                        "anomaly_start_window": r.anomaly_start_window,
                        "anomaly_end_window": r.anomaly_end_window,
                        "target_window": r.target_window,
                        "detector": det,
                        **dm.to_dict(),
                    })
        self._write_csv(self.tier2_dir / "per_injection_results.csv", rows)
        return rows

    # ------------------------------------------------------------------
    def _write_per_window(self, results, detectors):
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
                        "severity": r.severity,
                        "injection_id": r.injection_id,
                        "detector": det,
                        "window_id": wid,
                        "score": round(float(sc), 6),
                    })
        self._write_csv(self.tier2_dir / "per_window_results.csv", rows)

    # ------------------------------------------------------------------
    def _write_detector_comparison(self, per_inj: list[dict]):
        """Aggregate across all runs, grouped by (detector, threshold)."""
        agg = defaultdict(lambda: {"n": 0, "tp": 0, "fa": 0, "f1_sum": 0.0,
                                    "prec_sum": 0.0, "rec_sum": 0.0,
                                    "auc_sum": 0.0, "delay_sum": 0.0,
                                    "delay_n": 0, "pre_event": 0})
        for r in per_inj:
            key = (r["detector"], r["threshold"])
            a = agg[key]
            a["n"] += 1
            a["tp"] += int(r["detected"])
            a["fa"] += int(r["false_alarm_count"])
            a["f1_sum"] += float(r["f1"])
            a["prec_sum"] += float(r["precision"])
            a["rec_sum"] += float(r["recall"])
            a["auc_sum"] += float(r["pr_auc"])
            if r["detection_delay"] is not None:
                a["delay_sum"] += int(r["detection_delay"])
                a["delay_n"] += 1
            if r.get("pre_event_alert"):
                a["pre_event"] += 1
        rows = []
        for (det, thr), a in sorted(agg.items()):
            n = max(a["n"], 1)
            rows.append({
                "detector": det,
                "threshold": thr,
                "n_runs": a["n"],
                "detections": a["tp"],
                "recall": round(a["tp"] / n, 6),
                "mean_precision": round(a["prec_sum"] / n, 6),
                "mean_recall": round(a["rec_sum"] / n, 6),
                "mean_f1": round(a["f1_sum"] / n, 6),
                "mean_pr_auc": round(a["auc_sum"] / n, 6),
                "total_false_alarms": a["fa"],
                "mean_delay": round(a["delay_sum"] / max(a["delay_n"], 1), 4),
                "pre_event_alerts": a["pre_event"],
            })
        self._write_csv(self.tier2_dir / "detector_comparison.csv", rows)

    # ------------------------------------------------------------------
    def _write_detector_by_anomaly_type(self, per_inj: list[dict]):
        agg = defaultdict(lambda: {"n": 0, "tp": 0, "f1": 0.0, "fa": 0})
        for r in per_inj:
            key = (r["detector"], r["anomaly_type"], r["threshold"])
            a = agg[key]
            a["n"] += 1
            a["tp"] += int(r["detected"])
            a["f1"] += float(r["f1"])
            a["fa"] += int(r["false_alarm_count"])
        rows = []
        for (det, atype, thr), a in sorted(agg.items()):
            n = max(a["n"], 1)
            rows.append({
                "detector": det,
                "anomaly_type": atype,
                "threshold": thr,
                "n_runs": a["n"],
                "detections": a["tp"],
                "recall": round(a["tp"] / n, 6),
                "mean_f1": round(a["f1"] / n, 6),
                "total_false_alarms": a["fa"],
            })
        self._write_csv(self.tier2_dir / "detector_by_anomaly_type.csv", rows)

    # ------------------------------------------------------------------
    def _write_structural(self, results) -> int:
        rows = []
        for r in results:
            for position, deltas in r.structural_deltas.items():
                rows.append({
                    "run_id": r.run_id,
                    "seed": r.seed,
                    "track": r.track,
                    "anomaly_type": r.anomaly_type,
                    "severity": r.severity,
                    "injection_id": r.injection_id,
                    "position": position,
                    "delta_density": round(deltas.get("delta_density", 0.0), 8),
                    "delta_avg_degree": round(deltas.get("delta_avg_degree", 0.0), 6),
                    "delta_clustering": round(deltas.get("delta_clustering", 0.0), 6),
                    "delta_modularity": round(deltas.get("delta_modularity", 0.0), 6),
                    "delta_community_count": deltas.get("delta_community_count", 0),
                    "delta_giant_component_ratio": round(
                        deltas.get("delta_giant_component_ratio", 0.0), 6),
                })
        self._write_csv(self.tier2_dir / "structural_effect.csv", rows)
        return len(rows)

    # ------------------------------------------------------------------
    def _write_fusion(self, results) -> int:
        rows = []
        for r in results:
            z = r.detector_scores.get("zscore", {})
            e = r.detector_scores.get("ewma", {})
            f = r.detector_scores.get("fusion", {})
            if not (z and e and f):
                continue
            fr = compute_fusion_retention(
                z, e, f,
                gt_start=r.anomaly_start_window,
                gt_end=r.anomaly_end_window,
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
        self._write_csv(self.tier2_dir / "fusion_retention.csv", rows)
        return len(rows)

    # ------------------------------------------------------------------
    def _write_threshold_study(self, per_inj: list[dict]):
        keys = ["run_id", "seed", "track", "anomaly_type", "severity",
                "injection_id", "detector", "threshold", "detected",
                "pre_event_alert", "detection_delay", "precision", "recall",
                "f1", "pr_auc", "false_alarm_rate"]
        rows = [{k: r.get(k) for k in keys} for r in per_inj]
        self._write_csv(self.tier2_dir / "threshold_study.csv", rows)

    # ------------------------------------------------------------------
    def _write_track_comparison(self, per_inj: list[dict]):
        """For types present in both tracks: A vs B per detector × threshold."""
        agg = defaultdict(lambda: {"A": {"n": 0, "f1": 0.0, "prec": 0.0,
                                          "rec": 0.0, "auc": 0.0, "fa": 0},
                                     "B": {"n": 0, "f1": 0.0, "prec": 0.0,
                                           "rec": 0.0, "auc": 0.0, "fa": 0}})
        for r in per_inj:
            key = (r["detector"], r["anomaly_type"], r["threshold"])
            tr = r["track"]
            a = agg[key][tr]
            a["n"] += 1
            a["f1"] += float(r["f1"])
            a["prec"] += float(r["precision"])
            a["rec"] += float(r["recall"])
            a["auc"] += float(r["pr_auc"])
            a["fa"] += int(r["false_alarm_count"])
        rows = []
        for (det, atype, thr), by_track in sorted(agg.items()):
            A, B = by_track["A"], by_track["B"]
            if A["n"] == 0 or B["n"] == 0:
                continue
            nA, nB = A["n"], B["n"]
            rows.append({
                "detector": det,
                "anomaly_type": atype,
                "threshold": thr,
                "F1_A": round(A["f1"] / nA, 6),
                "F1_B": round(B["f1"] / nB, 6),
                "delta_F1": round(A["f1"] / nA - B["f1"] / nB, 6),
                "precision_A": round(A["prec"] / nA, 6),
                "precision_B": round(B["prec"] / nB, 6),
                "delta_precision": round(A["prec"] / nA - B["prec"] / nB, 6),
                "recall_A": round(A["rec"] / nA, 6),
                "recall_B": round(B["rec"] / nB, 6),
                "delta_recall": round(A["rec"] / nA - B["rec"] / nB, 6),
                "pr_auc_A": round(A["auc"] / nA, 6),
                "pr_auc_B": round(B["auc"] / nB, 6),
                "delta_pr_auc": round(A["auc"] / nA - B["auc"] / nB, 6),
                "fa_total_A": A["fa"],
                "fa_total_B": B["fa"],
            })
        self._write_csv(self.tier2_dir / "track_comparison.csv", rows)

    # ------------------------------------------------------------------
    def _write_summary(self, results, per_inj, meta):
        by_track = defaultdict(int)
        by_type = defaultdict(int)
        by_sev = defaultdict(int)
        vp_ok = 0
        vp_total = 0
        for r in results:
            by_track[r.track] += 1
            by_type[r.anomaly_type] += 1
            by_sev[r.severity] += 1
            if r.track == "B":
                vp_total += 1
                if r.volume_preservation_success:
                    vp_ok += 1

        summary = {
            "experiment_id": self.experiment_id,
            "kind": "tier2",
            "n_runs": len(results),
            "n_failures": meta.get("n_failures", 0),
            "by_track": dict(by_track),
            "by_anomaly_type": dict(by_type),
            "by_severity": dict(by_sev),
            "vp_success": vp_ok,
            "vp_total": vp_total,
            "per_injection_rows": len(per_inj),
            "expected_per_injection_rows": 150 * 5 * 3,
            "total_runtime_seconds": meta.get("total_runtime_seconds"),
            "track_b_windows": {f"{k[0]}|{k[1]}": v
                                for k, v in (meta.get("track_b_windows") or {}).items()},
        }
        with (self.root / "tier2" / "aggregate_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)

    # ------------------------------------------------------------------
    def _write_csv(self, path: Path, rows: list[dict]) -> None:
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
                flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                        for k, v in row.items()}
                w.writerow(flat)