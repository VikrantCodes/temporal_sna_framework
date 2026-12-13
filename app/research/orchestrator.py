from __future__ import annotations

# v5 orchestrator: balanced validation/test anomaly families, constrained
# validation calibration, per-type evaluation, delays and frozen-baseline guard.
# This is an additive research layer and does not modify the frozen baseline.

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from app.anomaly.engine import AnomalyEngine
from app.execution.environment import ExecutionEnvironment
from app.models.registry import get_model, list_models, register_enabled_reference_models
from app.research.artifacts import ArtifactManager
from app.research.benchmark import AnomalyBenchmark
from app.research.benchmark_plan import build_benchmark_plan
from app.research.calibration import select_validation_threshold
from app.research.evaluation import (
    chronological_split,
    evaluate_alerts,
    evaluate_anomaly_types,
    evaluate_injection_delays,
    evaluate_scores,
    choose_threshold,
)
from app.research.representation import RepresentationBuilder
from app.risk.risk_assessor import RiskAssessor
from app.research.statistics import paired_bootstrap_predictions, paired_bootstrap_ranking
from app.research.remaining_phases import RemainingResearchPhases
from app.research.execution_contract import build_execution_contract
from app.research.temporal_protocol import prepare_benchmark_config, temporal_support
from app.research.score_audit import audit_score_orientation, score_orientation_not_evaluated_row
from app.research.recovery_aware_evaluation import (
    build_temporal_window_roles,
    recovery_adjusted_family_metrics,
    recovery_adjusted_overall_metrics,
    recovery_aware_operating_rates,
)

logger = logging.getLogger(__name__)


# Research-only evidence hygiene. The traditional fusion score is a derived
# combination of the traditional Z-score and EWMA detector outputs; it remains
# the baseline comparator but must not cast a third, non-independent vote in
# CollectiveState fusion/agreement.
COLLECTIVE_DERIVED_REFERENCE_ONLY = frozenset({"traditional.fusion"})


def include_in_collective_evidence(model_name: str) -> bool:
    """Whether a signal is eligible to vote in CollectiveState evidence fusion."""
    return str(model_name) not in COLLECTIVE_DERIVED_REFERENCE_ONLY


def controller_training_threshold(train_scores, quantile: float = 0.95) -> float:
    """Create a label-free controller threshold from clean training scores only.

    This deliberately accepts no validation scores or labels, so validation
    labels used for standalone detector calibration cannot leak into collective
    decision agreement or policy-sensitivity results.
    """
    return float(choose_threshold(np.asarray(train_scores, dtype=float), float(quantile)))


def threshold_decisions(scores, threshold: float) -> np.ndarray:
    """Threshold finite scores; leave non-finite/warm-up scores as non-alerts.

    Non-finite raw scores are emitted as unavailable evidence by the runtime,
    so this array value is never interpreted for those windows.
    """
    values = np.asarray(scores, dtype=float)
    out = np.zeros(values.shape, dtype=np.int8)
    finite = np.isfinite(values)
    out[finite] = (values[finite] >= float(threshold)).astype(np.int8)
    return out


class ResearchOrchestrator:
    def __init__(self, config: dict):
        self.config = config
        self.env = ExecutionEnvironment()
        run_cfg = config.get("run", {})
        self.artifacts = ArtifactManager(
            run_cfg.get("artifact_root", "research_runs"),
            run_cfg.get("run_id"),
        )
        self.max_windows = run_cfg.get("max_windows")
        self.seed_override = run_cfg.get("seed_override")

    @staticmethod
    def _deep_merge(base: dict, override: dict) -> dict:
        """Recursively merge ``override`` into a copy of ``base`` (lists/scalars replace)."""
        out = dict(base)
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = ResearchOrchestrator._deep_merge(out[k], v)
            else:
                out[k] = v
        return out

    @staticmethod
    def load_config(path: str | Path, overlays: list[str | Path] | None = None) -> dict:
        """Load settings.yaml -> research config -> optional overlay files.

        Overlays (e.g. ``research_remaining.yaml``) are deep-merged last, so they
        can switch on post-v5 phases without redefining the benchmark section.
        """
        with Path(path).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        base = cfg.get("base_config", "app/config/settings.yaml")
        with Path(base).open("r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f) or {}
        merged = ResearchOrchestrator._deep_merge(
            base_cfg, {k: v for k, v in cfg.items() if k != "base_config"}
        )
        for overlay in overlays or []:
            with Path(overlay).open("r", encoding="utf-8") as f:
                ov = yaml.safe_load(f) or {}
            merged = ResearchOrchestrator._deep_merge(
                merged, {k: v for k, v in ov.items() if k != "base_config"}
            )
        return merged

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _verify_frozen_baseline(self) -> dict[str, Any]:
        manifest_path = Path(self.config.get("frozen_baseline", {}).get(
            "manifest", "experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json"
        ))
        if not manifest_path.exists():
            raise FileNotFoundError(f"Frozen baseline manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("hashes_sha256", {})
        mismatches: list[dict[str, str]] = []
        verified = 0
        for raw_path, expected_hash in expected.items():
            rel = Path(str(raw_path).replace("\\", "/"))
            if not rel.exists():
                mismatches.append({"path": str(rel), "expected": str(expected_hash), "actual": "<MISSING>"})
                continue
            actual = self._sha256(rel)
            verified += 1
            if actual != expected_hash:
                mismatches.append({"path": str(rel), "expected": str(expected_hash), "actual": actual})
        report = {
            "status": "passed" if not mismatches else "failed",
            "manifest": str(manifest_path),
            "freeze_label": manifest.get("freeze_label"),
            "baseline_run_id": manifest.get("run_id"),
            "expected_hashes": len(expected),
            "verified_hashes": verified,
            "mismatches": mismatches,
        }
        self.artifacts.write_json("frozen_baseline_integrity.json", report, "integrity")
        if mismatches:
            raise RuntimeError("Frozen baseline integrity check failed; benchmark aborted")
        return report

    @staticmethod
    def _feature_frame(feature_vectors) -> pd.DataFrame:
        rows = [fv.to_flat_dict() for fv in feature_vectors]
        df = pd.DataFrame(rows)
        if "window_id" in df:
            df = df.sort_values("window_id").reset_index(drop=True)
        return df

    @staticmethod
    def _numeric_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        exclude = {"window_id", "start_time", "end_time"}
        cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
        X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        return X, cols

    @staticmethod
    def _load_labels(path: str | None, n: int) -> np.ndarray | None:
        if not path:
            return None
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        df = pd.read_csv(p)
        if "label" not in df.columns:
            raise ValueError(f"Label file must contain 'label': {p}")
        if "window_id" in df.columns:
            out = np.full(n, np.nan)
            for _, row in df.iterrows():
                wid = int(row["window_id"])
                if 0 <= wid < n:
                    out[wid] = int(row["label"])
            return out
        if len(df) != n:
            raise ValueError(f"Label length {len(df)} != feature length {n}")
        return df["label"].to_numpy(dtype=float)

    def _score_frozen_traditional_baseline(self, feature_vectors, labels, val_idx, test_idx):
        engine = AnomalyEngine(self.config.get("anomaly", {}))
        risk_assessor = RiskAssessor(self.config.get("risk", {}))
        rows, events, risks = [], [], []
        for fv in feature_vectors:
            event = engine.process(fv)
            risk = risk_assessor.assess(event)
            per = (event.details or {}).get("per_detector", {})
            events.append(event)
            risks.append(risk)
            rows.append({
                "window_id": int(fv.window_id),
                "fusion_score": float(event.score),
                "fusion_alert": int(any(v.get("is_anomaly", False) for v in per.values())),
                "zscore_score": float(per.get("zscore", {}).get("score", 0.0)),
                "zscore_alert": int(per.get("zscore", {}).get("is_anomaly", False)),
                "ewma_score": float(per.get("ewma", {}).get("score", 0.0)),
                "ewma_alert": int(per.get("ewma", {}).get("is_anomaly", False)),
            })
        frame = pd.DataFrame(rows)
        if labels is not None:
            frame["label"] = labels
        self.artifacts.write_dataframe("traditional_baseline_scores.csv", frame, "baseline")
        if labels is None:
            return {}, frame, events, risks
        results: dict[str, Any] = {}
        detectors = {
            "traditional.zscore": ("zscore_score", "zscore_alert"),
            "traditional.ewma": ("ewma_score", "ewma_alert"),
            "traditional.fusion": ("fusion_score", "fusion_alert"),
        }
        for name, (score_col, alert_col) in detectors.items():
            scores = frame[score_col].to_numpy(dtype=float)
            alerts = frame[alert_col].to_numpy(dtype=int)
            results[name] = {
                "model": name,
                "family": "traditional",
                "native_alert_logic": True,
                "validation_metrics": evaluate_alerts(alerts[val_idx], labels[val_idx], scores[val_idx]),
                "test_metrics": evaluate_alerts(alerts[test_idx], labels[test_idx], scores[test_idx]),
                "n_scores": int(len(scores)),
                "threshold": None,
                "threshold_source": "native_detector_decision",
            }
        return results, frame, events, risks

    def _learned_threshold(self, train_scores, val_scores, val_labels):
        cal_cfg = self.config.get("calibration", {})
        if bool(cal_cfg.get("enabled", True)) and val_labels is not None and len(np.unique(val_labels)) == 2:
            return select_validation_threshold(
                val_scores,
                val_labels,
                objective=str(cal_cfg.get("objective", "f1")),
                candidate_quantiles=cal_cfg.get(
                    "candidate_quantiles",
                    [0.50, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 0.995],
                ),
                max_false_alarm_rate=cal_cfg.get("max_false_alarm_rate", 0.20),
                min_precision=cal_cfg.get("min_precision"),
            ).to_dict()
        threshold = choose_threshold(train_scores, float(self.config.get("benchmark", {}).get("threshold_quantile", 0.95)))
        return {
            "threshold": float(threshold),
            "method": "training_quantile",
            "objective": "unsupervised",
            "validation_f1": float("nan"),
            "validation_precision": float("nan"),
            "validation_recall": float("nan"),
            "validation_false_alarm_rate": float("nan"),
            "n_validation": int(len(val_scores)),
            "candidate_count": 1,
            "constraint_met": None,
            "max_false_alarm_rate": None,
            "min_precision": None,
        }

    def run(self) -> dict[str, Any]:
        integrity = self._verify_frozen_baseline()
        enabled_reference_models = register_enabled_reference_models(self.config.get("models", {}))
        self.artifacts.write_json("environment.json", self.env.summary())
        self.artifacts.write_json("available_models.json", list_models())
        self.artifacts.write_json("reference_model_registration.json", {
            "registered_for_this_run": enabled_reference_models,
            "registration_policy": "explicitly enabled in merged model config; no experimental reference model is registered by default",
            "interpretation": "MIDAS is scored prequentially on event-stream edges; TGAT/DOMINANT-inspired references use tabular features and are not paper-exact implementations",
        }, "evaluation")

        builder = RepresentationBuilder(self.config)
        bench_cfg = dict(self.config.get("benchmark", {}))
        if self.seed_override is not None:
            bench_cfg["_seed_override"] = self.seed_override
        # Derive the split guard from the actual merged research configuration,
        # not from a hard-coded benchmark constant. This covers rolling feature
        # memory plus the longest enabled sequence-model context.
        bench_cfg, temporal_protocol_audit = prepare_benchmark_config(
            bench_cfg, full_config=self.config
        )
        if self.seed_override is not None:
            bench_cfg["_seed_override"] = self.seed_override
        self.artifacts.write_json("temporal_protocol_audit.json", temporal_protocol_audit, "evaluation")
        if temporal_protocol_audit.get("effective_guard_windows", 0) > temporal_protocol_audit.get("configured_guard_windows", 0):
            logger.warning(
                "[Research] raising benchmark guard from %d to %d windows to cover model/feature history",
                temporal_protocol_audit["configured_guard_windows"],
                temporal_protocol_audit["effective_guard_windows"],
            )

        benchmark_requested = bool(bench_cfg.get("enabled", False))
        benchmark_mode = str(self.config.get("run", {}).get("benchmark_mode", "auto")).lower()
        if benchmark_mode == "off":
            benchmark_enabled = False
        elif benchmark_mode == "on":
            benchmark_enabled = benchmark_requested
        else:
            benchmark_enabled = benchmark_requested
            if benchmark_enabled and self.max_windows is not None:
                # Ask the planner itself whether the capped run is feasible; the
                # old arithmetic guard (max_windows < 0.6*max_windows + 6) only
                # fired below 15 windows and let infeasible caps crash later.
                try:
                    build_benchmark_plan(bench_cfg, n_windows=int(self.max_windows))
                except (ValueError, AssertionError) as exc:
                    benchmark_enabled = False
                    logger.info(
                        "[Research] max_windows=%s cannot host the balanced benchmark (%s); "
                        "running clean smoke run", self.max_windows, exc,
                    )

        injection_records: list[dict] = []
        test_injection_records: list[dict] = []
        annotations: list[dict] = []
        benchmark_plan: dict[str, Any] | None = None
        if benchmark_enabled:
            rep, injection_records, generated_labels, annotations, benchmark_plan = AnomalyBenchmark(bench_cfg).run(
                builder, self.max_windows
            )
            labels = np.asarray(generated_labels, dtype=float)
            test_injection_records = [
                record
                for record in injection_records
                if str(record.get("partition", "")).strip().lower() == "test"
            ]
            self.artifacts.write_json("injections.json", injection_records, "benchmark")
            self.artifacts.write_json("window_annotations.json", annotations, "benchmark")
            self.artifacts.write_json("plan.json", benchmark_plan, "benchmark")
        else:
            rep = builder.run(self.max_windows)
            labels = self._load_labels(bench_cfg.get("labels_path"), len(rep.feature_vectors))
            self.artifacts.write_json("benchmark_status.json", {
                "requested": benchmark_requested,
                "effective": False,
                "mode": benchmark_mode,
                "reason": "disabled_or_smoke_cap",
            }, "benchmark")
            annotations = [
                {"window_id": i, "positive": int(labels[i]) if labels is not None and np.isfinite(labels[i]) else 0,
                 "anomaly_types": [], "injection_ids": [], "partitions": []}
                for i in range(len(rep.feature_vectors))
            ]

        # Event-level observer metrics are generated by a tee on the normalized
        # event stream actually consumed by ReplayEngine. They do not imply that
        # the project uses Kafka/Flink or a production streaming deployment.
        self.artifacts.write_json(
            "streaming_metrics.json",
            getattr(rep, "stream_metrics", {"status": "not_available"}),
            "representation",
        )

        recovery_rows = [
            {
                "window_id": int(a["window_id"]),
                "recovery_for_families": ";".join(str(x) for x in a.get("recovery_for_families", [])),
                "recovery_for_injection_ids": ";".join(str(x) for x in a.get("recovery_for_ids", [])),
                "positive": int(a.get("positive", 0)),
            }
            for a in annotations if bool(a.get("recovery", False))
        ]
        role_frame, recovery_overlap_frame, recovery_role_audit = build_temporal_window_roles(
            annotations,
            injection_records,
            tolerance=int(bench_cfg.get("tolerance", 2)),
            forward_support=int(temporal_protocol_audit.get("max_forward_support_after_injection", 0)),
        )
        if benchmark_enabled:
            self.artifacts.write_dataframe("temporal_episode_roles.csv", role_frame, "evaluation")
            self.artifacts.write_dataframe("temporal_episode_interference.csv", recovery_overlap_frame, "evaluation")
            self.artifacts.write_json("temporal_episode_interference.json", recovery_role_audit, "evaluation")
        if recovery_rows:
            self.artifacts.write_dataframe("recovery_windows.csv", pd.DataFrame(recovery_rows), "benchmark")
        self.artifacts.write_json("temporal_protocol_audit.json", {
            **temporal_protocol_audit,
            "benchmark_enabled": bool(benchmark_enabled),
            "benchmark_protocol": benchmark_plan.get("protocol") if benchmark_plan else None,
            "benchmark_guard_windows": benchmark_plan.get("guard_windows") if benchmark_plan else None,
            "recovery_windows_marked": int(recovery_role_audit["role_counts"].get("recovery_only", 0)),
            "active_recovery_overlap_windows": int(recovery_role_audit["active_recovery_overlap_windows_n"]),
            "recovery_horizon_after_injection_windows": temporal_protocol_audit["max_forward_support_after_injection"],
            "recovery_labels_remain_clean": True,
            "interpretation": (
                "recovery-only windows remain operational negatives and are reported separately; "
                "active windows that overlap the temporal support of a prior injection are "
                "reported in temporal_episode_interference.csv and excluded from recovery-adjusted "
                "isolated-episode discrimination diagnostics"
            ),
        }, "evaluation")

        core_feature_df = self._feature_frame(rep.feature_vectors)
        _, core_numeric_names = self._numeric_matrix(core_feature_df)
        core_features_path = self.artifacts.write_dataframe("core_features.csv", core_feature_df, "representation")
        self.artifacts.write_json("dataset_stats.json", rep.dataset_stats, "representation")

        # A meaningful parity check requires the frozen-baseline reference and
        # candidate to represent the same unchanged clean stream. Do not compare
        # an injection-modified benchmark table with a clean baseline table.
        parity_cfg = self.config.get("representation_parity", {}) or {}
        if bool(parity_cfg.get("enabled", False)):
            reference_csv = parity_cfg.get("reference_feature_csv")
            if benchmark_enabled and bool(parity_cfg.get("require_clean_candidate_run", True)):
                parity_report = {
                    "enabled": True,
                    "status": "awaiting_clean_candidate_run",
                    "reason": "benchmark injection changes the candidate input; parity must compare clean same-input features",
                    "reference_feature_csv": str(reference_csv) if reference_csv else None,
                    "candidate_feature_csv": str(core_features_path),
                    "parity_passed": None,
                    "reference_provenance_verified": False,
                }
            elif not reference_csv:
                parity_report = {
                    "enabled": True,
                    "status": "awaiting_frozen_baseline_reference_feature_csv",
                    "reason": "set representation_parity.reference_feature_csv to a separately saved frozen-baseline table from the same clean input/configuration",
                    "candidate_feature_csv": str(core_features_path),
                    "parity_passed": None,
                    "reference_provenance_verified": False,
                }
            else:
                from app.research.representation_parity import compare_feature_csvs, write_parity_report
                try:
                    parity_report, parity_details = compare_feature_csvs(
                        reference_csv,
                        core_features_path,
                        atol=float(parity_cfg.get("atol", 1e-10)),
                        rtol=float(parity_cfg.get("rtol", 1e-8)),
                    )
                    write_parity_report(
                        parity_report,
                        parity_details,
                        self.artifacts.stage_dir("evaluation") / "representation_parity.json",
                        self.artifacts.stage_dir("evaluation") / "representation_parity_differences.csv",
                    )
                    parity_report["enabled"] = True
                    parity_report["candidate_is_clean_run"] = not benchmark_enabled
                    if bool(parity_cfg.get("fail_on_mismatch", False)) and not parity_report.get("parity_passed", False):
                        self.artifacts.write_json("representation_parity.json", parity_report, "evaluation")
                        raise ValueError("Configured representation parity check failed")
                except Exception as exc:
                    if isinstance(exc, ValueError) and str(exc) == "Configured representation parity check failed":
                        raise
                    parity_report = {
                        "enabled": True,
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "reference_feature_csv": str(reference_csv),
                        "candidate_feature_csv": str(core_features_path),
                        "parity_passed": False,
                        "reference_provenance_verified": False,
                    }
            self.artifacts.write_json("representation_parity.json", parity_report, "evaluation")
        else:
            parity_report = {"enabled": False, "status": "disabled"}
            self.artifacts.write_json("representation_parity.json", parity_report, "evaluation")
        extended_feature_df = None
        extended_feature_names: list[str] = []
        if rep.sna_extended_features:
            extended_df = pd.DataFrame(rep.sna_extended_features)
            if "window_id" not in extended_df or extended_df["window_id"].duplicated().any():
                raise ValueError("extended SNA table must have unique window_id values")
            extended_df = extended_df.sort_values("window_id").reset_index(drop=True)
            if extended_df["window_id"].tolist() != core_feature_df["window_id"].tolist():
                raise ValueError("extended SNA feature window IDs do not align with core features")
            self.artifacts.write_dataframe("sna_extended_features.csv", extended_df, "sna")
            from app.research.sna_extensions import feature_inventory
            self.artifacts.write_json("sna_feature_inventory.json", {
                "status": "computed", "version": "extended_sna_v1",
                "computed_windows": int(len(extended_df)),
                "feature_inventory": feature_inventory(),
                "features_used_by_default": False,
                "meaning": "research-only sidecar; enabled model feature views are declared per model",
            }, "sna")
            extended_feature_df = core_feature_df.merge(
                extended_df.drop(columns=["ext_sna_version"], errors="ignore"),
                on="window_id", how="left", validate="one_to_one", suffixes=("", "_sna")
            )
            _, extended_feature_names = self._numeric_matrix(extended_feature_df)
            self.artifacts.write_dataframe("extended_model_features.csv", extended_feature_df, "representation")
            self.artifacts.write_json("sna_feature_inventory.json", {
                "status": "computed",
                "version": "extended_sna_v1",
                "computed_windows": int(len(extended_df)),
                "core_numeric_feature_count": len(core_numeric_names),
                "core_numeric_features": core_numeric_names,
                "extended_model_numeric_feature_count": len(extended_feature_names),
                "added_numeric_features": [x for x in extended_feature_names if x not in core_numeric_names],
                "feature_inventory": feature_inventory(),
                "include_in_main_model_view": bool((self.config.get("sna_extended", {}) or {}).get("include_in_model_features", False)),
                "model_level_feature_view_override_supported": True,
                "interpretation": "extended structural/temporal metrics are computed as a research sidecar; only model configs with feature_view=extended_sna consume them unless include_in_model_features is true",
            }, "sna")
        else:
            self.artifacts.write_json("sna_feature_inventory.json", {
                "status": "disabled", "features_used_by_default": False,
                "reason": "sna_extended.enabled is false",
            }, "sna")
        use_extended_globally = bool((self.config.get("sna_extended", {}) or {}).get("include_in_model_features", False))
        feature_df = extended_feature_df if (use_extended_globally and extended_feature_df is not None) else core_feature_df
        self.artifacts.write_dataframe("features.csv", feature_df, "representation")
        X, feature_names = self._numeric_matrix(feature_df)
        X_extended = X
        if extended_feature_df is not None:
            X_extended, _ = self._numeric_matrix(extended_feature_df)
        train_idx, val_idx, test_idx = chronological_split(
            len(X),
            float(bench_cfg.get("train_fraction", 0.6)),
            float(bench_cfg.get("validation_fraction", 0.2)),
        )
        # Retain the original chronological membership before unlabeled validation/test
        # rows are excluded from fitting/evaluation, so export diagnostics do not mislabel
        # those rows as outside the split.
        raw_train_idx, raw_val_idx, raw_test_idx = train_idx.copy(), val_idx.copy(), test_idx.copy()
        train_normal_idx = train_idx
        n_unlabeled = {"validation": 0, "test": 0}
        if labels is not None:
            labels = np.asarray(labels, dtype=float)
            # Windows absent from an external label file are NaN. They are not
            # assumed benign: they are excluded from fitting AND from evaluation.
            labeled = np.isfinite(labels)
            n_unlabeled = {
                "validation": int((~labeled[val_idx]).sum()),
                "test": int((~labeled[test_idx]).sum()),
            }
            if any(n_unlabeled.values()) or (~labeled[train_idx]).any():
                logger.warning(
                    "[Research] unlabeled windows excluded (train=%d, validation=%d, test=%d)",
                    int((~labeled[train_idx]).sum()), n_unlabeled["validation"], n_unlabeled["test"],
                )
            val_idx = val_idx[labeled[val_idx]]
            test_idx = test_idx[labeled[test_idx]]
            if len(val_idx) == 0 or len(test_idx) == 0:
                raise ValueError("No labeled windows left in validation or test partition")
            train_normal_idx = train_idx[labels[train_idx] == 0]
            if len(train_normal_idx) < 4:
                raise ValueError("Too few benign chronological training windows after anomaly exclusion")
        self.artifacts.write_json("split.json", {
            "train": train_idx.tolist(), "validation": val_idx.tolist(), "test": test_idx.tolist(),
            "train_normal": train_normal_idx.tolist(), "feature_count": len(feature_names), "features": feature_names,
            "unlabeled_excluded": n_unlabeled,
        }, "evaluation")

        results: dict[str, Any] = {}
        test_predictions: dict[str, np.ndarray] = {}
        test_scores_map: dict[str, np.ndarray] = {}
        # Full-window detector outputs are retained separately for the optional
        # collective-state controller. Existing test-only maps above remain
        # unchanged for the historical pairwise statistical comparisons.
        collective_detector_scores: dict[str, np.ndarray] = {}
        collective_detector_decisions: dict[str, np.ndarray] = {}
        collective_detector_thresholds: dict[str, float | None] = {}
        collective_detector_families: dict[str, str] = {}
        collective_detector_status: dict[str, str] = {}
        recovery_eval_alerts: dict[str, np.ndarray] = {}
        model_cfgs = self.config.get("models", {})
        event_stream_matrix = None
        event_stream_window_ids = None
        event_stream_mapping_audit = None
        def prepare_event_stream_reference():
            nonlocal event_stream_matrix, event_stream_window_ids, event_stream_mapping_audit
            if event_stream_matrix is not None: return event_stream_matrix, event_stream_window_ids
            stream_events = list(getattr(rep, "event_stream", []) or [])
            stream_events.sort(key=lambda ev: getattr(ev, "timestamp", 0))
            if not stream_events:
                raise ValueError("MIDAS event_stream feature view requires streaming_metrics.capture_events or an enabled event_stream model")
            window_seconds = int(self.config.get("stream", {}).get("window_minutes", 60)) * 60
            snapshots_local = list(rep.snapshots)
            aligned_to_window = {}
            for snap in snapshots_local:
                aligned_to_window[int(snap.start_time.timestamp())] = int(snap.window_id)
            node_ids = {}
            rows = []
            window_ids_for_events = []
            skipped = 0
            for event in stream_events:
                src = str(getattr(event, "source_node", ""))
                dst = str(getattr(event, "target_node", ""))
                ts = getattr(event, "timestamp", None)
                if not src or not dst or ts is None:
                    skipped += 1; continue
                src_id = node_ids.setdefault(src, len(node_ids))
                dst_id = node_ids.setdefault(dst, len(node_ids))
                epoch = float(ts.timestamp())
                start_epoch = int(epoch // window_seconds) * window_seconds
                wid = aligned_to_window.get(start_epoch)
                if wid is None:
                    skipped += 1; continue
                rows.append((float(src_id), float(dst_id), epoch))
                window_ids_for_events.append(wid)
            if not rows: raise ValueError("MIDAS event-stream adapter produced no valid events aligned to feature windows")
            event_stream_matrix = np.asarray(rows, dtype=float)
            event_stream_window_ids = np.asarray(window_ids_for_events, dtype=int)
            event_stream_mapping_audit = {
                "status": "complete", "events_scored": int(len(rows)), "events_skipped": int(skipped),
                "unique_node_ids": int(len(node_ids)), "window_seconds": int(window_seconds),
                "score_aggregation": "max prequential edge surprise per aligned window; empty windows score 0",
                "temporal_policy": "events processed in canonical chronology; per-event score is emitted before that event updates pair/source/target counts",
                "model_scope": "MIDAS-inspired online edge surprise; reference implementation, not paper-exact MIDAS",
            }
            return event_stream_matrix, event_stream_window_ids

        for configured_name, configured_cfg in model_cfgs.items():
            collective_detector_families[configured_name] = str(configured_cfg.get("family", configured_name.split(".")[0]))
            collective_detector_status[configured_name] = "disabled" if not configured_cfg.get("enabled", True) else "not_run"
        score_orientation_rows: list[dict[str, Any]] = []
        score_orientation_stable_rows: list[dict[str, Any]] = []
        # Compute the traditional evidence stream even for an unlabeled clean
        # smoke run. Supervised metrics are only added when labels are available,
        # but the collective-state plumbing can still be exercised without labels.
        traditional_results, traditional_frame, traditional_events, traditional_risks = self._score_frozen_traditional_baseline(
            rep.feature_vectors, labels, val_idx, test_idx
        )
        if labels is not None:
            results.update(traditional_results)
        if not traditional_frame.empty:
            for name, _, alert_col in (
                ("traditional.zscore", "zscore_score", "zscore_alert"),
                ("traditional.ewma", "ewma_score", "ewma_alert"),
                ("traditional.fusion", "fusion_score", "fusion_alert"),
            ):
                score_col = {"traditional.zscore": "zscore_score", "traditional.ewma": "ewma_score", "traditional.fusion": "fusion_score"}[name]
                full_scores = traditional_frame[score_col].to_numpy(dtype=float)
                full_decisions = traditional_frame[alert_col].to_numpy(dtype=int)
                # Retain all traditional signals for their ordinary baseline
                # evaluation/pairwise comparison. Only independent primitive
                # detectors enter CollectiveState evidence.
                test_predictions[name] = full_decisions[test_idx]
                test_scores_map[name] = full_scores[test_idx]
                recovery_eval_alerts[name] = full_decisions.copy()
                if include_in_collective_evidence(name):
                    collective_detector_scores[name] = full_scores
                    collective_detector_decisions[name] = full_decisions
                    collective_detector_thresholds[name] = None  # native traditional decisions are authoritative
                    collective_detector_families[name] = "traditional"
                    collective_detector_status[name] = "complete"
                if labels is not None:
                    score_orientation_rows.append(audit_score_orientation(
                        full_scores, labels, val_idx, detector=name,
                        declared_direction="higher_is_more_anomalous",
                    ))
                    stable_val_idx = np.asarray([
                        int(i) for i in val_idx
                        if str(role_frame.iloc[int(i)]["temporal_role"]) in {"active_anomaly", "stable_clean"}
                    ], dtype=int)
                    score_orientation_stable_rows.append(audit_score_orientation(
                        full_scores, labels, stable_val_idx, detector=name,
                        declared_direction="higher_is_more_anomalous",
                    ))

        type_rows: list[dict] = []
        recovery_adjusted_type_rows: list[dict] = []
        recovery_adjusted_overall_rows: list[dict] = []
        delay_rows: list[dict] = []
        for model_name, cfg in model_cfgs.items():
            if not cfg.get("enabled", True):
                continue
            family = cfg.get("family", model_name.split(".")[0])
            try:
                model_cfg = {**cfg}
                if self.seed_override is not None and family in {"dl", "gnn"}:
                    model_cfg["random_state"] = int(self.seed_override)
                model = get_model(model_name, {**model_cfg, "device": cfg.get("device", self.config.get("device", {}).get("policy", "auto"))})
                feature_view = str(cfg.get("feature_view", "extended_sna" if use_extended_globally else "core"))
                default_input_type = ("event_stream" if feature_view == "event_stream" else ("graph_snapshots" if family == "gnn" else "feature_matrix"))
                input_type = str(cfg.get("input_type", default_input_type)).lower()
                if feature_view == "event_stream":
                    if not hasattr(model, "reset"):
                        raise TypeError("event_stream models must expose reset() and score_samples(X, update=True)")
                    event_X, event_window_ids = prepare_event_stream_reference()
                    model.reset()
                    event_scores = np.asarray(model.score_samples(event_X, update=True), dtype=float)
                    scores = np.zeros(len(rep.feature_vectors), dtype=float)
                    window_event_counts = np.zeros(len(rep.feature_vectors), dtype=int)
                    for ew, es in zip(event_window_ids, event_scores):
                        if 0 <= int(ew) < len(scores) and np.isfinite(es):
                            scores[int(ew)] = max(scores[int(ew)], float(es))
                            window_event_counts[int(ew)] += 1
                    train_scores = scores[train_normal_idx]
                    used_feature_count = None
                    model_cfg = dict(cfg)
                    model_cfg["_event_stream_mapping"] = event_stream_mapping_audit
                elif family == "gnn" and input_type == "graph_snapshots":
                    train_snaps = [rep.snapshots[i] for i in train_normal_idx]
                    model.fit(train_snaps)
                    scores = np.asarray(model.score_samples(rep.snapshots), dtype=float)
                    train_scores = np.asarray(model.score_samples(train_snaps), dtype=float)
                    used_feature_count = None
                elif family == "gnn" and input_type != "feature_matrix":
                    raise ValueError(f"unsupported input_type={input_type!r} for {family} model {model_name}")
                else:
                    if feature_view == "extended_sna":
                        if extended_feature_df is None:
                            raise ValueError("model requests feature_view=extended_sna but sna_extended.enabled is false")
                        model_X = X_extended
                    elif feature_view == "core":
                        model_X = X
                    else:
                        raise ValueError(f"unsupported feature_view={feature_view!r} for model {model_name}")
                    train_X = model_X[train_normal_idx]
                    model.fit(train_X)
                    scores = np.asarray(model.score_samples(model_X), dtype=float)
                    train_scores = np.asarray(model.score_samples(train_X), dtype=float)
                    used_feature_count = int(model_X.shape[1])

                if labels is not None:
                    declared_direction = str(model.metadata().get("score_direction", "higher_is_more_anomalous"))
                    score_orientation_rows.append(audit_score_orientation(
                        scores, labels, val_idx, detector=model_name,
                        declared_direction=declared_direction,
                    ))
                    stable_val_idx = np.asarray([
                        int(i) for i in val_idx
                        if str(role_frame.iloc[int(i)]["temporal_role"]) in {"active_anomaly", "stable_clean"}
                    ], dtype=int)
                    score_orientation_stable_rows.append(audit_score_orientation(
                        scores, labels, stable_val_idx, detector=model_name,
                        declared_direction=declared_direction,
                    ))
                val_scores = scores[val_idx]
                test_scores = scores[test_idx]
                calibration = self._learned_threshold(train_scores, val_scores, labels[val_idx] if labels is not None else None)
                # Threshold for standalone model evaluation may be selected on
                # validation labels (then evaluated once on test). Do NOT feed
                # that label-informed threshold into controller agreement while
                # policy sensitivity is evaluated on the same validation split.
                threshold = float(calibration["threshold"])
                controller_threshold = controller_training_threshold(
                    train_scores,
                    float(bench_cfg.get("threshold_quantile", 0.95)),
                )
                row = {
                    "model": model_name, "family": family, "metadata": model.metadata(), "n_scores": int(len(scores)),
                    "feature_view": "graph_snapshots" if input_type == "graph_snapshots" else feature_view,
                    "input_type": input_type,
                    "feature_count": used_feature_count,
                    "score_direction": str(model.metadata().get("score_direction", "higher_is_more_anomalous")),
                    "fit_audit": {
                        "policy": "prequential_event_stream_train_calibration" if feature_view == "event_stream" else "chronological_train_only", "input_type": input_type, "n_train_windows": int(len(train_idx)),
                        "n_benign_fit_windows": int(len(train_normal_idx)), "fit_first_index": int(train_normal_idx[0]),
                        "fit_last_index": int(train_normal_idx[-1]),
                        # Verified, not asserted: every fit window precedes every
                        # validation window, and calibration saw no more than the
                        # validation partition.
                        "fit_precedes_validation": bool(int(train_normal_idx.max()) < int(val_idx.min())),
                        "calibration_within_validation": bool(int(calibration["n_validation"]) <= len(val_idx)),
                    },
                    "threshold_source": calibration["method"], "threshold": threshold, "calibration": calibration,
                    "controller_decision_threshold": controller_threshold,
                    "controller_decision_threshold_source": "clean_training_quantile",
                }
                if feature_view == "event_stream":
                    row["event_stream_mapping"] = event_stream_mapping_audit
                    row["score_semantics"] = "prequential_max_edge_surprise_per_window"
                    row["fit_audit"].update({
                        "training_windows_are_model_fit_input": False,
                        "model_state_update": "online_prequential_edge_counts",
                        "threshold_calibration_population": "training_normal_window_max_edge_score",
                    })
                if labels is not None:
                    row["validation_metrics"] = evaluate_scores(val_scores, labels[val_idx], threshold=threshold)
                    row["test_metrics"] = evaluate_scores(test_scores, labels[test_idx], threshold=threshold)
                    pred_test = (test_scores >= threshold).astype(int)
                    for split_name, split_indices in (
                        ("validation", val_idx),
                        ("test", test_idx),
                    ):
                        per_type = evaluate_anomaly_types(
                            scores,
                            labels,
                            [a["anomaly_types"] for a in annotations],
                            split_indices,
                            threshold=threshold,
                        )
                        for r in per_type:
                            type_rows.append({
                                "model": model_name,
                                "family": family,
                                "split": split_name,
                                **r,
                            })
                        if benchmark_enabled:
                            adjusted_types = recovery_adjusted_family_metrics(
                                scores, labels, annotations, role_frame, split_indices,
                                threshold=threshold,
                            )
                            for r in adjusted_types:
                                recovery_adjusted_type_rows.append({
                                    "model": model_name, "family": family,
                                    "split": split_name, **r,
                                })
                            recovery_adjusted_overall_rows.append({
                                "model": model_name, "family": family, "split": split_name,
                                **recovery_adjusted_overall_metrics(
                                    scores, labels, role_frame, split_indices, threshold=threshold,
                                ),
                            })
                    delay_rows.extend(
                        {"model": model_name, "family": family, **r}
                        for r in evaluate_injection_delays(
                            pred_test, test_injection_records, test_idx,
                            tolerance=int(bench_cfg.get("tolerance", 2)),
                        )
                    )
                results[model_name] = row
                test_predictions[model_name] = (test_scores >= threshold).astype(int)
                test_scores_map[model_name] = test_scores
                recovery_eval_alerts[model_name] = threshold_decisions(scores, threshold)
                collective_detector_scores[model_name] = scores.copy()
                collective_detector_decisions[model_name] = threshold_decisions(scores, controller_threshold)
                collective_detector_thresholds[model_name] = controller_threshold
                collective_detector_families[model_name] = str(family)
                collective_detector_status[model_name] = "complete"
                score_df = pd.DataFrame({"window_id": core_feature_df["window_id"], "score": scores,
                                         "feature_view": "graph_snapshots" if family == "gnn" else feature_view})
                if labels is not None:
                    score_df["label"] = labels
                self.artifacts.write_dataframe(f"{model_name.replace('.', '_')}_scores.csv", score_df, "models")
            except Exception as exc:
                logger.exception("Model %s failed", model_name)
                collective_detector_status[model_name] = "failed"
                results[model_name] = {"model": model_name, "family": family, "status": "failed", "error": str(exc)}


        # Long-form, per-window score/decision table. This is the audit source for
        # the high-FPR diagnosis and risk-proxy calibration scripts. Thresholds
        # are recorded with their source; this stage never reselects them.
        try:
            split_by_idx = np.full(len(core_feature_df), "unlabeled_or_gap", dtype=object)
            split_by_idx[np.asarray(raw_train_idx, dtype=int)] = "train"
            split_by_idx[np.asarray(raw_val_idx, dtype=int)] = "validation"
            split_by_idx[np.asarray(raw_test_idx, dtype=int)] = "test"
            role_by_window = {}
            if isinstance(role_frame, pd.DataFrame) and not role_frame.empty and "window_id" in role_frame:
                role_by_window = {
                    int(r["window_id"]): r
                    for r in role_frame.to_dict(orient="records")
                    if r.get("window_id") is not None
                }
            annotation_by_window = {}
            for item in annotations or []:
                try: annotation_by_window[int(item.get("window_id"))] = item
                except (TypeError, ValueError): pass
            risk_score_by_window = {}
            risk_level_by_window = {}
            for i, risk in enumerate(traditional_risks or []):
                if i >= len(core_feature_df): break
                wid = int(core_feature_df.iloc[i]["window_id"])
                risk_score_by_window[wid] = float(risk.risk_score) if np.isfinite(float(risk.risk_score)) else np.nan
                risk_level_by_window[wid] = str(risk.risk_level)
            prediction_rows = []
            truth_labels = np.asarray(labels, dtype=float) if labels is not None else np.full(len(core_feature_df), np.nan)

            def add_window_row(model_name, family, i, score, alert, controller_alert, threshold, threshold_source, controller_threshold=None):
                wid = int(core_feature_df.iloc[i]["window_id"])
                ann = annotation_by_window.get(wid, {})
                role = role_by_window.get(wid, {})
                label_value = float(truth_labels[i]) if i < len(truth_labels) and np.isfinite(truth_labels[i]) else np.nan
                prediction_rows.append({
                    "model": str(model_name), "family": str(family), "window_id": wid,
                    "score": float(score) if score is not None and np.isfinite(float(score)) else np.nan,
                    "alert": int(alert) if alert is not None and np.isfinite(float(alert)) else np.nan,
                    "controller_alert": int(controller_alert) if controller_alert is not None and np.isfinite(float(controller_alert)) else np.nan,
                    "threshold": float(threshold) if threshold is not None and np.isfinite(float(threshold)) else np.nan,
                    "threshold_source": threshold_source,
                    "controller_threshold": float(controller_threshold) if controller_threshold is not None and np.isfinite(float(controller_threshold)) else np.nan,
                    "split": str(split_by_idx[i]), "label": label_value,
                    "temporal_role": str(role.get("temporal_role", "unknown")),
                    "active_anomaly_families": ";".join(map(str, role.get("active_anomaly_families", []) or [])) if not isinstance(role.get("active_anomaly_families"), str) else role.get("active_anomaly_families"),
                    "prior_recovery_families": ";".join(map(str, role.get("prior_recovery_families", []) or [])) if not isinstance(role.get("prior_recovery_families"), str) else role.get("prior_recovery_families"),
                    "is_recovery_only": bool(role.get("is_recovery_only", False)),
                    "is_stable_clean_control": bool(role.get("is_stable_clean_control", str(role.get("temporal_role", "")) == "stable_clean")),
                    "is_active_during_prior_recovery": bool(role.get("is_active_during_prior_recovery", str(role.get("temporal_role", "")) == "active_with_prior_recovery")),
                    "anomaly_types": ";".join(map(str, ann.get("anomaly_types", []) or [])),
                    "injection_ids": ";".join(map(str, ann.get("injection_ids", []) or [])),
                    "traditional_rule_based_risk_score": risk_score_by_window.get(wid, np.nan),
                    "traditional_rule_based_risk_level": risk_level_by_window.get(wid),
                    "seed": int(self.seed_override if self.seed_override is not None else bench_cfg.get("seed", 42)),
                    "risk_score_interpretation": "rule-based anomaly-magnitude/persistence proxy; not an independently labeled impact-risk probability",
                })

            if not traditional_frame.empty:
                for model_name, score_col, alert_col in (
                    ("traditional.zscore", "zscore_score", "zscore_alert"),
                    ("traditional.ewma", "ewma_score", "ewma_alert"),
                    ("traditional.fusion", "fusion_score", "fusion_alert"),
                ):
                    if score_col not in traditional_frame or alert_col not in traditional_frame: continue
                    arr_score = traditional_frame[score_col].to_numpy(dtype=float)
                    arr_alert = traditional_frame[alert_col].to_numpy(dtype=float)
                    for i in range(min(len(core_feature_df), len(arr_score))):
                        add_window_row(model_name, "traditional", i, arr_score[i], arr_alert[i], None, None, "native_detector_logic")
            for model_name, model_result in results.items():
                if not isinstance(model_result, dict) or model_result.get("status") == "failed": continue
                score_path = self.artifacts.run_dir / "models" / f"{model_name.replace('.', '_')}_scores.csv"
                if not score_path.exists(): continue
                score_frame = pd.read_csv(score_path)
                if "score" not in score_frame or "window_id" not in score_frame: continue
                score_map = {int(r["window_id"]): float(r["score"]) for r in score_frame.to_dict(orient="records")}
                threshold = model_result.get("threshold")
                controller_threshold = model_result.get("controller_decision_threshold")
                for i in range(len(core_feature_df)):
                    wid = int(core_feature_df.iloc[i]["window_id"])
                    score = score_map.get(wid, np.nan)
                    alert = int(score >= float(threshold)) if threshold is not None and np.isfinite(score) else None
                    ctrl_alert = int(score >= float(controller_threshold)) if controller_threshold is not None and np.isfinite(score) else None
                    add_window_row(model_name, model_result.get("family", "unknown"), i, score, alert, ctrl_alert, threshold, model_result.get("threshold_source", "unknown"), controller_threshold)
            if prediction_rows:
                self.artifacts.write_dataframe("model_window_predictions.csv", pd.DataFrame(prediction_rows), "evaluation")
                self.artifacts.write_json("model_window_prediction_contract.json", {
                    "status": "complete", "rows": len(prediction_rows),
                    "models": sorted({r["model"] for r in prediction_rows}),
                    "threshold_policy": "record existing native or learned threshold; no threshold retuning in diagnostic export",
                    "risk_score_warning": "traditional_rule_based_risk_score is a derived proxy and must not be described as independent risk calibration",
                    "labels_warning": "labels are synthetic injections or supplied external labels as recorded by this run; unlabelled windows remain NaN, not clean negatives",
                }, "evaluation")
            else:
                self.artifacts.write_json("model_window_prediction_contract.json", {"status": "blocked_no_scores_exported"}, "evaluation")
        except Exception as exc:
            logger.exception("Failed to build model_window_predictions.csv")
            self.artifacts.write_json("model_window_prediction_contract.json", {
                "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "scientific_claim": "no FPR or calibration claim should be made from this run until the export is repaired",
            }, "evaluation")

        if labels is not None and "traditional.fusion" in test_predictions:
            stats_rows = []
            base_pred = test_predictions["traditional.fusion"]
            base_score = test_scores_map["traditional.fusion"]
            test_labels = labels[test_idx]
            for model_name in sorted(test_predictions):
                if model_name == "traditional.fusion":
                    continue
                pred_stat = paired_bootstrap_predictions(
                    test_predictions[model_name], base_pred, test_labels, metric="f1",
                    n_bootstrap=int(self.config.get("statistics", {}).get("n_bootstrap", 2000)),
                    seed=int(bench_cfg.get("seed", 42)),
                )
                score_stat = paired_bootstrap_ranking(
                    test_scores_map[model_name], base_score, test_labels, metric="pr_auc",
                    n_bootstrap=int(self.config.get("statistics", {}).get("n_bootstrap", 2000)),
                    seed=int(bench_cfg.get("seed", 42)),
                )
                stats_rows.append({
                    "model": model_name, "reference": "traditional.fusion",
                    "test_f1_difference": pred_stat.get("difference"),
                    "test_f1_ci_low": pred_stat.get("ci_low"), "test_f1_ci_high": pred_stat.get("ci_high"),
                    "test_pr_auc_difference": score_stat.get("difference"),
                    "test_pr_auc_ci_low": score_stat.get("ci_low"), "test_pr_auc_ci_high": score_stat.get("ci_high"),
                    "n_bootstrap": pred_stat.get("n_bootstrap"),
                })
            if stats_rows:
                self.artifacts.write_dataframe("pairwise_bootstrap.csv", pd.DataFrame(stats_rows), "evaluation")

        if labels is not None and not traditional_frame.empty:
            for name, score_col, alert_col in (
                ("traditional.zscore", "zscore_score", "zscore_alert"),
                ("traditional.ewma", "ewma_score", "ewma_alert"),
                ("traditional.fusion", "fusion_score", "fusion_alert"),
            ):
                scores = traditional_frame[score_col].to_numpy(dtype=float)
                alerts = traditional_frame[alert_col].to_numpy(dtype=int)
                for split_name, split_indices in (("validation", val_idx), ("test", test_idx)):
                    per_type = evaluate_anomaly_types(
                        scores, labels, [a["anomaly_types"] for a in annotations], split_indices, alerts=alerts,
                    )
                    for r in per_type:
                        type_rows.append({"model": name, "family": "traditional", "split": split_name, **r})
                    if benchmark_enabled:
                        adjusted_types = recovery_adjusted_family_metrics(
                            scores, labels, annotations, role_frame, split_indices, alerts=alerts,
                        )
                        for r in adjusted_types:
                            recovery_adjusted_type_rows.append({
                                "model": name, "family": "traditional", "split": split_name, **r,
                            })
                        recovery_adjusted_overall_rows.append({
                            "model": name, "family": "traditional", "split": split_name,
                            **recovery_adjusted_overall_metrics(
                                scores, labels, role_frame, split_indices, alerts=alerts,
                            ),
                        })
                delay_rows.extend(
                    {"model": name, "family": "traditional", **r}
                    for r in evaluate_injection_delays(
                        alerts, test_injection_records, test_idx,
                        tolerance=int(bench_cfg.get("tolerance", 2)),
                    )
                )

        if not score_orientation_rows:
            if labels is None:
                score_orientation_rows.append(score_orientation_not_evaluated_row(
                    status="not_evaluated_no_ground_truth_labels",
                    reason=(
                        "Ground-truth labels were not configured for this run; score orientation "
                        "cannot be evaluated. This is an explicit not-evaluated record, not a pass."
                    ),
                ))
            else:
                score_orientation_rows.append(score_orientation_not_evaluated_row(
                    status="not_evaluated_no_scored_detectors",
                    reason=(
                        "Ground-truth labels were available, but no traditional or learned detector "
                        "produced a score-orientation audit row."
                    ),
                ))
        # Always create the required contract artifact. Runs without labels get an
        # explicit not-evaluated row instead of a misleading empty/missing file.
        self.artifacts.write_dataframe(
            "score_orientation_audit.csv", pd.DataFrame(score_orientation_rows), "evaluation"
        )
        if score_orientation_stable_rows:
            self.artifacts.write_dataframe(
                "score_orientation_stable_clean.csv", pd.DataFrame(score_orientation_stable_rows), "evaluation",
            )

        if type_rows:
            self.artifacts.write_dataframe("anomaly_type_comparison.csv", pd.DataFrame(type_rows), "evaluation")
        if recovery_adjusted_type_rows:
            self.artifacts.write_dataframe(
                "recovery_adjusted_anomaly_type_comparison.csv",
                pd.DataFrame(recovery_adjusted_type_rows), "evaluation",
            )
        if recovery_adjusted_overall_rows:
            self.artifacts.write_dataframe(
                "recovery_adjusted_overall_comparison.csv",
                pd.DataFrame(recovery_adjusted_overall_rows), "evaluation",
            )
        if benchmark_enabled and labels is not None:
            operating_rows = []
            split_map = {"validation": val_idx, "test": test_idx}
            for detector_name, alerts_full in recovery_eval_alerts.items():
                for split_name, split_indices in split_map.items():
                    operating_rows.extend(recovery_aware_operating_rates(
                        detector_name, alerts_full, role_frame, split_indices, split=split_name,
                    ))
            if operating_rows:
                self.artifacts.write_dataframe(
                    "recovery_aware_operating_rates.csv", pd.DataFrame(operating_rows), "evaluation",
                )
        if delay_rows:
            self.artifacts.write_dataframe("detection_delays.csv", pd.DataFrame(delay_rows), "evaluation")

        comparison_rows = []
        for name, row in results.items():
            for split_name in ("validation_metrics", "test_metrics"):
                metrics = row.get(split_name)
                if not isinstance(metrics, dict):
                    continue
                comparison_rows.append({
                    "model": name, "family": row.get("family"), "split": split_name.replace("_metrics", ""),
                    "n": metrics.get("n"), "positives": metrics.get("positives"), "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"), "f1": metrics.get("f1"), "pr_auc": metrics.get("pr_auc"),
                    "roc_auc": metrics.get("roc_auc"), "false_alarm_rate": metrics.get("false_alarm_rate"),
                    "false_alarm_count": metrics.get("false_alarm_count"), "threshold": metrics.get("threshold"),
                    "threshold_source": row.get("threshold_source", metrics.get("threshold_source")),
                    "controller_decision_threshold": row.get("controller_decision_threshold"),
                    "controller_decision_threshold_source": row.get("controller_decision_threshold_source"),
                    "status": metrics.get("status"),
                })
        if comparison_rows:
            self.artifacts.write_dataframe("model_comparison.csv", pd.DataFrame(comparison_rows), "evaluation")

        if recovery_rows:
            recovery_index = np.asarray(sorted({int(r["window_id"]) for r in recovery_rows}), dtype=int)
            recovery_summary_rows = []
            split_map = {"validation": val_idx, "test": test_idx}
            recovery_set = set(recovery_index.tolist())
            for split_name, split_indices in split_map.items():
                selected_recovery = np.asarray([int(i) for i in split_indices if int(i) in recovery_set], dtype=int)
                for detector_name, alerts_full in recovery_eval_alerts.items():
                    if len(selected_recovery) == 0:
                        alert_n = 0
                        rate = float("nan")
                    else:
                        selected_alerts = np.asarray(alerts_full, dtype=int)[selected_recovery]
                        alert_n = int(selected_alerts.sum())
                        rate = float(alert_n / len(selected_recovery))
                    recovery_summary_rows.append({
                        "split": split_name, "detector": detector_name,
                        "recovery_windows_n": int(len(selected_recovery)),
                        "recovery_alerts_n": alert_n,
                        "recovery_false_alarm_rate": rate,
                        "threshold_source": "native_detector_logic" if detector_name.startswith("traditional.") else "standalone_validation_calibrated_threshold",
                        "policy_selected": False,
                    })
            self.artifacts.write_dataframe("recovery_detection_summary.csv", pd.DataFrame(recovery_summary_rows), "evaluation")

        remaining_phases = RemainingResearchPhases(self.config, self.artifacts).run(
            feature_df=feature_df,
            feature_vectors=rep.feature_vectors,
            snapshots=rep.snapshots,
            traditional_events=traditional_events,
            traditional_risks=traditional_risks,
            labels=labels,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            builder=builder,
            anomaly_config=self.config.get("anomaly", {}),
            mitigation_config=self.config.get("mitigation", {}),
            sna_features=rep.sna_features,
            annotations=annotations,
            train_reference_idx=train_normal_idx,
            detector_scores=collective_detector_scores,
            detector_decisions=collective_detector_decisions,
            detector_thresholds=collective_detector_thresholds,
            detector_families=collective_detector_families,
            detector_status=collective_detector_status,
        )

        remaining_phases["representation_parity"] = parity_report
        remaining_phases["sna_extensions"] = {
            "enabled": bool((self.config.get("sna_extended", {}) or {}).get("enabled", False)),
            "status": "complete" if rep.sna_extended_features else (
                "disabled" if not bool((self.config.get("sna_extended", {}) or {}).get("enabled", False))
                else "failed_or_empty"
            ),
        }
        # Rewrite the summary artifact so the execution contract and phase JSON
        # expose exactly the same observed/pending phase statuses.
        self.artifacts.write_json("remaining_phases.json", remaining_phases, "phases")

        execution_contract = build_execution_contract(
            run_dir=self.artifacts.run_dir,
            run_id=self.artifacts.run_id,
            config=self.config,
            benchmark_enabled=benchmark_enabled,
            n_windows=len(feature_df),
            baseline_integrity=integrity,
            model_results=results,
            phase_results=remaining_phases,
        )
        self.artifacts.write_json("execution_contract.json", execution_contract)

        ran = [r for r in results.values() if isinstance(r, dict) and "fit_audit" in r]
        failed_models = sorted(k for k, r in results.items() if isinstance(r, dict) and r.get("status") == "failed")
        fit_audit_ok = bool(ran) and all(r["fit_audit"].get("fit_precedes_validation") for r in ran)
        calibration_audit_ok = bool(ran) and all(r["fit_audit"].get("calibration_within_validation") for r in ran)

        # Distinguish "the orchestrator reached the end and wrote its artifacts"
        # from "all configured phases and required artifacts satisfy the execution
        # contract". Historically this field was hard-coded to complete, even
        # when an enabled model/phase had failed or was still pending.
        summary = {
            "status": execution_contract["overall_status"],
            "execution_status": "finished",
            "status_semantics": (
                "status is the execution-contract result; execution_status=finished means "
                "the orchestrator reached report writing, not that every enabled phase passed"
            ),
            "benchmark": {"requested": benchmark_requested, "effective": benchmark_enabled, "mode": benchmark_mode},
            "run_id": self.artifacts.run_id,
            "dataset": rep.dataset_stats,
            "n_windows": len(feature_df),
            "models": results,
            # Backward-compatible aliases: existing consumers of v5 summary.json
            # still receive agentic/risk_learning, while the new phase report is
            # exposed in full under remaining_phases.
            "agentic": remaining_phases.get("agentic", {"enabled": False}),
            "risk_learning": remaining_phases.get("risk_learning", {"enabled": False}),
            "remaining_phases": remaining_phases,
            "representation_parity": parity_report,
            "execution_contract": execution_contract,
            "collective_controller": remaining_phases.get("collective_controller", {"enabled": False}),
            "frozen_baseline": self.config.get("frozen_baseline", {}),
            "frozen_baseline_integrity": integrity,
            "evaluation_protocol": {
                "benchmark_protocol": benchmark_plan.get("protocol") if benchmark_enabled and benchmark_plan else None,
                "split": "chronological",
                "train_fraction": float(bench_cfg.get("train_fraction", 0.6)),
                "validation_fraction": float(bench_cfg.get("validation_fraction", 0.2)),
                "threshold_source_for_learned_models": "validation_only_when_labels_available_else_training_only_for_standalone_metrics",
                "controller_decision_threshold_source_for_learned_models": "clean_training_quantile",
                "validation_labels_used_for_collective_decision_agreement": False,
                "collective_evidence_excluded_derived_signals": sorted(COLLECTIVE_DERIVED_REFERENCE_ONLY),
                "derived_signals_retained_for_baseline_comparison": sorted(COLLECTIVE_DERIVED_REFERENCE_ONLY),
                "calibration_max_false_alarm_rate": self.config.get("calibration", {}).get("max_false_alarm_rate"),
                "traditional_baseline_decision": "native_detector_logic",
                "per_anomaly_evaluation": True,
                "temporal_guard": temporal_protocol_audit,
                "representation_parity_status": parity_report.get("status"),
                "extended_sna_enabled": bool(rep.sna_extended_features),
                "extended_sna_features_available": int(max(0, len(extended_feature_names) - len(core_numeric_names))),
                "core_numeric_feature_count": int(len(core_numeric_names)),
                "selected_model_numeric_feature_count": int(len(feature_names)),
                "extended_sna_used_globally": bool(use_extended_globally),
                "recovery_windows_reported_separately": bool(recovery_rows),
                "validation_and_test_cover_all_configured_families": bool(benchmark_plan is None or (
                    set(r["anomaly_type"] for r in benchmark_plan["validation"]) == set(benchmark_plan["anomaly_families"])
                    and set(r["anomaly_type"] for r in benchmark_plan["test"]) == set(benchmark_plan["anomaly_families"])
                )),
                "family_coverage_scope": (benchmark_plan or {}).get("family_coverage_scope", "per_run"),
                "validation_families_in_this_run": (benchmark_plan or {}).get("validation_families", []),
                "test_families_in_this_run": (benchmark_plan or {}).get("test_families", []),
                "validation_test_seeds_disjoint": bool(
                    benchmark_plan is None
                    or benchmark_plan["validation_test_seeds_disjoint"]
                ),
                "test_split_not_used_for_threshold_selection": calibration_audit_ok,
                "test_delay_evaluation_uses_test_injections_only": True,
                "per_anomaly_negatives": "operational_clean_windows_including_recovery; see recovery_adjusted_anomaly_type_comparison.csv for stable-clean-only diagnostics",
                "recovery_aware_metrics_available": bool(benchmark_enabled and labels is not None),
                "active_recovery_overlap_windows": int(recovery_role_audit["active_recovery_overlap_windows_n"]),
            },
            "limitations": {
                # Constant fact: supervised metrics need labels.
                "labels_required_for_supervised_metrics": True,
                "supervised_metrics_available": labels is not None,
                "frozen_baseline_not_modified": True,
                # Derived from the per-model audits recorded above.
                "learned_models_fit_on_train_only": fit_audit_ok,
                "test_split_not_used_for_threshold_selection": calibration_audit_ok,
                "models_failed": failed_models,
            },
        }
        self.artifacts.write_json("summary.json", summary)
        self.artifacts.manifest({"config": self.config, "environment": self.env.summary(), "summary": summary})
        return summary
