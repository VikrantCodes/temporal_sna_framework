"""Dataset-generalization contract for the research layer.

The module intentionally performs schema and protocol validation first. A
cross-dataset claim is only emitted when the same canonical feature contract
and frozen-trained model are evaluated on a separate dataset.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_CANONICAL_COLUMNS = {"timestamp", "source", "target"}


class GeneralizationAudit:
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", False))

    @staticmethod
    def validate_table(path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
        elif p.suffix.lower() in {".tsv", ".txt"}:
            df = pd.read_csv(p, sep="\t")
        elif p.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(p)
        elif p.suffix.lower() == ".jsonl":
            df = pd.read_json(p, lines=True)
        else:
            raise ValueError(f"Unsupported tabular dataset format: {p.suffix}")
        cols = {str(c) for c in df.columns}
        missing = sorted(REQUIRED_CANONICAL_COLUMNS - cols)
        return {
            "path": str(p),
            "rows": int(len(df)),
            "columns": sorted(cols),
            "schema_valid": not missing,
            "missing_required": missing,
        }

    def run(self, dataset_paths: list[str | Path], artifact_manager) -> dict[str, Any]:
        """Audit raw schemas and optionally perform source-to-target evaluation.

        Schema validation alone is reported as readiness, never as a
        cross-dataset generalization result. Evaluation requires source features,
        source labels with train/validation split columns, target features, and
        independently sourced target labels.
        """
        if not self.enabled:
            return {"enabled": False, "status": "disabled"}

        reports = [self.validate_table(p) for p in (dataset_paths or [])]
        invalid = [r for r in reports if not r["schema_valid"]]
        summary: dict[str, Any] = {
            "enabled": True,
            "status": "schema_ready_not_evaluated" if reports and not invalid else "schema_error" if invalid else "awaiting_independent_dataset_and_labels",
            "datasets": reports,
            "cross_dataset_metrics": "not_claimed",
            "requires_same_fitted_model": True,
            "claim_guard": "schema validity alone does not demonstrate generalization",
        }
        if invalid:
            # Preserve the structured validation report and let the execution
            # contract classify schema_error as a failed phase. Raising here
            # used to cause RemainingResearchPhases._run_guarded to overwrite
            # this useful report with a generic exception payload.
            artifact_manager.write_json("generalization_audit.json", summary, "generalization")
            return summary

        source_features = self.config.get("source_features_csv")
        source_labels = self.config.get("source_labels_csv")
        target_features = self.config.get("target_features_csv")
        target_labels = self.config.get("target_labels_csv")
        eval_keys = (source_features, source_labels, target_features, target_labels)
        if all(eval_keys):
            from app.research.cross_dataset_evaluation import evaluate_cross_dataset_frames
            src_x = pd.read_csv(source_features)
            src_y = pd.read_csv(source_labels)
            tgt_x = pd.read_csv(target_features)
            tgt_y = pd.read_csv(target_labels)
            report, predictions = evaluate_cross_dataset_frames(
                src_x, src_y, tgt_x, tgt_y,
                source_dataset_id=str(self.config.get("source_dataset_id", "")).strip(),
                target_dataset_id=str(self.config.get("target_dataset_id", "")).strip(),
                max_false_alarm_rate=float(self.config.get("max_false_alarm_rate", 0.20)),
                n_estimators=int(self.config.get("n_estimators", 300)),
                random_state=int(self.config.get("random_state", 42)),
            )
            summary["status"] = "cross_dataset_evaluation_complete"
            summary["cross_dataset_metrics"] = "computed"
            summary["evaluation"] = report
            artifact_manager.write_dataframe("cross_dataset_predictions.csv", predictions, "generalization")
        else:
            summary["evaluation_status"] = "skipped_missing_inputs"
            summary["required_evaluation_keys"] = [
                "source_features_csv", "source_labels_csv", "target_features_csv", "target_labels_csv",
                "source_dataset_id", "target_dataset_id",
            ]
            summary["external_labels_required"] = True

        artifact_manager.write_json("generalization_audit.json", summary, "generalization")
        return summary
