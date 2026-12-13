"""Multi-seed research robustness suite.

Extends the existing Benchmark v5 multi-seed runner with paired mitigation and
agentic robustness aggregation. Every seed is executed independently, while the
per-seed mitigation comparison keeps the deterministic, fixed-policy, and
LM-selected decisions on the same sampled windows.

This module is additive research infrastructure. It does not modify the frozen
traditional baseline implementation.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import json

import numpy as np
import pandas as pd

from app.research.orchestrator import ResearchOrchestrator
from app.research.protocol_guard import validate_research_config
from app.research.decision_sensitivity import make_policy_grid


MITIGATION_NUMERIC_COLUMNS = (
    "accepted_rate",
    "mean_reduction_pct",
    "median_reduction_pct",
    "harm_rate",
    "mean_intervention_cost",
)

AGENTIC_NUMERIC_COLUMNS = (
    "lm_success_rate",
    "fallback_rate",
    "target_grounding_rate_requested",
    "intervention_rate_clean",
    "intervention_rate_anomalous",
)


class ResearchSeedSuite:
    """Run the research experiment across independent seeds and aggregate results."""

    def __init__(self, base_config: dict[str, Any], seeds: Iterable[int]):
        self.base_config = deepcopy(base_config)
        self.seeds = [int(s) for s in seeds]
        if not self.seeds:
            raise ValueError("At least one seed is required")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be unique")

    @staticmethod
    def _load_csv(path: Path) -> pd.DataFrame:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    @staticmethod
    def _aggregate_by_seed(
        frame: pd.DataFrame,
        group_cols: list[str],
        seed_col: str = "seed",
    ) -> pd.DataFrame:
        """Aggregate sample-level results within each seed first, then across seeds.

        This avoids treating every sampled window as an independent replicate when
        estimating cross-seed variability.
        """
        if frame.empty:
            return pd.DataFrame()

        work = frame.copy()
        if "accepted" in work.columns:
            work["accepted"] = work["accepted"].astype(str).str.lower().map(
                {"true": 1.0, "false": 0.0}
            )
        if "reduction_pct" in work.columns:
            work["reduction_pct"] = pd.to_numeric(work["reduction_pct"], errors="coerce")
        if "intervention_cost" in work.columns:
            work["intervention_cost"] = pd.to_numeric(
                work["intervention_cost"], errors="coerce"
            )

        if "harm_rate" not in work.columns:
            work["harm"] = work["reduction_pct"] < 0
        else:
            work["harm"] = pd.to_numeric(work["harm_rate"], errors="coerce")

        sample_group_cols = [seed_col] + group_cols
        records: list[dict[str, Any]] = []
        for keys, group in work.groupby(sample_group_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = {seed_col: int(keys[0])}
            for col, value in zip(group_cols, keys[1:]):
                row[col] = value
            row["n"] = int(len(group))
            accepted = pd.to_numeric(group["accepted"], errors="coerce") if "accepted" in group else pd.Series(dtype=float)
            reduction = pd.to_numeric(group["reduction_pct"], errors="coerce") if "reduction_pct" in group else pd.Series(dtype=float)
            cost = pd.to_numeric(group["intervention_cost"], errors="coerce") if "intervention_cost" in group else pd.Series(dtype=float)
            harm = pd.to_numeric(group["harm"], errors="coerce")
            row["accepted_rate"] = float(accepted.mean()) if accepted.notna().any() else np.nan
            row["mean_reduction_pct"] = float(reduction.mean()) if reduction.notna().any() else np.nan
            row["median_reduction_pct"] = float(reduction.median()) if reduction.notna().any() else np.nan
            row["harm_rate"] = float(harm.mean()) if len(harm) else np.nan
            row["mean_intervention_cost"] = float(cost.mean()) if cost.notna().any() else np.nan
            records.append(row)

        per_seed = pd.DataFrame(records)
        if per_seed.empty:
            return per_seed

        agg_rows: list[dict[str, Any]] = []
        for keys, group in per_seed.groupby(group_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = {col: value for col, value in zip(group_cols, keys)}
            row["n_seeds"] = int(group[seed_col].nunique())
            for col in ("n",) + MITIGATION_NUMERIC_COLUMNS:
                vals = pd.to_numeric(group[col], errors="coerce").dropna()
                row[f"{col}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan)
            agg_rows.append(row)

        return pd.DataFrame(agg_rows)

    @staticmethod
    def _aggregate_agentic(per_seed_agentic: pd.DataFrame) -> pd.DataFrame:
        if per_seed_agentic.empty:
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        for col in AGENTIC_NUMERIC_COLUMNS:
            if col not in per_seed_agentic.columns:
                continue
            vals = pd.to_numeric(per_seed_agentic[col], errors="coerce").dropna()
            rows.append({
                "metric": col,
                "n_seeds": int(per_seed_agentic["seed"].nunique()),
                "mean": float(vals.mean()) if len(vals) else np.nan,
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else np.nan),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def _validate_mitigation_pairing(frame: pd.DataFrame, expected_sample_size: int) -> dict[str, Any]:
        if frame.empty:
            return {"ok": False, "reason": "missing_comparison"}
        required = {"window_id", "approach", "policy", "cf_evaluated"}
        missing = sorted(required - set(frame.columns))
        if missing:
            return {"ok": False, "reason": f"missing_columns:{','.join(missing)}"}

        windows = set(pd.to_numeric(frame["window_id"], errors="coerce").dropna().astype(int).tolist())
        counts = frame.groupby("approach")["window_id"].nunique().to_dict()
        expected = {
            "deterministic_fallback": expected_sample_size,
            "fixed_policy": expected_sample_size,
            "lm_selected": expected_sample_size,
        }
        checks = {k: int(counts.get(k, 0)) == v for k, v in expected.items()}
        fixed_policies = frame.loc[frame["approach"] == "fixed_policy", "policy"].nunique()
        checks["fixed_policy_count_consistent"] = int(fixed_policies) > 0
        return {
            "ok": bool(checks["deterministic_fallback"] and checks["fixed_policy"] and checks["lm_selected"] and checks["fixed_policy_count_consistent"]),
            "unique_sample_windows": len(windows),
            "windows_by_approach": {k: int(v) for k, v in counts.items()},
            "fixed_policy_count": int(fixed_policies),
            "checks": checks,
        }

    def run(self, max_windows: int | None = None, benchmark_mode: str = "on") -> dict[str, Any]:
        collective_cfg = dict(self.base_config.get("collective_controller", {}) or {})
        sensitivity_cfg = dict(collective_cfg.get("decision_sensitivity", {}) or {})
        fixed_eval_cfg = dict(collective_cfg.get("fixed_policy_counterfactual_evaluation", {}) or {})
        sensitivity_enabled = bool(collective_cfg.get("enabled", False) and sensitivity_cfg.get("enabled", False))
        fixed_eval_enabled = bool(collective_cfg.get("enabled", False) and fixed_eval_cfg.get("enabled", False))
        protocol_audit = validate_research_config(
            self.base_config, benchmark_mode=benchmark_mode, max_windows=max_windows
        )
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = Path(
            self.base_config.get("run", {}).get("artifact_root", "research_runs")
        ) / f"suite_{started}"
        root.mkdir(parents=True, exist_ok=True)

        rows: list[pd.DataFrame] = []
        type_rows: list[pd.DataFrame] = []
        mitigation_rows: list[pd.DataFrame] = []
        mitigation_family_rows: list[pd.DataFrame] = []
        agentic_rows: list[dict[str, Any]] = []
        members: list[dict[str, Any]] = []

        mitigation_cfg = self.base_config.get("mitigation_comparison", {}) or {}
        mitigation_enabled = bool(mitigation_cfg.get("enabled", False))
        mitigation_sample_size = int(mitigation_cfg.get("sample_size", self.base_config.get("agentic", {}).get("sample_size", 24)))
        agentic_enabled = bool(self.base_config.get("agentic", {}).get("enabled", False))

        for seed in self.seeds:
            cfg = deepcopy(self.base_config)
            cfg.setdefault("run", {})["artifact_root"] = str(root)
            cfg["run"]["run_id"] = f"seed_{seed}"
            cfg["run"]["benchmark_mode"] = benchmark_mode
            cfg["run"]["seed_override"] = seed
            if max_windows is not None:
                cfg["run"]["max_windows"] = max_windows
            cfg.setdefault("benchmark", {})["_seed_override"] = seed
            protocol_cfg = cfg.setdefault("benchmark", {}).setdefault("protocol", {})
            rotation_map = protocol_cfg.get("_family_rotation_offset_by_seed", {}) or {}
            rotation_value = rotation_map.get(str(int(seed)))
            if rotation_value is None:
                protocol_cfg.pop("_family_rotation_offset", None)
            else:
                protocol_cfg["_family_rotation_offset"] = int(rotation_value)

            for _, mc in cfg.get("models", {}).items():
                if not isinstance(mc, dict):
                    continue
                if "random_state" in mc or mc.get("family") in {"dl", "gnn"}:
                    mc["random_state"] = int(seed)

            summary = ResearchOrchestrator(cfg).run()
            run_id = summary["run_id"]
            run_root = root / run_id

            sensitivity_record: dict[str, Any] = {"enabled": False, "status": "not_requested"}
            if sensitivity_enabled:
                cc_summary_path = run_root / "collective_controller" / "collective_summary.json"
                sensitivity_json_path = run_root / "collective_controller" / "decision_sensitivity" / "decision_sensitivity.json"
                sensitivity_summary_path = run_root / "collective_controller" / "decision_sensitivity" / "decision_sensitivity_summary.csv"
                sensitivity_window_path = run_root / "collective_controller" / "decision_sensitivity" / "decision_sensitivity_per_window.csv"
                counterfactual_path = run_root / "collective_controller" / "decision_sensitivity" / "counterfactual_panel.jsonl"
                missing = [str(p) for p in (cc_summary_path, sensitivity_json_path, sensitivity_summary_path, sensitivity_window_path, counterfactual_path) if not p.is_file()]
                if missing:
                    raise RuntimeError(
                        f"seed {seed} completed without required decision-sensitivity artifacts; "
                        f"stopping before spending time on later seeds. Missing: {missing}"
                    )
                cc_summary = json.loads(cc_summary_path.read_text(encoding="utf-8"))
                sensitivity_meta = json.loads(sensitivity_json_path.read_text(encoding="utf-8"))
                if cc_summary.get("sample_partition") != "validation" or sensitivity_meta.get("sample_partition") != "validation":
                    raise RuntimeError(
                        f"seed {seed} sensitivity outputs are not validation-only: "
                        f"controller={cc_summary.get('sample_partition')!r}, sensitivity={sensitivity_meta.get('sample_partition')!r}"
                    )
                sens_frame = pd.read_csv(sensitivity_summary_path)
                required_sens_columns = {"policy_id", "sample_partition", "n_labeled"}
                absent_columns = sorted(required_sens_columns - set(sens_frame.columns))
                if absent_columns:
                    raise RuntimeError(f"seed {seed} sensitivity summary missing columns: {absent_columns}")
                if sens_frame.empty or set(sens_frame["sample_partition"].dropna().astype(str)) != {"validation"}:
                    raise RuntimeError(f"seed {seed} sensitivity summary is empty or contains non-validation rows")
                if not (pd.to_numeric(sens_frame["n_labeled"], errors="coerce").fillna(0) > 0).all():
                    raise RuntimeError(f"seed {seed} sensitivity summary includes a wiring-only/unlabeled row")
                expected_variants = len(make_policy_grid(
                    sensitivity_cfg.get("grid"), base_policy=collective_cfg.get("decision_policy", {})
                ))
                actual_variants = int(sens_frame["policy_id"].nunique())
                if actual_variants != expected_variants:
                    raise RuntimeError(
                        f"seed {seed} produced {actual_variants} policy variants; expected {expected_variants}. "
                        "Do not aggregate partial sensitivity runs."
                    )
                window_frame = pd.read_csv(sensitivity_window_path)
                if window_frame.empty or set(window_frame["sample_partition"].dropna().astype(str)) != {"validation"}:
                    raise RuntimeError(f"seed {seed} per-window sensitivity artifact is empty or not validation-only")
                sensitivity_record = {
                    "enabled": True,
                    "status": "passed",
                    "sample_partition": "validation",
                    "policy_variant_count": actual_variants,
                    "labeled_validation_windows": int(pd.to_numeric(sens_frame["n_labeled"], errors="coerce").max()),
                    "counterfactual_panel_artifact_present": True,
                    "counterfactual_panel_rows": sum(1 for line in counterfactual_path.read_text(encoding="utf-8").splitlines() if line.strip()),
                    "summary_csv": str(sensitivity_summary_path),
                }

            fixed_eval_record: dict[str, Any] = {"enabled": False, "status": "not_requested"}
            if fixed_eval_enabled:
                cc_summary_path = run_root / "collective_controller" / "collective_summary.json"
                fixed_json = run_root / "collective_controller" / "fixed_policy_counterfactual_evaluation" / "summary.json"
                fixed_csv = run_root / "collective_controller" / "fixed_policy_counterfactual_evaluation" / "summary.csv"
                fixed_rows = run_root / "collective_controller" / "fixed_policy_counterfactual_evaluation" / "per_window.csv"
                fixed_panel = run_root / "collective_controller" / "fixed_policy_counterfactual_evaluation" / "counterfactual_panel.jsonl"
                missing = [str(p) for p in (cc_summary_path, fixed_json, fixed_csv, fixed_rows, fixed_panel) if not p.is_file()]
                if missing:
                    raise RuntimeError(f"seed {seed} completed without required frozen-policy held-out artifacts. Missing: {missing}")
                cc_summary = json.loads(cc_summary_path.read_text(encoding="utf-8"))
                fixed_meta = json.loads(fixed_json.read_text(encoding="utf-8"))
                if cc_summary.get("sample_partition") != "test" or fixed_meta.get("sample_partition") != "test":
                    raise RuntimeError(f"seed {seed} fixed-policy evaluation is not test-partition only")
                if int(fixed_meta.get("policy_variant_count", -1)) != 1:
                    raise RuntimeError(f"seed {seed} fixed-policy held-out evaluation must apply exactly one frozen policy")
                if fixed_meta.get("threshold_selection_on_test") is not False or fixed_meta.get("actions_executed") is not False:
                    raise RuntimeError(f"seed {seed} held-out run has unsafe threshold/action-execution metadata")
                fixed_frame = pd.read_csv(fixed_csv)
                per_window_frame = pd.read_csv(fixed_rows)
                if fixed_frame.empty or per_window_frame.empty:
                    raise RuntimeError(f"seed {seed} fixed-policy held-out result artifacts are empty")
                if set(fixed_frame["sample_partition"].dropna().astype(str)) != {"test"} or set(per_window_frame["sample_partition"].dropna().astype(str)) != {"test"}:
                    raise RuntimeError(f"seed {seed} fixed-policy artifacts include non-test rows")
                fixed_eval_record = {
                    "enabled": True,
                    "status": "passed",
                    "sample_partition": "test",
                    "frozen_policy_id": fixed_meta.get("frozen_policy_id"),
                    "policy_variant_count": 1,
                    "labeled_test_windows": int(fixed_meta.get("labeled_test_windows", 0)),
                    "counterfactual_panel_rows": int(fixed_meta.get("counterfactual_panel_windows", 0)),
                    "threshold_selection_on_test": False,
                    "actions_executed": False,
                    "summary_json": str(fixed_json),
                }

            comp_path = run_root / "evaluation" / "model_comparison.csv"
            type_path = run_root / "evaluation" / "anomaly_type_comparison.csv"
            mit_path = run_root / "mitigation_comparison" / "mitigation_comparison.csv"
            mit_family_path = run_root / "mitigation_comparison" / "mitigation_comparison_family.csv"
            agent_path = run_root / "agentic" / "agentic_summary.json"

            if comp_path.exists():
                comp = pd.read_csv(comp_path)
                comp["seed"] = seed
                rows.append(comp)
            if type_path.exists():
                by_type = pd.read_csv(type_path)
                by_type["seed"] = seed
                type_rows.append(by_type)

            pairing = {"ok": True, "status": "not_requested"}
            if mitigation_enabled:
                mit = self._load_csv(mit_path)
                if not mit.empty:
                    mit["seed"] = seed
                    mitigation_rows.append(mit)
                    pairing = self._validate_mitigation_pairing(mit, mitigation_sample_size)
                    pairing["status"] = "checked"
                else:
                    pairing = {"ok": False, "status": "missing"}
                family = self._load_csv(mit_family_path)
                if not family.empty:
                    family["seed"] = seed
                    mitigation_family_rows.append(family)

            agentic_record: dict[str, Any] = {"seed": seed}
            if agent_path.exists():
                try:
                    agentic_record.update(json.loads(agent_path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    agentic_record["parse_error"] = True
            else:
                agentic_record["missing_artifact"] = True
            agentic_rows.append(agentic_record)

            members.append({
                "seed": seed,
                "run_id": run_id,
                "status": summary.get("status"),
                "n_windows": summary.get("n_windows"),
                "frozen_baseline_integrity": summary.get("frozen_baseline_integrity", {}),
                "agentic_enabled": agentic_enabled,
                "mitigation_comparison_enabled": mitigation_enabled,
                "mitigation_pairing": pairing,
                "decision_sensitivity": sensitivity_record,
                "fixed_policy_counterfactual_evaluation": fixed_eval_record,
            })

        aggregate = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        type_aggregate = pd.concat(type_rows, ignore_index=True) if type_rows else pd.DataFrame()
        mitigation_aggregate = pd.concat(mitigation_rows, ignore_index=True) if mitigation_rows else pd.DataFrame()
        mitigation_family_aggregate = pd.concat(mitigation_family_rows, ignore_index=True) if mitigation_family_rows else pd.DataFrame()
        agentic_per_seed = pd.DataFrame(agentic_rows)

        if not aggregate.empty:
            aggregate.to_csv(root / "metrics_all_seeds.csv", index=False)
            test = aggregate[aggregate["split"] == "test"].copy()
            if not test.empty:
                numeric = [c for c in ["precision", "recall", "f1", "pr_auc", "roc_auc", "false_alarm_rate"] if c in test.columns]
                summary_rows = []
                for model, frame in test.groupby("model"):
                    row = {"model": model, "n_seeds": int(frame["seed"].nunique())}
                    for col in numeric:
                        vals = pd.to_numeric(frame[col], errors="coerce").dropna()
                        row[f"{col}_mean"] = float(vals.mean()) if len(vals) else None
                        row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else None)
                    summary_rows.append(row)
                pd.DataFrame(summary_rows).to_csv(root / "test_metrics_mean_std.csv", index=False)
        if not type_aggregate.empty:
            type_aggregate.to_csv(root / "anomaly_type_metrics_all_seeds.csv", index=False)

        if not mitigation_aggregate.empty:
            mitigation_aggregate.to_csv(root / "mitigation_comparison_all_seeds.csv", index=False)
            overall = mitigation_aggregate[mitigation_aggregate["cf_evaluated"].astype(bool)].copy()
            mitigation_summary = self._aggregate_by_seed(
                overall,
                ["approach", "policy"],
                seed_col="seed",
            )
            mitigation_summary.to_csv(root / "mitigation_comparison_mean_std.csv", index=False)

        if not mitigation_family_aggregate.empty:
            mitigation_family_aggregate.to_csv(root / "mitigation_comparison_family_all_seeds.csv", index=False)

        # Family robustness is computed from the raw, per-window comparison data
        # so that each seed contributes its own family-level summary before the
        # mean/std is taken across seeds.
        if not mitigation_aggregate.empty:
            family_raw = mitigation_aggregate[
                (mitigation_aggregate["cf_evaluated"].astype(bool))
                & (pd.to_numeric(mitigation_aggregate["label"], errors="coerce") == 1)
            ].copy()
            if not family_raw.empty:
                family_summary = self._aggregate_by_seed(
                    family_raw,
                    ["approach", "policy", "family"],
                    seed_col="seed",
                )
                family_summary.to_csv(root / "mitigation_family_mean_std.csv", index=False)

        if not agentic_per_seed.empty:
            agentic_per_seed.to_csv(root / "agentic_summary_all_seeds.csv", index=False)
            agentic_summary = self._aggregate_agentic(agentic_per_seed)
            agentic_summary.to_csv(root / "agentic_robustness_mean_std.csv", index=False)

        pairing_ok = all(bool(m.get("mitigation_pairing", {}).get("ok", True)) for m in members)
        frozen_ok = all(
            m.get("frozen_baseline_integrity", {}).get("status") == "passed"
            for m in members
        )
        sensitivity_ok = all(
            m.get("decision_sensitivity", {}).get("status") == "passed"
            for m in members
        ) if sensitivity_enabled else None
        fixed_eval_ok = all(
            m.get("fixed_policy_counterfactual_evaluation", {}).get("status") == "passed"
            for m in members
        ) if fixed_eval_enabled else None
        summary = {
            "suite_id": root.name,
            "artifact_root": str(root),
            "protocol": "balanced_all_types_v1",
            "seeds": self.seeds,
            "members": members,
            "n_success": sum(m["status"] == "complete" for m in members),
            "n_requested": len(self.seeds),
            "agentic_enabled": agentic_enabled,
            "mitigation_comparison_enabled": mitigation_enabled,
            "paired_mitigation_integrity": pairing_ok if mitigation_enabled else None,
            "all_frozen_baseline_integrity_passed": frozen_ok,
            "decision_sensitivity_enabled": sensitivity_enabled,
            "decision_sensitivity_protocol_preflight": protocol_audit,
            "all_decision_sensitivity_runs_passed": sensitivity_ok,
            "fixed_policy_counterfactual_evaluation_enabled": fixed_eval_enabled,
            "all_fixed_policy_counterfactual_evaluations_passed": fixed_eval_ok,
        }
        (root / "suite_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        return summary
