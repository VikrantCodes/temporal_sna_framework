#!/usr/bin/env python
"""
Phase 4 — Final Tier 3 analysis.

READ-ONLY against the frozen Tier 3 artifacts. Produces a structured
inventory and descriptive statistics.

Inputs (untouched):
    experiments/results/tier3_20260918_203702_bb1dc4/tier3/
        mitigation_results_corrected.csv
        mitigation_summary.csv
        aggregate_summary.json
        TIER3_FREEZE_MANIFEST.json

Outputs (new files only):
    experiments/tier3/final_analysis/
        inventory.json
        descriptive_by_action.csv
        descriptive_by_anomaly_type.csv
        descriptive_by_track.csv
        descriptive_by_severity.csv
        descriptive_by_risk_level.csv
        descriptive_by_type_x_track.csv
        descriptive_by_risk_x_action.csv
        outcome_split_by_action.csv
        mrq_evidence.json
        full_report.txt
"""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd


FROZEN = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results"
    r"\tier3_20260918_203702_bb1dc4\tier3"
)

OUT = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\tier3\final_analysis"
)
OUT.mkdir(parents=True, exist_ok=True)

RAW = FROZEN / "mitigation_results_corrected.csv"
SUM = FROZEN / "mitigation_summary.csv"
AGG = FROZEN / "aggregate_summary.json"
MAN = FROZEN / "TIER3_FREEZE_MANIFEST.json"

BOOL_COLS = [
    "accepted", "cf_evaluated", "positive_reduction", "negative_reduction",
    "baseline_saturated", "counterfactual_saturated",
]
NUM_COLS = [
    "baseline_score", "counterfactual_score", "reduction", "reduction_ratio",
    "reduction_pct", "edges_removed", "edges_reweighted", "edges_affected",
    "total_edges", "intervention_cost", "mitigation_score",
    "structural_delta_density", "structural_delta_avg_degree",
    "structural_delta_modularity", "structural_delta_giant_ratio",
]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = (
                df[c].astype(str).str.strip().str.lower()
                .isin(["true", "1", "yes", "t"])
            )
    for c in NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def safe_mean(s: pd.Series) -> float:
    return float(np.nanmean(s)) if len(s) else float("nan")


def safe_median(s: pd.Series) -> float:
    return float(np.nanmedian(s)) if len(s) else float("nan")


def summarise(g: pd.DataFrame) -> dict:
    n = len(g)
    n_acc = int(g["accepted"].sum())
    n_pos = int(g["positive_reduction"].sum())
    n_neg = int(g["negative_reduction"].sum())
    n_nc = n - n_pos - n_neg
    return {
        "n": n,
        "n_accepted": n_acc,
        "acceptance_rate": round(n_acc / n, 4) if n else 0.0,
        "positive_reduction_rate": round(n_pos / n, 4) if n else 0.0,
        "negative_reduction_rate": round(n_neg / n, 4) if n else 0.0,
        "no_change_rate": round(n_nc / n, 4) if n else 0.0,
        "mean_reduction_ratio": round(safe_mean(g["reduction_ratio"]), 6),
        "median_reduction_ratio": round(safe_median(g["reduction_ratio"]), 6),
        "mean_mitigation_score": round(safe_mean(g["mitigation_score"]), 6),
        "mean_intervention_cost": round(safe_mean(g["intervention_cost"]), 6),
        "mean_baseline_score": round(safe_mean(g["baseline_score"]), 6),
        "mean_counterfactual_score": round(safe_mean(g["counterfactual_score"]), 6),
        "baseline_saturated_rate": round(
            safe_mean(g["baseline_saturated"].astype(float)), 4
        ),
        "counterfactual_saturated_rate": round(
            safe_mean(g["counterfactual_saturated"].astype(float)), 4
        ),
    }


def grouped(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(by, keys))
        rec.update(summarise(g))
        rows.append(rec)
    return pd.DataFrame(rows)


def _stringify_group_keys(d: dict) -> dict:
    """Convert any tuple keys from groupby().size().to_dict() into strings."""
    out = {}
    for k, v in d.items():
        if isinstance(k, tuple):
            out["|".join(str(x) for x in k)] = int(v)
        else:
            out[str(k)] = int(v)
    return out


def main() -> None:
    raw = load_raw()
    interv = raw[raw["action"] != "NO_ACTION"].copy()
    ctrl = raw[raw["action"] == "NO_ACTION"].copy()

    with open(AGG, "r", encoding="utf-8") as f:
        agg = json.load(f)
    with open(MAN, "r", encoding="utf-8") as f:
        man = json.load(f)

    # ---------------- INVENTORY ----------------
    inv = {
        "frozen_dir": str(FROZEN),
        "n_rows_total": int(len(raw)),
        "n_unique_run_ids": int(raw["run_id"].nunique()),
        "n_actual_interventions": int(len(interv)),
        "n_no_action_controls": int(len(ctrl)),
        "n_accepted_total": int(raw["accepted"].sum()),
        "n_accepted_interventions": int(interv["accepted"].sum()),
        "n_rejected_interventions": int((~interv["accepted"]).sum()),
        "actions": _stringify_group_keys(raw["action"].value_counts().to_dict()),
        "anomaly_types": _stringify_group_keys(
            raw["anomaly_type"].value_counts().to_dict()
        ),
        "tracks": _stringify_group_keys(raw["track"].value_counts().to_dict()),
        "severities": _stringify_group_keys(
            raw["severity"].value_counts().to_dict()
        ),
        "risk_levels": _stringify_group_keys(
            raw["risk_level"].value_counts().to_dict()
        ),
        "anomaly_type_x_track": _stringify_group_keys(
            raw.groupby(["anomaly_type", "track"]).size().to_dict()
        ),
        "risk_x_action": _stringify_group_keys(
            raw.groupby(["risk_level", "action"]).size().to_dict()
        ),
        "aggregate_summary_json": agg,
        "freeze_manifest_frozen_at": man.get("frozen_at_utc"),
        "freeze_manifest_status": man.get("status"),
    }
    (OUT / "inventory.json").write_text(
        json.dumps(inv, indent=2, default=str), encoding="utf-8"
    )

    # ---------------- DESCRIPTIVE (interventions only) ----------------
    grouped(interv, ["action"]).to_csv(
        OUT / "descriptive_by_action.csv", index=False
    )
    grouped(interv, ["anomaly_type"]).to_csv(
        OUT / "descriptive_by_anomaly_type.csv", index=False
    )
    grouped(interv, ["track"]).to_csv(
        OUT / "descriptive_by_track.csv", index=False
    )
    grouped(interv, ["severity"]).to_csv(
        OUT / "descriptive_by_severity.csv", index=False
    )
    grouped(interv, ["risk_level"]).to_csv(
        OUT / "descriptive_by_risk_level.csv", index=False
    )
    grouped(interv, ["anomaly_type", "track"]).to_csv(
        OUT / "descriptive_by_type_x_track.csv", index=False
    )
    grouped(interv, ["risk_level", "action"]).to_csv(
        OUT / "descriptive_by_risk_x_action.csv", index=False
    )

    # ---------------- OUTCOME SPLIT ----------------
    split = []
    for a, g in interv.groupby("action"):
        n = len(g)
        n_pos = int(g["positive_reduction"].sum())
        n_neg = int(g["negative_reduction"].sum())
        n_nc = n - n_pos - n_neg
        split.append({
            "action": a,
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_nc": n_nc,
            "n_acc": int(g["accepted"].sum()),
            "acc_among_pos": int(
                (g["accepted"] & g["positive_reduction"]).sum()
            ),
            "acc_among_neg": int(
                (g["accepted"] & g["negative_reduction"]).sum()
            ),
            "acc_among_nc": int(
                (g["accepted"] & ~g["positive_reduction"] & ~g["negative_reduction"]).sum()
            ),
        })
    pd.DataFrame(split).to_csv(
        OUT / "outcome_split_by_action.csv", index=False
    )

    # ---------------- MRQ EVIDENCE ----------------
    def per_action(df: pd.DataFrame) -> dict:
        return {a: summarise(g) for a, g in df.groupby("action")}

    mrq = {
        "MRQ1_score_reduction": {
            "overall_interventions": {
                "n": len(interv),
                "mean_reduction_ratio": safe_mean(interv["reduction_ratio"]),
                "median_reduction_ratio": safe_median(interv["reduction_ratio"]),
                "positive_reduction_rate": float(
                    interv["positive_reduction"].mean()
                ),
                "negative_reduction_rate": float(
                    interv["negative_reduction"].mean()
                ),
                "no_change_rate": float(
                    1
                    - interv["positive_reduction"].mean()
                    - interv["negative_reduction"].mean()
                ),
            },
            "by_action": per_action(interv),
            "by_anomaly_type": {
                k: summarise(g) for k, g in interv.groupby("anomaly_type")
            },
        },
        "MRQ2_reduction_vs_cost": {
            "spearman_reduction_ratio_vs_cost": float(
                interv[["reduction_ratio", "intervention_cost"]]
                .corr(method="spearman")
                .iloc[0, 1]
            ),
            "spearman_mitigation_score_vs_cost": float(
                interv[["mitigation_score", "intervention_cost"]]
                .corr(method="spearman")
                .iloc[0, 1]
            ),
            "by_action_cost_and_reduction": per_action(interv),
        },
        "MRQ3_variation_by_strata": {
            "by_anomaly_type": {
                k: summarise(g) for k, g in interv.groupby("anomaly_type")
            },
            "by_track": {
                k: summarise(g) for k, g in interv.groupby("track")
            },
            "by_severity": {
                k: summarise(g) for k, g in interv.groupby("severity")
            },
            "by_risk_level": {
                k: summarise(g) for k, g in interv.groupby("risk_level")
            },
            "by_type_x_track": {
                f"{k[0]}|{k[1]}": summarise(g)
                for k, g in interv.groupby(["anomaly_type", "track"])
            },
        },
        "MRQ4_acceptance_behavior": {
            "by_action": {
                a: {
                    "n": len(g),
                    "n_accepted": int(g["accepted"].sum()),
                    "acceptance_rate": float(g["accepted"].mean()),
                    "mean_reduction_ratio_accepted": safe_mean(
                        g.loc[g["accepted"], "reduction_ratio"]
                    ),
                    "mean_reduction_ratio_rejected": safe_mean(
                        g.loc[~g["accepted"], "reduction_ratio"]
                    ),
                    "mean_mitigation_score_accepted": safe_mean(
                        g.loc[g["accepted"], "mitigation_score"]
                    ),
                    "mean_mitigation_score_rejected": safe_mean(
                        g.loc[~g["accepted"], "mitigation_score"]
                    ),
                    "mean_cost_accepted": safe_mean(
                        g.loc[g["accepted"], "intervention_cost"]
                    ),
                    "mean_cost_rejected": safe_mean(
                        g.loc[~g["accepted"], "intervention_cost"]
                    ),
                }
                for a, g in interv.groupby("action")
            },
            "overall": {
                "n_pos_and_accepted": int(
                    (interv["accepted"] & interv["positive_reduction"]).sum()
                ),
                "n_pos_and_rejected": int(
                    (~interv["accepted"] & interv["positive_reduction"]).sum()
                ),
                "n_neg_and_rejected": int(
                    (~interv["accepted"] & interv["negative_reduction"]).sum()
                ),
                "n_neg_and_accepted": int(
                    (interv["accepted"] & interv["negative_reduction"]).sum()
                ),
                "n_nc_and_accepted": int(
                    (
                        interv["accepted"]
                        & ~interv["positive_reduction"]
                        & ~interv["negative_reduction"]
                    ).sum()
                ),
            },
        },
    }
    (OUT / "mrq_evidence.json").write_text(
        json.dumps(mrq, indent=2, default=str), encoding="utf-8"
    )

    # ---------------- REPORT ----------------
    lines = []
    lines.append("=" * 90)
    lines.append("PHASE 4 — TIER 3 INVENTORY AND DESCRIPTIVE ANALYSIS")
    lines.append("=" * 90)
    lines.append(f"Frozen directory: {FROZEN}")
    lines.append(f"Manifest status : {man.get('status')}")
    lines.append(f"Frozen at UTC   : {man.get('frozen_at_utc')}")
    lines.append("")
    lines.append(f"Rows total                : {inv['n_rows_total']}")
    lines.append(f"Unique run_ids            : {inv['n_unique_run_ids']}")
    lines.append(f"Actual interventions      : {inv['n_actual_interventions']}")
    lines.append(f"NO_ACTION controls        : {inv['n_no_action_controls']}")
    lines.append(f"Accepted actual interv.   : {inv['n_accepted_interventions']}")
    lines.append(f"Rejected actual interv.   : {inv['n_rejected_interventions']}")
    lines.append("")
    lines.append("Action counts:")
    for k, v in inv["actions"].items():
        lines.append(f"  {k:35s} {v}")
    lines.append("Anomaly type counts:")
    for k, v in inv["anomaly_types"].items():
        lines.append(f"  {k:35s} {v}")
    lines.append("Track counts:")
    for k, v in inv["tracks"].items():
        lines.append(f"  {k:35s} {v}")
    lines.append("Severity counts:")
    for k, v in inv["severities"].items():
        lines.append(f"  {k:35s} {v}")
    lines.append("Risk-level counts:")
    for k, v in inv["risk_levels"].items():
        lines.append(f"  {k:35s} {v}")
    lines.append("")
    lines.append("=" * 90)
    lines.append(
        f"DESCRIPTIVE BY ACTION (interventions only, n = {len(interv)})"
    )
    lines.append("=" * 90)
    for a, g in interv.groupby("action"):
        s = summarise(g)
        lines.append(f"\n[{a}]")
        for k, v in s.items():
            lines.append(f"  {k:34s} {v}")
    lines.append("")
    lines.append("=" * 90)
    lines.append("MRQ1 overall intervention reduction")
    lines.append("=" * 90)
    m1 = mrq["MRQ1_score_reduction"]["overall_interventions"]
    for k, v in m1.items():
        lines.append(f"  {k:34s} {v}")
    lines.append("")
    lines.append("=" * 90)
    lines.append("MRQ2 reduction vs cost")
    lines.append("=" * 90)
    for k, v in mrq["MRQ2_reduction_vs_cost"].items():
        if isinstance(v, (int, float)):
            lines.append(f"  {k:50s} {v}")
    lines.append("")
    lines.append("=" * 90)
    lines.append("MRQ3 strata")
    lines.append("=" * 90)
    for stratum, groups in mrq["MRQ3_variation_by_strata"].items():
        lines.append(f"\n-- {stratum} --")
        for key, s in groups.items():
            lines.append(
                f"  {key:35s} n={s['n']:3d} acc={s['n_accepted']:3d} "
                f"meanRR={s['mean_reduction_ratio']:+.4f} "
                f"meanMS={s['mean_mitigation_score']:+.4f} "
                f"meanCost={s['mean_intervention_cost']:.4f}"
            )
    lines.append("")
    lines.append("=" * 90)
    lines.append("MRQ4 acceptance behavior")
    lines.append("=" * 90)
    for k, v in mrq["MRQ4_acceptance_behavior"]["overall"].items():
        lines.append(f"  {k:34s} {v}")
    lines.append("")
    for a, s in mrq["MRQ4_acceptance_behavior"]["by_action"].items():
        lines.append(f"\n[{a}]")
        for k, v in s.items():
            lines.append(f"  {k:44s} {v}")

    (OUT / "full_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print()
    print("=" * 90)
    print(f"Phase 4 outputs written to: {OUT}")
    print("=" * 90)


if __name__ == "__main__":
    main()