#!/usr/bin/env python
"""
Phase 4 — Final Tier 3 findings report.

Reads ONLY frozen files.
Writes reports/findings.md.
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
REPDIR = OUT / "reports"
REPDIR.mkdir(parents=True, exist_ok=True)

RAW = FROZEN / "mitigation_results_corrected.csv"
MAN = FROZEN / "TIER3_FREEZE_MANIFEST.json"

BOOL_COLS = [
    "accepted", "cf_evaluated", "positive_reduction", "negative_reduction",
    "baseline_saturated", "counterfactual_saturated",
]
NUM_COLS = [
    "baseline_score", "counterfactual_score", "reduction", "reduction_ratio",
    "intervention_cost", "mitigation_score",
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


def stat(g: pd.DataFrame) -> dict:
    n = len(g)
    pos = int(g["positive_reduction"].sum())
    neg = int(g["negative_reduction"].sum())
    nc = n - pos - neg
    return {
        "n": n,
        "acc": int(g["accepted"].sum()),
        "acc_rate": int(g["accepted"].sum()) / n if n else 0.0,
        "mean_rr": float(np.nanmean(g["reduction_ratio"])),
        "median_rr": float(np.nanmedian(g["reduction_ratio"])),
        "mean_cost": float(np.nanmean(g["intervention_cost"])),
        "mean_ms": float(np.nanmean(g["mitigation_score"])),
        "pos_rate": pos / n if n else 0.0,
        "neg_rate": neg / n if n else 0.0,
        "nc_rate": nc / n if n else 0.0,
    }


def main() -> None:
    raw = load_raw()
    interv = raw[raw["action"] != "NO_ACTION"].copy()
    man = json.loads(MAN.read_text(encoding="utf-8"))

    # overall
    overall = stat(interv)

    # per action
    per_action = {a: stat(g) for a, g in interv.groupby("action")}

    # per type
    per_type = {t: stat(g) for t, g in interv.groupby("anomaly_type")}

    # per track
    per_track = {t: stat(g) for t, g in interv.groupby("track")}

    # per severity
    per_sev = {s: stat(g) for s, g in interv.groupby("severity")}

    # per risk
    per_risk = {r: stat(g) for r, g in interv.groupby("risk_level")}

    # type × track
    per_tt = {
        f"{t}|{tr}": stat(g)
        for (t, tr), g in interv.groupby(["anomaly_type", "track"])
    }

    # verification contingency
    pos = interv["positive_reduction"]
    neg = interv["negative_reduction"]
    nc = ~pos & ~neg
    acc = interv["accepted"]
    cont = {
        "pos_acc": int((pos & acc).sum()),
        "pos_rej": int((pos & ~acc).sum()),
        "neg_acc": int((neg & acc).sum()),
        "neg_rej": int((neg & ~acc).sum()),
        "nc_acc": int((nc & acc).sum()),
        "nc_rej": int((nc & ~acc).sum()),
    }

    # Spearman
    rho_rr_cost = float(
        interv[["reduction_ratio", "intervention_cost"]]
        .corr(method="spearman").iloc[0, 1]
    )
    rho_ms_cost = float(
        interv[["mitigation_score", "intervention_cost"]]
        .corr(method="spearman").iloc[0, 1]
    )

    L: list[str] = []
    L.append("# Tier 3 — Final Findings (Frozen)")
    L.append("")
    L.append(f"Experiment ID: `{man['experiment_id']}`  ")
    L.append(f"Status: `{man['status']}`  ")
    L.append(f"Frozen at: `{man['frozen_at_utc']}`")
    L.append("")

    # ---- 1. Setup ----
    L.append("## 1. Experimental setup")
    L.append("")
    L.append("- Dataset: SNAP Higgs Twitter Temporal Network.")
    L.append("- Evaluation mode: historical chronological replay "
             "(simulated real-time).")
    L.append("- 150 configurations × 5 actions = 750 evaluations.")
    L.append("- 600 actual interventions (4 mitigation actions × 150 cases).")
    L.append("- 150 NO_ACTION controls (not used for intervention-effect "
             "claims in this report).")
    L.append("- Actions: EDGE_DOWNWEIGHTING, EDGE_PRUNING, "
             "NODE_ACTIVITY_THROTTLING, SUBGRAPH_ISOLATION_SIMULATION.")
    L.append("- Anomaly types: NODE_ACTIVITY_BURST, EDGE_BURST, "
             "COORDINATED_GROUP, COMMUNITY_PERTURBATION, TEMPORAL_DRIFT, "
             "NETWORK_STRUCTURAL_CHANGE.")
    L.append("- Tracks: A (5000-event sample), B (50000-event sample, "
             "volume-preserving).")
    L.append("- Severities: low, medium, high.")
    L.append("- Seeds: 42, 100, 200, 300, 400.")
    L.append("- 15-minute windows; 22-window warm-up.")
    L.append("- λ = 0.5, acceptance threshold = 0.05.")
    L.append("")

    # ---- 2. Overall ----
    L.append("## 2. Overall intervention behaviour (600 actual interventions)")
    L.append("")
    L.append(f"- mean reduction ratio: {overall['mean_rr']:+.4f}")
    L.append(f"- median reduction ratio: {overall['median_rr']:+.4f}")
    L.append(f"- positive reduction: {overall['pos_rate']*100:.2f}% "
             f"({int(overall['pos_rate']*overall['n'])}/{overall['n']})")
    L.append(f"- negative reduction: {overall['neg_rate']*100:.2f}% "
             f"({int(round(overall['neg_rate']*overall['n']))}/{overall['n']})")
    L.append(f"- no change: {overall['nc_rate']*100:.2f}% "
             f"({int(round(overall['nc_rate']*overall['n']))}/{overall['n']})")
    L.append(f"- accepted actual interventions: {overall['acc']}/{overall['n']} "
             f"({overall['acc_rate']*100:.2f}%)")
    L.append("")

    # ---- 3. MRQ1 ----
    L.append("## 3. MRQ1 — Does counterfactual mitigation reduce anomaly score?")
    L.append("")
    L.append(
        "Across the 600 simulated intervention evaluations, counterfactual "
        f"effects were mixed: {overall['pos_rate']*100:.2f}% produced positive "
        f"reduction, {overall['neg_rate']*100:.2f}% produced negative "
        f"reduction, and {overall['nc_rate']*100:.2f}% produced no change. "
        f"The overall mean reduction ratio was {overall['mean_rr']:+.4f} and "
        f"the median was {overall['median_rr']:+.4f}."
    )
    L.append("")
    L.append("Per action:")
    L.append("")
    L.append("| Action | n | accepted | mean RR | median RR | "
             "positive | negative | no-change |")
    L.append("|---|---|---|---|---|---|---|---|")
    for a in ["EDGE_DOWNWEIGHTING", "EDGE_PRUNING",
              "NODE_ACTIVITY_THROTTLING", "SUBGRAPH_ISOLATION_SIMULATION"]:
        s = per_action[a]
        L.append(
            f"| {a} | {s['n']} | {s['acc']} | {s['mean_rr']:+.4f} | "
            f"{s['median_rr']:+.4f} | {s['pos_rate']*100:.1f}% | "
            f"{s['neg_rate']*100:.1f}% | {s['nc_rate']*100:.1f}% |"
        )
    L.append("")
    L.append(
        "The mean reduction ratio is negative for all four actions; "
        "the median is at or near zero for three of the four. "
        "This does not support a claim that counterfactual mitigation "
        "universally reduces anomaly score under the tested configurations."
    )
    L.append("")

    # ---- 4. MRQ2 ----
    L.append("## 4. MRQ2 — Reduction vs intervention cost")
    L.append("")
    L.append(f"- Spearman ρ (reduction_ratio vs intervention_cost) "
             f"= {rho_rr_cost:+.4f}")
    L.append(f"- Spearman ρ (mitigation_score vs intervention_cost) "
             f"= {rho_ms_cost:+.4f}")
    L.append("")
    L.append(
        "The weak positive rank correlation between reduction and cost "
        "suggests a modest tendency for higher-cost interventions to produce "
        "larger reductions, but the effect is small. The stronger negative "
        "rank correlation between mitigation score and cost is partly "
        "induced by the frozen scoring formula, which explicitly penalises "
        "cost via `mitigation_score = reduction_ratio − 0.5 · cost`."
    )
    L.append("")
    L.append("Mean cost and reduction per action (600 actual interventions):")
    L.append("")
    L.append("| Action | mean cost | mean RR | median RR | mean MS |")
    L.append("|---|---|---|---|---|")
    for a in ["EDGE_DOWNWEIGHTING", "EDGE_PRUNING",
              "NODE_ACTIVITY_THROTTLING", "SUBGRAPH_ISOLATION_SIMULATION"]:
        s = per_action[a]
        L.append(f"| {a} | {s['mean_cost']:.4f} | {s['mean_rr']:+.4f} | "
                 f"{s['median_rr']:+.4f} | {s['mean_ms']:+.4f} |")
    L.append("")

    # ---- 5. MRQ3 ----
    L.append("## 5. MRQ3 — Variation across strata")
    L.append("")
    L.append("### By anomaly type")
    L.append("")
    L.append("| Anomaly type | n | accepted | mean RR | mean MS | mean cost |")
    L.append("|---|---|---|---|---|---|")
    for t in ["NODE_ACTIVITY_BURST", "EDGE_BURST", "COORDINATED_GROUP",
              "COMMUNITY_PERTURBATION", "TEMPORAL_DRIFT",
              "NETWORK_STRUCTURAL_CHANGE"]:
        if t not in per_type:
            continue
        s = per_type[t]
        L.append(f"| {t} | {s['n']} | {s['acc']} | {s['mean_rr']:+.4f} | "
                 f"{s['mean_ms']:+.4f} | {s['mean_cost']:.4f} |")
    L.append("")
    L.append("### By track")
    L.append("")
    L.append("| Track | n | accepted | mean RR | mean MS | mean cost |")
    L.append("|---|---|---|---|---|---|")
    for tr in ["A", "B"]:
        s = per_track[tr]
        L.append(f"| {tr} | {s['n']} | {s['acc']} | {s['mean_rr']:+.4f} | "
                 f"{s['mean_ms']:+.4f} | {s['mean_cost']:.4f} |")
    L.append("")
    L.append("### By severity")
    L.append("")
    L.append("| Severity | n | accepted | mean RR | mean MS |")
    L.append("|---|---|---|---|---|")
    for sev in ["low", "medium", "high"]:
        s = per_sev[sev]
        L.append(f"| {sev} | {s['n']} | {s['acc']} | {s['mean_rr']:+.4f} | "
                 f"{s['mean_ms']:+.4f} |")
    L.append("")
    L.append("### By risk level")
    L.append("")
    L.append("| Risk | n | accepted | mean RR | mean MS | mean cost |")
    L.append("|---|---|---|---|---|---|")
    for r in ["low", "medium", "high", "critical"]:
        s = per_risk[r]
        L.append(f"| {r} | {s['n']} | {s['acc']} | {s['mean_rr']:+.4f} | "
                 f"{s['mean_ms']:+.4f} | {s['mean_cost']:.4f} |")
    L.append("")

    # ---- 6. MRQ4 ----
    L.append("## 6. MRQ4 — Verification rule behaviour")
    L.append("")
    L.append("Across the 600 actual interventions:")
    L.append("")
    L.append("| Outcome × acceptance | count | share |")
    L.append("|---|---|---|")
    for k, lbl in [
        ("pos_acc", "positive & accepted"),
        ("pos_rej", "positive & rejected"),
        ("neg_acc", "negative & accepted"),
        ("neg_rej", "negative & rejected"),
        ("nc_acc", "no-change & accepted"),
        ("nc_rej", "no-change & rejected"),
    ]:
        v = cont[k]
        L.append(f"| {lbl} | {v} | {v/overall['n']*100:.2f}% |")
    L.append("")
    L.append(
        "All 42 accepted interventions had positive reduction; 180 "
        "positive-reduction cases were rejected under the frozen cost-aware "
        "acceptance rule. No negative-reduction or no-change intervention "
        "was accepted. This indicates that acceptance depends on both "
        "reduction and intervention cost: a positive reduction is necessary "
        "but not sufficient — the score must exceed 0.05 after the cost "
        "penalty."
    )
    L.append("")

    # ---- 7. Limitations ----
    L.append("## 7. Important limitations")
    L.append("")
    L.append(
        "1. **Counterfactual saturation instrumentation.** The runner does "
        "not propagate the counterfactual per-detector z-score through "
        "`MitigationResult`. Therefore `counterfactual_saturated = False` "
        "for all 600 actual intervention rows is an artifact of the current "
        "instrumentation, not evidence about actual counterfactual z-score "
        "saturation. No scientific claim should be made about "
        "counterfactual saturation from Tier 3."
    )
    L.append(
        "2. **Simulated mitigation.** Mitigation was applied on a graph copy "
        "and the counterfactual score was computed by the same detector "
        "pipeline. Effectiveness claims are about counterfactual score "
        "reduction under this simulation, not about real-world "
        "intervention outcomes."
    )
    L.append(
        "3. **Frozen verification rule.** Acceptance is defined by "
        "`mitigation_score ≥ 0.05` with `λ = 0.5`. Acceptance rates are a "
        "property of this rule, not a universal measure of action quality."
    )
    L.append(
        "4. **Descriptive only.** No statistical significance tests were "
        "performed. No p-values are reported. Correlations are Spearman "
        "rank correlations on the frozen sample, not population estimates."
    )
    L.append(
        "5. **Acceptance is not effectiveness.** An action with a high "
        "acceptance count may still have a negative mean reduction ratio "
        "and substantial no-change behaviour. Per-action interpretation "
        "in this report always considers reduction, cost, mitigation "
        "score, and no-change rate together."
    )
    L.append("")

    # ---- 8. Figure/table map ----
    L.append("## 8. Figure and table map")
    L.append("")
    L.append("- F1 — Reduction ratio vs intervention cost (MRQ2).")
    L.append("- F2 — Mitigation score distribution by action (MRQ1, MRQ4).")
    L.append("- F3 — Acceptance rate by anomaly type and track (MRQ3).")
    L.append("- F4 — Outcome composition by action (MRQ1).")
    L.append("- F5 — Mean mitigation score by risk level and action (MRQ3).")
    L.append("- T1 — Tier 3 experimental configuration.")
    L.append("- T2 — Overall intervention summary by action.")
    L.append("- T3 — Anomaly type × track intervention summary.")
    L.append("- T4 — Verification contingency.")
    L.append("")
    L.append(
        "No saturation figure is included. The counterfactual saturation "
        "field for genuine intervention rows is not scientifically "
        "interpretable under the current runner."
    )
    L.append("")

    (REPDIR / "findings.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {REPDIR/'findings.md'}")


if __name__ == "__main__":
    main()