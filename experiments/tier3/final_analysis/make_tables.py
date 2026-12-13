#!/usr/bin/env python
"""
Phase 4 — Final Tier 3 tables (T1–T4). CSV + LaTeX.

Reads ONLY frozen files.
Writes ONLY into final_analysis/tables/.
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
TABDIR = OUT / "tables"
TABDIR.mkdir(parents=True, exist_ok=True)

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

ACTION_ORDER = [
    "EDGE_DOWNWEIGHTING",
    "EDGE_PRUNING",
    "NODE_ACTIVITY_THROTTLING",
    "SUBGRAPH_ISOLATION_SIMULATION",
]
TYPE_ORDER = [
    "NODE_ACTIVITY_BURST",
    "EDGE_BURST",
    "COORDINATED_GROUP",
    "COMMUNITY_PERTURBATION",
    "TEMPORAL_DRIFT",
    "NETWORK_STRUCTURAL_CHANGE",
]
TRACK_ORDER = ["A", "B"]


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


def _esc(s: str) -> str:
    return s.replace("_", r"\_")


def write_latex(path: Path, caption: str, label: str,
                col_headers: list[str], rows: list[list[str]]) -> None:
    n_cols = len(col_headers)
    col_fmt = "l" + "r" * (n_cols - 1)
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(rf"\begin{{tabular}}{{{col_fmt}}}")
    lines.append(r"\toprule")
    lines.append(" & ".join(_esc(h) for h in col_headers) + r" \\")
    lines.append(r"\midrule")
    for row in rows:
        lines.append(" & ".join(str(x) for x in row) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------
def table_t1(raw: pd.DataFrame) -> None:
    man = json.loads(MAN.read_text(encoding="utf-8"))
    rows = [
        ["Experiment ID", man["experiment_id"]],
        ["Freeze status", man["status"]],
        ["Frozen at (UTC)", man["frozen_at_utc"]],
        ["Dataset", "SNAP Higgs Twitter Temporal Network"],
        ["Replay mode", "Historical chronological replay (simulated real-time)"],
        ["Number of configurations", "150"],
        ["Total evaluations", "750"],
        ["Actual intervention evaluations", "600"],
        ["NO_ACTION controls", "150"],
        ["Anomaly types", "NODE_ACTIVITY_BURST, EDGE_BURST, COORDINATED_GROUP, "
                          "COMMUNITY_PERTURBATION, TEMPORAL_DRIFT, "
                          "NETWORK_STRUCTURAL_CHANGE"],
        ["Severity levels", "low, medium, high"],
        ["Seeds", "42, 100, 200, 300, 400"],
        ["Tracks", "A (5000-event sample), B (50000-event sample, "
                    "volume-preserving)"],
        ["Window size", "15 minutes"],
        ["Warm-up", "22 windows"],
        ["λ (cost penalty)", "0.5"],
        ["Acceptance threshold", "0.05"],
        ["Mitigation score", "reduction_ratio − 0.5 · intervention_cost"],
        ["Intervention cost", "edges_affected / total_edges"],
    ]
    df = pd.DataFrame(rows, columns=["Field", "Value"])
    df.to_csv(TABDIR / "T1_configuration.csv", index=False)
    write_latex(
        TABDIR / "T1_configuration.tex",
        "Tier 3 experimental configuration (frozen).",
        "tab:tier3_config",
        ["Field", "Value"],
        rows,
    )


# ---------------------------------------------------------------------
def _row_for_action(g: pd.DataFrame) -> dict:
    n = len(g)
    n_acc = int(g["accepted"].sum())
    pos = int(g["positive_reduction"].sum())
    neg = int(g["negative_reduction"].sum())
    nc = n - pos - neg
    return {
        "n": n,
        "acc": n_acc,
        "acc_rate": n_acc / n if n else 0.0,
        "mean_rr": float(np.nanmean(g["reduction_ratio"])),
        "median_rr": float(np.nanmedian(g["reduction_ratio"])),
        "mean_cost": float(np.nanmean(g["intervention_cost"])),
        "mean_ms": float(np.nanmean(g["mitigation_score"])),
        "pos_rate": pos / n if n else 0.0,
        "neg_rate": neg / n if n else 0.0,
        "nc_rate": nc / n if n else 0.0,
    }


def table_t2(interv: pd.DataFrame) -> None:
    rows = []
    for a in ACTION_ORDER:
        g = interv[interv["action"] == a]
        s = _row_for_action(g)
        rows.append([
            a, s["n"], s["acc"],
            f"{s['acc_rate']:.4f}",
            f"{s['mean_rr']:+.4f}",
            f"{s['median_rr']:+.4f}",
            f"{s['mean_cost']:.4f}",
            f"{s['mean_ms']:+.4f}",
            f"{s['pos_rate']:.4f}",
            f"{s['neg_rate']:.4f}",
            f"{s['nc_rate']:.4f}",
        ])
    headers = ["Action", "n", "accepted", "acc_rate",
               "mean_RR", "median_RR", "mean_cost", "mean_MS",
               "pos_rate", "neg_rate", "nc_rate"]
    pd.DataFrame(rows, columns=headers).to_csv(
        TABDIR / "T2_by_action.csv", index=False
    )
    write_latex(
        TABDIR / "T2_by_action.tex",
        "Per-action intervention summary (600 actual interventions; "
        "NO_ACTION controls excluded). Percentages use each action's n as "
        "the denominator. RR = reduction ratio; MS = mitigation score.",
        "tab:tier3_by_action",
        headers, rows,
    )


# ---------------------------------------------------------------------
def table_t3(interv: pd.DataFrame) -> None:
    rows = []
    for t in TYPE_ORDER:
        for tr in TRACK_ORDER:
            g = interv[(interv["anomaly_type"] == t) & (interv["track"] == tr)]
            if len(g) == 0:
                rows.append([t, tr, 0, 0, "—", "—", "—", "—"])
                continue
            n = len(g)
            n_acc = int(g["accepted"].sum())
            rows.append([
                t, tr, n, n_acc,
                f"{n_acc / n:.4f}",
                f"{float(np.nanmean(g['reduction_ratio'])):+.4f}",
                f"{float(np.nanmean(g['mitigation_score'])):+.4f}",
                f"{float(np.nanmean(g['intervention_cost'])):.4f}",
            ])
    headers = ["Anomaly type", "Track", "n", "accepted",
               "acc_rate", "mean_RR", "mean_MS", "mean_cost"]
    pd.DataFrame(rows, columns=headers).to_csv(
        TABDIR / "T3_type_track.csv", index=False
    )
    write_latex(
        TABDIR / "T3_type_track.tex",
        "Anomaly type × track intervention summary (600 actual "
        "interventions). Empty Track B rows are shown as '—' and were not "
        "part of the experiment.",
        "tab:tier3_type_track",
        headers, rows,
    )


# ---------------------------------------------------------------------
def table_t4(interv: pd.DataFrame) -> None:
    n = len(interv)
    pos = interv["positive_reduction"]
    neg = interv["negative_reduction"]
    nc = ~pos & ~neg
    acc = interv["accepted"]

    combos = [
        ("Positive & accepted", int((pos & acc).sum())),
        ("Positive & rejected", int((pos & ~acc).sum())),
        ("Negative & accepted", int((neg & acc).sum())),
        ("Negative & rejected", int((neg & ~acc).sum())),
        ("No-change & accepted", int((nc & acc).sum())),
        ("No-change & rejected", int((nc & ~acc).sum())),
    ]
    rows = [[name, k, f"{k / n:.4f}", f"{100 * k / n:.2f}"]
            for name, k in combos]
    rows.append(["Total", n, "1.0000", "100.00"])
    headers = ["Outcome × acceptance", "count", "share", "share (%)"]
    pd.DataFrame(rows, columns=headers).to_csv(
        TABDIR / "T4_verification_contingency.csv", index=False
    )
    write_latex(
        TABDIR / "T4_verification_contingency.tex",
        "Verification contingency across the 600 actual interventions. "
        "Denominator for every share is 600.",
        "tab:tier3_verification",
        headers, rows,
    )


# ---------------------------------------------------------------------
def main() -> None:
    raw = load_raw()
    interv = raw[raw["action"] != "NO_ACTION"].copy()
    print(f"interventions: {len(interv)}")
    table_t1(raw)
    print(f"wrote {TABDIR/'T1_configuration.csv'} (+ .tex)")
    table_t2(interv)
    print(f"wrote {TABDIR/'T2_by_action.csv'} (+ .tex)")
    table_t3(interv)
    print(f"wrote {TABDIR/'T3_type_track.csv'} (+ .tex)")
    table_t4(interv)
    print(f"wrote {TABDIR/'T4_verification_contingency.csv'} (+ .tex)")
    print(f"\nall tables written to: {TABDIR}")


if __name__ == "__main__":
    main()