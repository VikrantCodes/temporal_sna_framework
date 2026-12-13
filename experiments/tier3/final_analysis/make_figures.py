#!/usr/bin/env python
"""
Phase 4 — Final Tier 3 figures (F1–F5).

Reads ONLY the frozen corrected raw file.
Writes ONLY into final_analysis/figures/.

F1 reduction vs cost
F2 mitigation score distribution by action
F3 acceptance rate by anomaly type × track
F4 outcome composition by action
F5 mean mitigation score by risk level × action

NO saturation figure (known instrumentation limitation).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


FROZEN = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\results"
    r"\tier3_20260918_203702_bb1dc4\tier3"
)
OUT = Path(
    r"C:\Users\tanay\temporal_sna_framework\experiments\tier3\final_analysis"
)
FIGDIR = OUT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

RAW = FROZEN / "mitigation_results_corrected.csv"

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
ACTION_LABEL = {
    "EDGE_DOWNWEIGHTING": "Edge downweighting",
    "EDGE_PRUNING": "Edge pruning",
    "NODE_ACTIVITY_THROTTLING": "Node activity throttling",
    "SUBGRAPH_ISOLATION_SIMULATION": "Subgraph isolation (simulated)",
}
ACTION_COLOR = {
    "EDGE_DOWNWEIGHTING": "#1f77b4",
    "EDGE_PRUNING": "#ff7f0e",
    "NODE_ACTIVITY_THROTTLING": "#2ca02c",
    "SUBGRAPH_ISOLATION_SIMULATION": "#d62728",
}
ACTION_MARKER = {
    "EDGE_DOWNWEIGHTING": "o",
    "EDGE_PRUNING": "s",
    "NODE_ACTIVITY_THROTTLING": "^",
    "SUBGRAPH_ISOLATION_SIMULATION": "D",
}

TYPE_ORDER = [
    "NODE_ACTIVITY_BURST",
    "EDGE_BURST",
    "COORDINATED_GROUP",
    "COMMUNITY_PERTURBATION",
    "TEMPORAL_DRIFT",
    "NETWORK_STRUCTURAL_CHANGE",
]
TYPE_SHORT = {
    "NODE_ACTIVITY_BURST": "Node\nactivity",
    "EDGE_BURST": "Edge\nburst",
    "COORDINATED_GROUP": "Coord.\ngroup",
    "COMMUNITY_PERTURBATION": "Comm.\nperturb.",
    "TEMPORAL_DRIFT": "Temporal\ndrift",
    "NETWORK_STRUCTURAL_CHANGE": "Network\nstruct.",
}

RISK_ORDER = ["low", "medium", "high", "critical"]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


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


def save(fig, name: str) -> None:
    png = FIGDIR / f"{name}.png"
    pdf = FIGDIR / f"{name}.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")


# ---------------------------------------------------------------------
def fig_f1(interv: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    for a in ACTION_ORDER:
        g = interv[interv["action"] == a]
        ax.scatter(
            g["intervention_cost"], g["reduction_ratio"],
            s=18, alpha=0.55,
            color=ACTION_COLOR[a], marker=ACTION_MARKER[a],
            edgecolors="none",
            label=f"{ACTION_LABEL[a]} (n={len(g)})",
        )
    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.8)
    ax.set_xlabel("Intervention cost  (fraction of edges affected)")
    ax.set_ylabel("Reduction ratio  (baseline − counterfactual) / baseline")
    ax.set_title(
        "F1  Reduction ratio vs intervention cost\n"
        "600 actual interventions (NO_ACTION controls excluded)"
    )
    ax.legend(loc="best", frameon=True)
    ax.text(
        0.99, 0.02,
        "Positive reduction → lower counterfactual anomaly score than baseline",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8, style="italic", color="#444444",
    )
    save(fig, "F1_reduction_vs_cost")


# ---------------------------------------------------------------------
def fig_f2(interv: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    data = [interv.loc[interv["action"] == a, "mitigation_score"].values
            for a in ACTION_ORDER]
    positions = np.arange(len(ACTION_ORDER))
    bp = ax.boxplot(
        data, positions=positions, widths=0.55,
        patch_artist=True, showfliers=True,
        flierprops={"marker": ".", "markersize": 3, "alpha": 0.4},
    )
    for patch, a in zip(bp["boxes"], ACTION_ORDER):
        patch.set_facecolor(ACTION_COLOR[a])
        patch.set_alpha(0.55)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.3)

    ax.axhline(0.05, color="red", linewidth=1.1, linestyle="--",
               label="Frozen acceptance threshold = 0.05")
    ax.axhline(0.0, color="grey", linewidth=0.8, linestyle=":",
               label="Zero reference")
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"{ACTION_LABEL[a]}\n(n={len(interv[interv['action']==a])})"
         for a in ACTION_ORDER],
        rotation=0,
    )
    ax.set_ylabel("Mitigation score  (reduction_ratio − 0.5 · cost)")
    ax.set_title(
        "F2  Distribution of mitigation score by action\n"
        "600 actual interventions (NO_ACTION controls excluded)"
    )
    ax.legend(loc="best", frameon=True)
    save(fig, "F2_mitigation_score_by_action")


# ---------------------------------------------------------------------
def fig_f3(interv: pd.DataFrame) -> None:
    grouped = (
        interv.groupby(["anomaly_type", "track"])
        .agg(n=("accepted", "size"), acc=("accepted", "sum"))
        .reset_index()
    )
    grouped["rate"] = grouped["acc"] / grouped["n"]

    # only groups that exist (Track A only for NODE_ACTIVITY_BURST, TEMPORAL_DRIFT)
    types_with_a = list(TYPE_ORDER)
    tracks = ["A", "B"]

    x = np.arange(len(types_with_a))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    for i, tr in enumerate(tracks):
        rates, ns, pos = [], [], []
        for t in types_with_a:
            row = grouped[(grouped["anomaly_type"] == t) & (grouped["track"] == tr)]
            if len(row) == 0:
                rates.append(np.nan)
                ns.append(0)
                pos.append(x[types_with_a.index(t)] + (i - 0.5) * width)
            else:
                rates.append(row["rate"].iloc[0])
                ns.append(int(row["n"].iloc[0]))
                pos.append(x[types_with_a.index(t)] + (i - 0.5) * width)
        color = "#1f77b4" if tr == "A" else "#ff7f0e"
        bars = ax.bar(pos, rates, width=width, color=color, alpha=0.85,
                      edgecolor="black", linewidth=0.4, label=f"Track {tr}")
        for p, r, n in zip(pos, rates, ns):
            if np.isnan(r):
                continue
            ax.text(p, r + 0.005, f"{r:.3f}\nn={n}",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([TYPE_SHORT[t] for t in types_with_a])
    ax.set_ylabel("Acceptance rate  (accepted / n)  —  actual interventions only")
    ax.set_title(
        "F3  Acceptance rate by anomaly type and track\n"
        "Frozen verification rule: mitigation_score ≥ 0.05 with λ = 0.5"
    )
    ax.legend(loc="best", frameon=True)
    ax.set_ylim(0, max(0.35, np.nanmax(grouped["rate"]) * 1.25))
    save(fig, "F3_acceptance_by_type_track")


# ---------------------------------------------------------------------
def fig_f4(interv: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    x = np.arange(len(ACTION_ORDER))
    width = 0.6

    pos_pct, neg_pct, nc_pct, ns = [], [], [], []
    for a in ACTION_ORDER:
        g = interv[interv["action"] == a]
        n = len(g)
        ns.append(n)
        pos_pct.append(float(g["positive_reduction"].mean()) * 100)
        neg_pct.append(float(g["negative_reduction"].mean()) * 100)
        nc_pct.append(
            float(1 - g["positive_reduction"].mean()
                  - g["negative_reduction"].mean()) * 100
        )

    bars_pos = ax.bar(x, pos_pct, width, label="Positive reduction",
                      color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.4)
    bars_neg = ax.bar(x, neg_pct, width, bottom=pos_pct,
                      label="Negative reduction",
                      color="#d62728", alpha=0.85, edgecolor="black", linewidth=0.4)
    bars_nc = ax.bar(x, nc_pct, width,
                     bottom=[p + n for p, n in zip(pos_pct, neg_pct)],
                     label="No change",
                     color="#7f7f7f", alpha=0.85, edgecolor="black", linewidth=0.4)

    for i, (p, n_, nc, total) in enumerate(zip(pos_pct, neg_pct, nc_pct, ns)):
        ax.text(i, p / 2, f"{p:.1f}%", ha="center", va="center",
                color="white", fontsize=9)
        ax.text(i, p + n_ / 2, f"{n_:.1f}%", ha="center", va="center",
                color="white", fontsize=9)
        if nc > 1:
            ax.text(i, p + n_ + nc / 2, f"{nc:.1f}%", ha="center", va="center",
                    color="white", fontsize=9)
        ax.text(i, 101.5, f"n={total}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([ACTION_LABEL[a] for a in ACTION_ORDER], rotation=0)
    ax.set_ylabel("Share of interventions (%)")
    ax.set_ylim(0, 110)
    ax.set_title(
        "F4  Outcome composition by action\n"
        "600 actual interventions (NO_ACTION controls excluded)"
    )
    ax.legend(loc="lower right", frameon=True)
    save(fig, "F4_outcome_composition_by_action")


# ---------------------------------------------------------------------
def fig_f5(interv: pd.DataFrame) -> None:
    grouped = (
        interv.groupby(["risk_level", "action"])
        .agg(
            n=("accepted", "size"),
            mean_ms=("mitigation_score", "mean"),
        )
        .reset_index()
    )

    x = np.arange(len(RISK_ORDER))
    width = 0.20

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for i, a in enumerate(ACTION_ORDER):
        vals, ns, pos = [], [], []
        for j, r in enumerate(RISK_ORDER):
            row = grouped[(grouped["risk_level"] == r) & (grouped["action"] == a)]
            if len(row) == 0:
                vals.append(0.0)
                ns.append(0)
            else:
                vals.append(float(row["mean_ms"].iloc[0]))
                ns.append(int(row["n"].iloc[0]))
            pos.append(x[j] + (i - 1.5) * width)
        bars = ax.bar(pos, vals, width=width,
                      color=ACTION_COLOR[a], alpha=0.85,
                      edgecolor="black", linewidth=0.4,
                      label=ACTION_LABEL[a])
        for p, v, n in zip(pos, vals, ns):
            if n == 0:
                continue
            ax.text(p, v - 0.01 if v < 0 else v + 0.005,
                    f"{v:+.3f}\nn={n}",
                    ha="center",
                    va="top" if v < 0 else "bottom",
                    fontsize=7)

    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.8)
    ax.axhline(0.05, color="red", linewidth=1.0, linestyle=":",
               label="Frozen acceptance threshold = 0.05")
    ax.set_xticks(x)
    ax.set_xticklabels([r.capitalize() for r in RISK_ORDER])
    ax.set_ylabel("Mean mitigation score  (reduction_ratio − 0.5 · cost)")
    ax.set_xlabel("Risk level")
    ax.set_title(
        "F5  Mean mitigation score by risk level and action (descriptive)\n"
        "600 actual interventions (NO_ACTION controls excluded)"
    )
    ax.legend(loc="best", frameon=True)
    save(fig, "F5_risk_action_mitigation_score")


# ---------------------------------------------------------------------
def main() -> None:
    raw = load_raw()
    interv = raw[raw["action"] != "NO_ACTION"].copy()
    print(f"interventions: {len(interv)}")
    fig_f1(interv)
    fig_f2(interv)
    fig_f3(interv)
    fig_f4(interv)
    fig_f5(interv)
    print(f"\nall figures written to: {FIGDIR}")


if __name__ == "__main__":
    main()