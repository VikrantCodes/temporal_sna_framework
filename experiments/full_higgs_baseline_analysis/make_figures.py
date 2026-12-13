#!/usr/bin/env python
"""
Full Higgs Baseline — Figures
=============================
Reads the flat per-window table produced by analyze_baseline.py, and the
runtime log for the scalability figure.

For F_BASE_7 (baseline vs counterfactual), reads baseline_score and
counterfactual_score from SQLite mitigation_results, since those columns
are not part of the pipeline's windows.jsonl export.

Writes to experiments/full_higgs_baseline_analysis/figures/.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ANALYSIS_DIR = Path("experiments/full_higgs_baseline_analysis")
SOURCE_DIR = Path("experiments/full_higgs_baseline/20261001_075733")
FIG_DIR = ANALYSIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path("data/db/sna_framework.db")
RUN_ID = "4da9cd5a52b4"

WARMUP = 22
FUSION_THRESHOLD = 0.5
RISK_THRESHOLDS = {"medium": 0.35, "high": 0.60, "critical": 0.80}

RISK_COLOR = {
    "low": "#059669",
    "medium": "#d97706",
    "high": "#ea580c",
    "critical": "#dc2626",
}

ACTION_COLOR = {
    "EDGE_PRUNING": "#2563eb",
    "EDGE_DOWNWEIGHTING": "#0d9488",
    "NODE_ACTIVITY_THROTTLING": "#7c3aed",
    "SUBGRAPH_ISOLATION_SIMULATION": "#dc2626",
}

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


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png")
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote {FIG_DIR / (name + '.png')}")


def load() -> pd.DataFrame:
    return pd.read_csv(ANALYSIS_DIR / "per_window_flat.csv")


def load_mitigation_scores() -> pd.DataFrame:
    """Read baseline_score, counterfactual_score, action from SQLite for
    this run's CF-evaluated interventions.

    The mitigation_results table does not carry a cf_evaluated column.
    Rows where counterfactual_score is non-NULL correspond exactly to
    CF-evaluated interventions; NO_ACTION / warm-up / risk-gated skips
    store NULL there.
    """
    con = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(
            "SELECT window_id, action, accepted, "
            "       baseline_score, counterfactual_score, "
            "       reduction, reduction_ratio, intervention_cost, "
            "       mitigation_score "
            "FROM mitigation_results "
            "WHERE run_id = ? AND counterfactual_score IS NOT NULL "
            "ORDER BY window_id",
            con, params=(RUN_ID,),
        )
    finally:
        con.close()
    return df

def parse_runtime_log() -> pd.DataFrame:
    p = SOURCE_DIR / "run.log"
    if not p.exists():
        return pd.DataFrame(columns=["window_id", "elapsed_s", "nodes", "edges"])
    pat = re.compile(
        r"\[\s*([\d.]+)s\]\s+W=\s*(\d+)\s+events=\s*(\d+)\s+"
        r"n=\s*(\d+)\s+e=\s*(\d+)"
    )
    rows = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(line)
        if not m:
            continue
        rows.append({
            "elapsed_s": float(m.group(1)),
            "window_id": int(m.group(2)),
            "events": int(m.group(3)),
            "nodes": int(m.group(4)),
            "edges": int(m.group(5)),
        })
    return pd.DataFrame(rows).sort_values("window_id").reset_index(drop=True)


# ---------------------------------------------------------------------
# F_BASE_1 — Anomaly score over time
# ---------------------------------------------------------------------
def fig1(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    online = df[df["window_id"] >= WARMUP]
    warmup = df[df["window_id"] < WARMUP]

    ax.plot(warmup["window_id"], warmup["anomaly_score"],
            color="#cbd5e1", linewidth=1.2, label="warm-up windows")
    ax.plot(online["window_id"], online["anomaly_score"],
            color="#2563eb", linewidth=1.2, label="online windows")

    hi = online[online["risk_level"] == "high"]
    cr = online[online["risk_level"] == "critical"]
    ax.scatter(hi["window_id"], hi["anomaly_score"],
               color=RISK_COLOR["high"], s=14, zorder=3, label="HIGH")
    ax.scatter(cr["window_id"], cr["anomaly_score"],
               color=RISK_COLOR["critical"], s=18, zorder=3, label="CRITICAL")

    ax.axhline(FUSION_THRESHOLD, color="#f0b429", linestyle="--",
               linewidth=1, label=f"Fusion threshold = {FUSION_THRESHOLD}")
    ax.set_xlabel("Window ID")
    ax.set_ylabel("Anomaly score (fusion)")
    ax.set_title("Anomaly score over time — full Higgs baseline "
                 f"({len(df)} windows)")
    ax.legend(loc="upper left", framealpha=0.9)
    save(fig, "F_BASE_1_anomaly_over_time")


# ---------------------------------------------------------------------
# F_BASE_2 — Risk score over time
# ---------------------------------------------------------------------
def fig2(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(df["window_id"], df["risk_score"],
            color="#dc2626", linewidth=1.2, label="Risk score")

    for name, thr in RISK_THRESHOLDS.items():
        ax.axhline(thr, color=RISK_COLOR[name], linestyle="--",
                   linewidth=1, label=f"{name} threshold = {thr}")

    ax.axvspan(0, WARMUP, color="#cbd5e1", alpha=0.35, zorder=0,
               label="Warm-up")

    ax.set_xlabel("Window ID")
    ax.set_ylabel("Risk score")
    ax.set_title(f"Risk score over time — full Higgs baseline "
                 f"({len(df)} windows)")
    ax.legend(loc="upper left", framealpha=0.9, ncol=2)
    save(fig, "F_BASE_2_risk_score_over_time")


# ---------------------------------------------------------------------
# F_BASE_3 — Nodes and edges over time
# ---------------------------------------------------------------------
def fig3(df: pd.DataFrame) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 4.2))
    ax1.plot(df["window_id"], df["nodes"], color="#2563eb", linewidth=1.2,
             label="Nodes")
    ax1.set_xlabel("Window ID")
    ax1.set_ylabel("Nodes", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.axvspan(0, WARMUP, color="#cbd5e1", alpha=0.35, zorder=0)

    ax2 = ax1.twinx()
    ax2.plot(df["window_id"], df["edges"], color="#dc2626", linewidth=1.2,
             label="Edges", alpha=0.8)
    ax2.set_ylabel("Edges", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.grid(False)

    ax1.set_title(f"Graph size over time — nodes and edges "
                  f"({len(df)} windows)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left",
               framealpha=0.9)
    save(fig, "F_BASE_3_nodes_edges_over_time")


# ---------------------------------------------------------------------
# F_BASE_4 — Modularity and clustering over time
# ---------------------------------------------------------------------
def fig4(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(df["window_id"], df["modularity"], color="#0d9488",
            linewidth=1.2, label="Modularity")
    ax.plot(df["window_id"], df["clustering"], color="#7c3aed",
            linewidth=1.2, alpha=0.85, label="Clustering")
    ax.axvspan(0, WARMUP, color="#cbd5e1", alpha=0.35, zorder=0,
               label="Warm-up")
    ax.set_xlabel("Window ID")
    ax.set_ylabel("Value")
    ax.set_title(f"Modularity and clustering over time "
                 f"({len(df)} windows)")
    ax.legend(loc="upper left", framealpha=0.9, ncol=2)
    save(fig, "F_BASE_4_modularity_clustering_over_time")


# ---------------------------------------------------------------------
# F_BASE_5 — Risk-level distribution
# ---------------------------------------------------------------------
def fig5(df: pd.DataFrame) -> None:
    online = df[df["window_id"] >= WARMUP]
    counts = online["risk_level"].value_counts().reindex(
        ["low", "medium", "high", "critical"], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index, counts.values,
                  color=[RISK_COLOR[k] for k in counts.index],
                  edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v,
                f"{int(v)}\n({100*v/len(online):.1f}%)",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Number of windows")
    ax.set_xlabel("Risk level")
    ax.set_title(f"Risk-level distribution (online windows, n = {len(online)})")
    ax.set_ylim(0, counts.max() * 1.25)
    save(fig, "F_BASE_5_risk_level_distribution")


# ---------------------------------------------------------------------
# F_BASE_6 — Mitigation outcome distribution
# ---------------------------------------------------------------------
def fig6(df: pd.DataFrame) -> None:
    action_counts = df["action"].value_counts()

    cf = df[(df["cf_evaluated"] == True) & (df["action"] != "NO_ACTION")]  # noqa: E712
    pos = int((cf["reduction"] > 0).sum())
    neg = int((cf["reduction"] < 0).sum())
    nc = int((cf["reduction"] == 0).sum())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    ax = axes[0]
    bars = ax.barh(action_counts.index, action_counts.values,
                   color="#2563eb", alpha=0.85,
                   edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, action_counts.values):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v}",
                va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of windows")
    ax.set_title("Action distribution (all 672 windows)")

    ax = axes[1]
    labels = ["Positive reduction", "Negative reduction", "No change"]
    values = [pos, neg, nc]
    colors = ["#059669", "#dc2626", "#94a3b8"]
    bars = ax.bar(labels, values, color=colors, edgecolor="black",
                  linewidth=0.4)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{int(v)}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Number of interventions")
    ax.set_title(f"Outcome split among CF-evaluated interventions (n = {len(cf)})")
    ax.set_ylim(0, max(values) * 1.2 if max(values) else 1)

    plt.tight_layout()
    save(fig, "F_BASE_6_mitigation_outcome_distribution")


# ---------------------------------------------------------------------
# F_BASE_7 — Baseline vs counterfactual anomaly (scatter)
# ---------------------------------------------------------------------
def fig7(df: pd.DataFrame) -> None:
    """Baseline vs counterfactual anomaly.

    The pipeline's windows.jsonl does not include baseline_score or
    counterfactual_score — those are only in the SQLite mitigation_results
    table. Read directly from SQLite for the CF-evaluated interventions
    of this run.
    """
    mr = load_mitigation_scores()
    if len(mr) == 0:
        print("fig7: no CF-evaluated interventions found — skipping")
        return

    mr = mr.dropna(subset=["baseline_score", "counterfactual_score"])
    if len(mr) == 0:
        print("fig7: no rows with both scores — skipping")
        return

    fig, ax = plt.subplots(figsize=(6.8, 6.2))

    colors = mr["action"].map(ACTION_COLOR).fillna("#94a3b8")
    ax.scatter(mr["baseline_score"], mr["counterfactual_score"],
               c=colors, s=18, alpha=0.7, edgecolors="none")

    lo = float(min(mr["baseline_score"].min(),
                   mr["counterfactual_score"].min()))
    hi = float(max(mr["baseline_score"].max(),
                   mr["counterfactual_score"].max()))
    pad = 0.02 * (hi - lo) if hi > lo else 0.05
    lims = (lo - pad, hi + pad)
    ax.plot(lims, lims, color="black", linewidth=0.8, linestyle="--",
            zorder=1)

    # ---- legend: one entry per action actually present + the y=x line ----
    handles = []
    labels = []
    for action, col in ACTION_COLOR.items():
        if (mr["action"] == action).any():
            handles.append(Line2D([0], [0], marker="o", linestyle="None",
                                  markerfacecolor=col, markeredgecolor="none",
                                  markersize=8, label=action))
            labels.append(action)
    handles.append(Line2D([0], [0], color="black", linestyle="--",
                          linewidth=1, label="y = x (no change)"))
    labels.append("y = x (no change)")
    ax.legend(handles=handles, loc="upper left", framealpha=0.9, fontsize=8)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Baseline anomaly score")
    ax.set_ylabel("Counterfactual anomaly score")
    ax.set_title(f"Baseline vs counterfactual anomaly "
                 f"(n = {len(mr)} CF-evaluated interventions)")
    save(fig, "F_BASE_7_baseline_vs_cf_anomaly")


# ---------------------------------------------------------------------
# F_BASE_8 — Runtime vs graph size
# ---------------------------------------------------------------------
def fig8(rt: pd.DataFrame) -> None:
    if len(rt) == 0:
        print("no runtime data — skipping F_BASE_8")
        return
    rt = rt.sort_values("window_id").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    ax = axes[0]
    ax.plot(rt["window_id"], rt["elapsed_s"],
            color="#dc2626", linewidth=1.3, marker=".", markersize=3)
    ax.set_xlabel("Window ID")
    ax.set_ylabel("Cumulative elapsed (s)")
    ax.set_title("Cumulative runtime (sampled from run.log)")

    ax = axes[1]
    deltas = rt["elapsed_s"].diff().fillna(rt["elapsed_s"].iloc[0])
    ax.scatter(rt["nodes"], deltas, s=18, alpha=0.7,
               color="#2563eb", edgecolors="none")
    ax.set_xlabel("Graph size (nodes)")
    ax.set_ylabel("Wall time between sampled windows (s)")
    ax.set_title("Sampled per-window runtime vs graph size")
    ax.set_yscale("symlog")

    plt.tight_layout()
    save(fig, "F_BASE_8_runtime_vs_graph_size")


# ---------------------------------------------------------------------
def main() -> None:
    df = load()
    rt = parse_runtime_log()

    fig1(df)
    fig2(df)
    fig3(df)
    fig4(df)
    fig5(df)
    fig6(df)
    fig7(df)
    fig8(rt)

    print()
    print(f"All figures written to: {FIG_DIR}")


if __name__ == "__main__":
    main()