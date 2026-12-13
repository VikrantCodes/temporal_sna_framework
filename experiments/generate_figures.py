"""
Tier 2 Figure Generation
========================
Reads only the frozen Tier 2 CSVs. Generates 8 publication figures
plus figure_manifest.json.

Run from project root:
    python -m experiments.generate_figures
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("figgen")

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
EXPERIMENT_ID = "tier2_20260918_150946_9ebc66"
ROOT = Path("experiments/results") / EXPERIMENT_ID
TIER2 = ROOT / "tier2"
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Journal-style rcParams
# -------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
})

DETECTOR_COLORS = {
    "volume": "#1f77b4",
    "sna": "#2ca02c",
    "zscore": "#d62728",
    "ewma": "#ff7f0e",
    "fusion": "#9467bd",
}
DETECTOR_LABELS = {
    "volume": "Volume",
    "sna": "SNA",
    "zscore": "Z-score",
    "ewma": "EWMA",
    "fusion": "Fusion",
}
DETECTOR_ORDER = ["volume", "sna", "zscore", "ewma", "fusion"]

ANOMALY_ORDER = [
    "NODE_ACTIVITY_BURST",
    "EDGE_BURST",
    "COORDINATED_GROUP",
    "COMMUNITY_PERTURBATION",
    "TEMPORAL_DRIFT",
    "NETWORK_STRUCTURAL_CHANGE",
]
ANOMALY_SHORT = {
    "NODE_ACTIVITY_BURST": "Node\nBurst",
    "EDGE_BURST": "Edge\nBurst",
    "COORDINATED_GROUP": "Coordin.\nGroup",
    "COMMUNITY_PERTURBATION": "Community\nPerturb.",
    "TEMPORAL_DRIFT": "Temporal\nDrift",
    "NETWORK_STRUCTURAL_CHANGE": "Network\nStruct.",
}

THRESHOLDS = [0.4, 0.6, 0.8]


# ===================================================================
# Load data once
# ===================================================================
def load_data():
    det_cmp = pd.read_csv(TIER2 / "detector_comparison.csv")
    det_type = pd.read_csv(TIER2 / "detector_by_anomaly_type.csv")
    track_cmp = pd.read_csv(TIER2 / "track_comparison.csv")
    per_inj = pd.read_csv(TIER2 / "per_injection_results.csv")
    fusion = pd.read_csv(TIER2 / "fusion_retention.csv")
    structural = pd.read_csv(TIER2 / "structural_effect.csv")
    return det_cmp, det_type, track_cmp, per_inj, fusion, structural


# ===================================================================
# Figure 1 — Detector F1 across thresholds
# ===================================================================
def fig01(det_cmp: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for det in DETECTOR_ORDER:
        sub = det_cmp[det_cmp["detector"] == det].sort_values("threshold")
        ax.plot(sub["threshold"], sub["mean_f1"],
                marker="o", linewidth=1.8,
                color=DETECTOR_COLORS[det], label=DETECTOR_LABELS[det])
    ax.set_xlabel("Anomaly-score threshold")
    ax.set_ylabel("Mean F1")
    ax.set_title("Detector F1 across anomaly-score thresholds")
    ax.set_xticks(THRESHOLDS)
    ax.legend(frameon=False, loc="best")
    fig.savefig(FIGDIR / "01_detector_f1_threshold.png")
    plt.close(fig)
    return {
        "filename": "01_detector_f1_threshold.png",
        "title": "Detector F1 across anomaly-score thresholds",
        "source_csv": "tier2/detector_comparison.csv",
        "filters": "none",
        "aggregation": "mean_f1 per detector × threshold (across 150 runs)",
        "x_axis": "Threshold (0.4, 0.6, 0.8)",
        "y_axis": "Mean F1",
        "purpose": "Show F1 across thresholds — no winner annotated",
        "research_question": "RQ1, RQ4",
    }


# ===================================================================
# Figure 2 — Detector × anomaly heatmap @ 0.6
# ===================================================================
def fig02(det_type: pd.DataFrame) -> dict:
    sub = det_type[det_type["threshold"] == 0.6]
    pivot = sub.pivot(index="detector", columns="anomaly_type",
                      values="mean_f1")
    pivot = pivot.reindex(index=DETECTOR_ORDER, columns=ANOMALY_ORDER)

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis",
                   vmin=0.0, vmax=np.nanmax(pivot.values))
    ax.set_xticks(np.arange(len(ANOMALY_ORDER)))
    ax.set_xticklabels([ANOMALY_SHORT[a] for a in ANOMALY_ORDER],
                       rotation=0, fontsize=8)
    ax.set_yticks(np.arange(len(DETECTOR_ORDER)))
    ax.set_yticklabels([DETECTOR_LABELS[d] for d in DETECTOR_ORDER])
    ax.set_title("Detector F1 by anomaly type at threshold 0.60")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < np.nanmax(pivot.values)*0.6 else "black",
                        fontsize=8)
    cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Mean F1", fontsize=9)
    ax.grid(False)
    fig.savefig(FIGDIR / "02_detector_anomaly_heatmap.png")
    plt.close(fig)
    return {
        "filename": "02_detector_anomaly_heatmap.png",
        "title": "Detector F1 by anomaly type at threshold 0.60",
        "source_csv": "tier2/detector_by_anomaly_type.csv",
        "filters": "threshold == 0.6",
        "aggregation": "mean_f1 per detector × anomaly type",
        "x_axis": "Anomaly type",
        "y_axis": "Detector",
        "purpose": "Show detector × anomaly-type performance matrix",
        "research_question": "RQ1",
    }


# ===================================================================
# Figure 3 — Track A vs Track B ΔF1
# ===================================================================
def fig03(track_cmp: pd.DataFrame) -> dict:
    sub = track_cmp[track_cmp["threshold"] == 0.6].copy()

    # Aggregate per (anomaly_type, detector) — should be unique rows per
    # (detector, anomaly, threshold) in track_comparison.csv
    pivot = sub.pivot(index="anomaly_type", columns="detector",
                      values="delta_F1")
    pivot = pivot.reindex(index=ANOMALY_ORDER, columns=DETECTOR_ORDER)

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    n = len(ANOMALY_ORDER)
    w = 0.16
    x = np.arange(n)

    for i, det in enumerate(DETECTOR_ORDER):
        vals = pivot[det].values.astype(float)
        ax.bar(x + (i - 2) * w, vals, width=w,
               color=DETECTOR_COLORS[det], label=DETECTOR_LABELS[det])

    ax.set_xticks(x)
    ax.set_xticklabels([ANOMALY_SHORT[a] for a in ANOMALY_ORDER], fontsize=8)
    ax.set_ylabel("ΔF1 (Track A − Track B)")
    ax.set_title("Change in F1 from volume-changing to volume-preserving anomalies")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="best")
    fig.savefig(FIGDIR / "03_track_A_vs_B_delta_f1.png")
    plt.close(fig)
    return {
        "filename": "03_track_A_vs_B_delta_f1.png",
        "title": "Change in F1 from volume-changing to volume-preserving anomalies",
        "source_csv": "tier2/track_comparison.csv",
        "filters": "threshold == 0.6",
        "aggregation": "delta_F1 = F1_Track_A − F1_Track_B",
        "x_axis": "Anomaly type",
        "y_axis": "ΔF1 (Track A − Track B)",
        "purpose": "Show effect of VP on detection",
        "research_question": "RQ2",
    }


# ===================================================================
# Figure 4 — Threshold trade-off (two panels)
# ===================================================================
def fig04(det_cmp: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))

    for det in DETECTOR_ORDER:
        sub = det_cmp[det_cmp["detector"] == det].sort_values("threshold")
        axes[0].plot(sub["threshold"], sub["recall"],
                     marker="o", color=DETECTOR_COLORS[det],
                     label=DETECTOR_LABELS[det], linewidth=1.6)
        axes[1].plot(sub["threshold"], sub["total_false_alarms"],
                     marker="s", color=DETECTOR_COLORS[det],
                     label=DETECTOR_LABELS[det], linewidth=1.6)

    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Recall")
    axes[0].set_title("(A) Recall across thresholds")
    axes[0].set_xticks(THRESHOLDS)

    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("False alarm count")
    axes[1].set_title("(B) False alarms across thresholds")
    axes[1].set_xticks(THRESHOLDS)
    axes[1].set_yscale("log")

    axes[0].legend(frameon=False, loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "04_threshold_tradeoff.png")
    plt.close(fig)
    return {
        "filename": "04_threshold_tradeoff.png",
        "title": "Detection recall and false alarms across thresholds",
        "source_csv": "tier2/detector_comparison.csv",
        "filters": "none",
        "aggregation": "recall and total_false_alarms per detector × threshold",
        "x_axis": "Threshold (0.4, 0.6, 0.8)",
        "y_axis": "Panel A: Recall | Panel B: FA count (log)",
        "purpose": "Show recall–FA trade-off",
        "research_question": "RQ4",
    }


# ===================================================================
# Figure 5 — Severity response (facets by anomaly type)
# ===================================================================
def fig05(per_inj: pd.DataFrame) -> dict:
    # Track A only, keep 3 thresholds separate? No — use threshold-agnostic
    # peak score. But peak_score is threshold-independent by design.
    # Deduplicate: use per (run_id, detector) peak_score from any threshold row
    sub = per_inj[(per_inj["track"] == "A") & (per_inj["threshold"] == 0.6)].copy()

    # Filter to detectors we want
    subset = sub[sub["detector"].isin(["volume", "sna", "zscore", "ewma"])]

    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.5), sharey=True)
    sev_order = ["low", "medium", "high"]

    for idx, atype in enumerate(ANOMALY_ORDER):
        ax = axes[idx // 3, idx % 3]
        a_sub = subset[subset["anomaly_type"] == atype]
        for det in ["volume", "sna", "zscore", "ewma"]:
            d_sub = a_sub[a_sub["detector"] == det]
            means = [d_sub[d_sub["severity"] == s]["peak_score"].mean()
                     for s in sev_order]
            ax.plot(sev_order, means, marker="o",
                    color=DETECTOR_COLORS[det], label=DETECTOR_LABELS[det],
                    linewidth=1.6)
        ax.set_title(ANOMALY_SHORT[atype].replace("\n", " "), fontsize=9)
        ax.set_ylim(0.0, 1.05)
        ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--")

    axes[0, 0].set_ylabel("Mean peak score")
    axes[1, 0].set_ylabel("Mean peak score")
    for ax in axes[-1]:
        ax.set_xlabel("Severity")

    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Detector peak score across anomaly severity levels (Track A)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGDIR / "05_severity_response.png")
    plt.close(fig)
    return {
        "filename": "05_severity_response.png",
        "title": "Detector peak score across anomaly severity levels (Track A)",
        "source_csv": "tier2/per_injection_results.csv",
        "filters": "track == 'A', threshold == 0.6",
        "aggregation": "mean(peak_score) per detector × severity × anomaly type",
        "x_axis": "Severity (low, medium, high)",
        "y_axis": "Mean peak score",
        "purpose": "Show severity scaling and saturation",
        "research_question": "RQ1",
    }


# ===================================================================
# Figure 6 — Fusion retention scatter
# ===================================================================
def fig06(fusion: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    cmap = plt.get_cmap("tab10")
    for i, atype in enumerate(ANOMALY_ORDER):
        sub = fusion[fusion["anomaly_type"] == atype]
        ax.scatter(sub["component_peak"], sub["fusion_peak"],
                   s=30, alpha=0.75, label=ANOMALY_SHORT[atype].replace("\n", " "),
                   color=cmap(i), edgecolors="none")
    lim = [0.0, 1.05]
    ax.plot(lim, lim, "k--", linewidth=0.8, label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Strongest component peak (max of z-score, EWMA)")
    ax.set_ylabel("Fusion peak")
    ax.set_title("Fusion peak versus strongest component peak")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(FIGDIR / "06_fusion_retention.png")
    plt.close(fig)
    return {
        "filename": "06_fusion_retention.png",
        "title": "Fusion peak versus strongest component peak",
        "source_csv": "tier2/fusion_retention.csv",
        "filters": "none",
        "aggregation": "raw per injection (150 points)",
        "x_axis": "component_peak",
        "y_axis": "fusion_peak",
        "purpose": "Show fusion retention relative to strongest component",
        "research_question": "RQ3",
    }


# ===================================================================
# Figure 7 — Structural signatures (two panels)
# ===================================================================
def fig07(structural: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))

    metrics = [("delta_avg_degree", "(A) Δ average degree"),
               ("delta_modularity", "(B) Δ modularity")]

    for ax, (col, title) in zip(axes, metrics):
        positions = []
        labels = []
        pos = 0
        for atype in ANOMALY_ORDER:
            for track in ["A", "B"]:
                sub = structural[(structural["anomaly_type"] == atype) &
                                 (structural["track"] == track)][col].values
                if len(sub) == 0:
                    continue
                color = "#1f77b4" if track == "A" else "#ff7f0e"
                bp = ax.boxplot([sub], positions=[pos], widths=0.6,
                                patch_artist=True, showfliers=False)
                for patch in bp["boxes"]:
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                positions.append(pos)
                labels.append(f"{ANOMALY_SHORT[atype].replace(chr(10), ' ')}\n{track}")
                pos += 1
            pos += 0.5

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=7, rotation=0)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel("Delta")

    # Legend
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#1f77b4", alpha=0.7, label="Track A"),
               Patch(facecolor="#ff7f0e", alpha=0.7, label="Track B")]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="best")

    fig.suptitle("Structural changes produced by injected anomalies", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGDIR / "07_structural_signatures.png")
    plt.close(fig)
    return {
        "filename": "07_structural_signatures.png",
        "title": "Structural changes produced by injected anomalies",
        "source_csv": "tier2/structural_effect.csv",
        "filters": "none",
        "aggregation": "distribution of delta values per anomaly type × track",
        "x_axis": "Anomaly type × Track",
        "y_axis": "Panel A: Δavg_degree | Panel B: Δmodularity",
        "purpose": "Compare structural signatures across anomalies and tracks",
        "research_question": "RQ1, RQ2",
    }


# ===================================================================
# Figure 8 — Pre-event vs at/after-event detections
# ===================================================================
def fig08(det_cmp: pd.DataFrame) -> dict:
    fig, ax = plt.subplots(figsize=(9.0, 4.0))

    labels = []
    pre_vals = []
    causal_vals = []

    for det in DETECTOR_ORDER:
        for thr in THRESHOLDS:
            row = det_cmp[(det_cmp["detector"] == det) &
                          (det_cmp["threshold"] == thr)]
            if row.empty:
                continue
            total = int(row["detections"].iloc[0])
            pre = int(row["pre_event_alerts"].iloc[0])
            causal = max(0, total - pre)
            labels.append(f"{DETECTOR_LABELS[det]}\n@{thr}")
            pre_vals.append(pre)
            causal_vals.append(causal)

    x = np.arange(len(labels))
    ax.bar(x, pre_vals, label="Pre-event", color="#d62728")
    ax.bar(x, causal_vals, bottom=pre_vals, label="At/after-event",
           color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Number of detections")
    ax.set_title("Pre-event and at/after-event detections across thresholds")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIGDIR / "08_pre_event_vs_causal.png")
    plt.close(fig)
    return {
        "filename": "08_pre_event_vs_causal.png",
        "title": "Pre-event and at/after-event detections across thresholds",
        "source_csv": "tier2/detector_comparison.csv",
        "filters": "none",
        "aggregation": "detections split into pre_event_alerts and (detections − pre_event_alerts)",
        "x_axis": "Detector × threshold",
        "y_axis": "Number of detections (stacked)",
        "purpose": "Diagnostic for temporal attribution of detections",
        "research_question": "RQ3 (additional diagnostic)",
        "caption": ("Primary TP evaluation uses the frozen ±2 tolerance rule; "
                    "pre-event detections are shown separately as an additional "
                    "diagnostic."),
    }


# ===================================================================
# Manifest writer
# ===================================================================
def write_manifest(entries: list[dict]) -> None:
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "generated_from": str(TIER2).replace("\\", "/"),
        "figures": entries,
    }
    with (FIGDIR / "figure_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Wrote manifest: {FIGDIR / 'figure_manifest.json'}")


# ===================================================================
# Main
# ===================================================================
def main() -> int:
    logger.info("=" * 90)
    logger.info(f"Generating Tier 2 figures for {EXPERIMENT_ID}")
    logger.info("=" * 90)

    det_cmp, det_type, track_cmp, per_inj, fusion, structural = load_data()

    entries: list[dict] = []

    logger.info("Generating figure 01 ...")
    entries.append(fig01(det_cmp))

    logger.info("Generating figure 02 ...")
    entries.append(fig02(det_type))

    logger.info("Generating figure 03 ...")
    entries.append(fig03(track_cmp))

    logger.info("Generating figure 04 ...")
    entries.append(fig04(det_cmp))

    logger.info("Generating figure 05 ...")
    entries.append(fig05(per_inj))

    logger.info("Generating figure 06 ...")
    entries.append(fig06(fusion))

    logger.info("Generating figure 07 ...")
    entries.append(fig07(structural))

    logger.info("Generating figure 08 ...")
    entries.append(fig08(det_cmp))

    write_manifest(entries)

    logger.info(f"All 8 figures written to {FIGDIR}")
    logger.info("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())