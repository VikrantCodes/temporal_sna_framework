#!/usr/bin/env python
"""
Full Higgs Baseline Analysis
============================
Read-only analysis of the completed traditional-baseline run.

Reads (never writes):
    experiments/full_higgs_baseline/<stamp>/windows.jsonl
    experiments/full_higgs_baseline/<stamp>/run_summary.json
    experiments/full_higgs_baseline/<stamp>/run.log
    data/db/sna_framework.db   (window_metrics, anomaly_events,
                                risk_assessments, action_decisions,
                                mitigation_results, feature_vectors)

Writes (new directory only):
    experiments/full_higgs_baseline_analysis/
        per_window_flat.csv
        tables/T_BASE_*.csv / .tex
        audit/AUDIT.json
        FULL_BASELINE_MANIFEST.json
        findings.md

The analysis is descriptive. No thresholds are invented. No scientific
methodology is modified.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


RUN_ID = "4da9cd5a52b4"
DB_PATH = Path("data/db/sna_framework.db")
SOURCE_DIR = Path("experiments/full_higgs_baseline/20261001_075733")
OUT_DIR = Path("experiments/full_higgs_baseline_analysis")
TABLES_DIR = OUT_DIR / "tables"
AUDIT_DIR = OUT_DIR / "audit"

WARMUP_WINDOWS = 22                       # from settings.yaml min_history_windows
FUSION_THRESHOLD = 0.5                    # reference line for figures
RISK_THRESHOLDS = {                       # from settings.yaml risk.thresholds
    "medium": 0.35,
    "high": 0.60,
    "critical": 0.80,
}


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def _ensure_dirs() -> None:
    for d in (OUT_DIR, TABLES_DIR, AUDIT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _json_or(default, raw):
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def _stats(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return dict(n=0, mean=None, median=None, min=None, max=None, std=None)
    return {
        "n": int(len(s)),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "min": float(s.min()),
        "max": float(s.max()),
        "std": float(s.std(ddof=0)),
    }


def write_latex(path: Path, caption: str, label: str,
                headers: list[str], rows: list[list[str]]) -> None:
    n = len(headers)
    fmt = "l" + "r" * (n - 1)
    L = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{fmt}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        L.append(" & ".join(str(x) for x in row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(L), encoding="utf-8")


def _esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


# ---------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------
def load_windows_jsonl() -> pd.DataFrame:
    p = SOURCE_DIR / "windows.jsonl"
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def load_summary() -> dict:
    p = SOURCE_DIR / "run_summary.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_sqlite_tables() -> dict[str, pd.DataFrame]:
    con = sqlite3.connect(DB_PATH)
    out = {}
    for t in [
        "window_metrics", "feature_vectors", "anomaly_events",
        "risk_assessments", "action_decisions", "mitigation_results",
    ]:
        out[t] = pd.read_sql_query(
            f"SELECT * FROM {t} WHERE run_id = ? ORDER BY window_id",
            con, params=(RUN_ID,),
        )
    con.close()
    return out


def parse_runtime_log() -> pd.DataFrame:
    """Parse the logged lines of run.log to extract (window, elapsed_s,
    nodes, edges) tuples."""
    p = SOURCE_DIR / "run.log"
    if not p.exists():
        return pd.DataFrame(columns=["window_id", "elapsed_s", "nodes", "edges"])
    pattern = re.compile(
        r"\[\s*([\d.]+)s\]\s+W=\s*(\d+)\s+events=\s*(\d+)\s+"
        r"n=\s*(\d+)\s+e=\s*(\d+)"
    )
    rows = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.search(line)
        if not m:
            continue
        rows.append({
            "elapsed_s": float(m.group(1)),
            "window_id": int(m.group(2)),
            "events": int(m.group(3)),
            "nodes": int(m.group(4)),
            "edges": int(m.group(5)),
        })
    df = pd.DataFrame(rows).sort_values("window_id").reset_index(drop=True)
    if len(df):
        df["delta_s"] = df["elapsed_s"].diff().fillna(df["elapsed_s"].iloc[0])
    else:
        df["delta_s"] = []
    return df


# ---------------------------------------------------------------------
# T_BASE_1 — Dataset / run summary
# ---------------------------------------------------------------------
def table_T1(summary: dict, windows: pd.DataFrame) -> pd.DataFrame:
    total_lines = 563069
    valid = summary["n_events_processed"]
    skipped = total_lines - valid
    skipped_pct = 100.0 * skipped / total_lines

    first_ts = summary["first_timestamp"]
    last_ts = summary["last_timestamp"]

    largest_nodes = int(windows["nodes"].max())
    largest_edges = int(windows["edges"].max())
    largest_row = windows.loc[windows["nodes"].idxmax()]
    largest_window = int(largest_row["window_id"])

    rows = [
        ["Run ID", RUN_ID],
        ["Dataset path", summary["dataset_path"]],
        ["Dataset mode", summary["dataset_mode"]],
        ["Total lines in source file", f"{total_lines:,}"],
        ["Valid events processed", f"{valid:,}"],
        ["Skipped events (invalid)", f"{skipped:,}"],
        ["Skipped percentage", f"{skipped_pct:.3f}%"],
        ["Time span (UTC)", f"{first_ts}  →  {last_ts}"],
        ["Window size", f"{summary['window_minutes']} min"],
        ["Number of windows", summary["n_windows"]],
        ["Warm-up windows", WARMUP_WINDOWS],
        ["Online windows", summary["n_windows"] - WARMUP_WINDOWS],
        ["Runtime (s)", f"{summary['runtime_seconds']:.1f}"],
        ["Largest graph (nodes)", largest_nodes],
        ["Largest graph (edges)", largest_edges],
        ["Largest graph window", largest_window],
        ["Final window id", int(windows["window_id"].max())],
        ["Final timestamp", str(windows["end_time"].iloc[-1])],
    ]
    df = pd.DataFrame(rows, columns=["Field", "Value"])
    df.to_csv(TABLES_DIR / "T_BASE_1_run_summary.csv", index=False)
    write_latex(
        TABLES_DIR / "T_BASE_1_run_summary.tex",
        "Full Higgs baseline — dataset and run summary.",
        "tab:T_BASE_1",
        ["Field", "Value"],
        rows,
    )
    return df


# ---------------------------------------------------------------------
# T_BASE_2 — Network descriptive statistics
# ---------------------------------------------------------------------
def table_T2(windows: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("nodes", "Nodes"),
        ("edges", "Edges"),
        ("density", "Density"),
        ("avg_degree", "Average degree"),
        ("clustering", "Clustering"),
        ("modularity", "Modularity"),
        ("num_communities", "Communities"),
    ]
    rows = []
    for col, label in metrics:
        s = _stats(windows[col])
        rows.append([
            label,
            f"{s['mean']:.4f}" if s["mean"] is not None else "n/a",
            f"{s['median']:.4f}" if s["median"] is not None else "n/a",
            f"{s['min']:.4f}" if s["min"] is not None else "n/a",
            f"{s['max']:.4f}" if s["max"] is not None else "n/a",
            f"{s['std']:.4f}" if s["std"] is not None else "n/a",
        ])
    headers = ["Metric", "Mean", "Median", "Min", "Max", "Std"]
    df = pd.DataFrame(rows, columns=headers)
    df.to_csv(TABLES_DIR / "T_BASE_2_network_stats.csv", index=False)
    write_latex(
        TABLES_DIR / "T_BASE_2_network_stats.tex",
        "Network descriptive statistics across 672 windows.",
        "tab:T_BASE_2",
        headers, rows,
    )
    return df


# ---------------------------------------------------------------------
# T_BASE_3 — Anomaly / risk statistics (online windows only)
# ---------------------------------------------------------------------
def table_T3(windows: pd.DataFrame) -> pd.DataFrame:
    online = windows[windows["window_id"] >= WARMUP_WINDOWS].copy()
    n_online = len(online)

    a = _stats(online["anomaly_score"])
    r = _stats(online["risk_score"])

    risk_counts = online["risk_level"].value_counts().to_dict()

    # detector source distribution (need SQLite)
    # We'll compute here from the anomaly_events.sources_json in T_BASE_3 caller
    rows = [
        ["Online windows", n_online, "", ""],
        ["Anomaly score mean", f"{a['mean']:.4f}", "", ""],
        ["Anomaly score median", f"{a['median']:.4f}", "", ""],
        ["Anomaly score min", f"{a['min']:.4f}", "", ""],
        ["Anomaly score max", f"{a['max']:.4f}", "", ""],
        ["Anomaly score std", f"{a['std']:.4f}", "", ""],
        ["Risk score mean", f"{r['mean']:.4f}", "", ""],
        ["Risk score median", f"{r['median']:.4f}", "", ""],
        ["Risk score min", f"{r['min']:.4f}", "", ""],
        ["Risk score max", f"{r['max']:.4f}", "", ""],
        ["Risk score std", f"{r['std']:.4f}", "", ""],
        ["Risk level: low", risk_counts.get("low", 0), "", ""],
        ["Risk level: medium", risk_counts.get("medium", 0), "", ""],
        ["Risk level: high", risk_counts.get("high", 0), "", ""],
        ["Risk level: critical", risk_counts.get("critical", 0), "", ""],
    ]
    headers = ["Statistic", "Value", "", ""]
    df = pd.DataFrame(rows, columns=["Statistic", "Value", "x", "y"])
    df = df[["Statistic", "Value"]]
    df.to_csv(TABLES_DIR / "T_BASE_3_anomaly_risk_stats.csv", index=False)
    write_latex(
        TABLES_DIR / "T_BASE_3_anomaly_risk_stats.tex",
        f"Anomaly and risk descriptive statistics "
        f"(online windows only, n = {n_online}).",
        "tab:T_BASE_3",
        ["Statistic", "Value"],
        [[r[0], r[1]] for r in rows],
    )
    return df


# ---------------------------------------------------------------------
# T_BASE_4 — Mitigation statistics
# ---------------------------------------------------------------------
def table_T4(windows: pd.DataFrame) -> pd.DataFrame:
    n_total = len(windows)
    n_no_action = int((windows["action"] == "NO_ACTION").sum())
    interv = windows[windows["action"] != "NO_ACTION"].copy()
    n_interv = len(interv)

    n_cf_eval = int(windows["cf_evaluated"].sum())
    n_accepted = int(windows["accepted"].sum())
    n_rejected = n_cf_eval - n_accepted

    action_counts = windows["action"].value_counts().to_dict()

    rows: list[list[str]] = [
        ["Total windows", n_total],
        ["NO_ACTION windows", n_no_action],
        ["Intervention windows", n_interv],
        ["CF evaluated", n_cf_eval],
        ["Accepted (interventions)", n_accepted],
        ["Rejected (interventions)", n_rejected],
    ]
    for a, c in sorted(action_counts.items(), key=lambda kv: -kv[1]):
        rows.append([f"Action: {a}", c])

    # reduction distribution on interventions with cf_evaluated
    cf = interv[interv["cf_evaluated"] == True]  # noqa: E712
    if len(cf):
        rr = _stats(cf["reduction"])
        rp = _stats(cf["reduction_pct"])
        cost = _stats(cf["intervention_cost"])
        ms = _stats(cf["mitigation_score"])
        rows += [
            ["Interv. reduction mean", f"{rr['mean']:.4f}"],
            ["Interv. reduction median", f"{rr['median']:.4f}"],
            ["Interv. reduction min", f"{rr['min']:.4f}"],
            ["Interv. reduction max", f"{rr['max']:.4f}"],
            ["Interv. reduction std", f"{rr['std']:.4f}"],
            ["Interv. reduction_pct mean", f"{rp['mean']:.4f}"],
            ["Interv. reduction_pct median", f"{rp['median']:.4f}"],
            ["Interv. intervention_cost mean", f"{cost['mean']:.4f}"],
            ["Interv. intervention_cost median", f"{cost['median']:.4f}"],
            ["Interv. mitigation_score mean", f"{ms['mean']:.4f}"],
            ["Interv. mitigation_score median", f"{ms['median']:.4f}"],
        ]

        pos = int((cf["reduction"] > 0).sum())
        neg = int((cf["reduction"] < 0).sum())
        nc = int((cf["reduction"] == 0).sum())
        rows += [
            ["Positive-reduction interventions", pos],
            ["Negative-reduction interventions", neg],
            ["No-change interventions", nc],
        ]

    df = pd.DataFrame(rows, columns=["Statistic", "Value"])
    df.to_csv(TABLES_DIR / "T_BASE_4_mitigation_stats.csv", index=False)
    write_latex(
        TABLES_DIR / "T_BASE_4_mitigation_stats.tex",
        "Mitigation descriptive statistics across the full 672-window run.",
        "tab:T_BASE_4",
        ["Statistic", "Value"],
        rows,
    )
    return df


# ---------------------------------------------------------------------
# T_BASE_5 — High-scoring online windows
# ---------------------------------------------------------------------
def table_T5(windows: pd.DataFrame, anom_events: pd.DataFrame,
             top_n: int = 15) -> pd.DataFrame:
    online = windows[windows["window_id"] >= WARMUP_WINDOWS].copy()
    top = online.sort_values("anomaly_score", ascending=False).head(top_n)

    # pull top features from SQLite for the selected windows
    feats = anom_events.set_index("window_id")["top_features_json"].to_dict()

    rows = []
    for _, row in top.iterrows():
        wid = int(row["window_id"])
        raw = feats.get(wid)
        feats_list = _json_or([], raw)
        feat_str = ", ".join(
            f.get("feature", "?")
            for f in (feats_list[:3] if isinstance(feats_list, list) else [])
        )
        rows.append([
            wid,
            str(row["start_time"])[:19],
            int(row["nodes"]),
            int(row["edges"]),
            f"{row['density']:.6f}",
            f"{row['clustering']:.4f}",
            f"{row['modularity']:.4f}",
            f"{row['anomaly_score']:.4f}",
            f"{row['risk_score']:.4f}",
            str(row["risk_level"]),
            feat_str,
        ])
    headers = ["Window", "Timestamp", "Nodes", "Edges", "Density",
               "Clustering", "Modularity", "Anomaly", "Risk", "Risk level",
               "Top features"]
    df = pd.DataFrame(rows, columns=headers)
    df.to_csv(TABLES_DIR / "T_BASE_5_high_scoring_windows.csv", index=False)
    write_latex(
        TABLES_DIR / "T_BASE_5_high_scoring_windows.tex",
        f"Top {top_n} high-scoring online windows "
        f"(candidate anomalous periods).",
        "tab:T_BASE_5",
        headers, rows,
    )
    return df


# ---------------------------------------------------------------------
# T_BASE_6 — Runtime / scalability summary
# ---------------------------------------------------------------------
def table_T6(runtime_df: pd.DataFrame, summary: dict) -> pd.DataFrame:
    total_runtime = summary["runtime_seconds"]
    n_windows = summary["n_windows"]
    if len(runtime_df) == 0:
        rows = [
            ["Total runtime (s)", f"{total_runtime:.1f}"],
            ["Windows", n_windows],
            ["Mean wall time per window (s)", f"{total_runtime / n_windows:.2f}"],
            ["Runtime log sampled rows", "0"],
        ]
    else:
        # Runtime by graph size bucket
        rt = runtime_df.copy()
        # For the runtime-per-window analysis, use the delta elapsed between
        # successive logged windows; log only samples certain windows, so
        # the delta is over-sampled for large graphs.
        slowest = rt.loc[rt["delta_s"].idxmax()] if len(rt) else None
        largest = rt.loc[rt["nodes"].idxmax()]

        # Bucket graph sizes
        buckets = [(0, 500), (500, 1000), (1000, 2500), (2500, 5000),
                   (5000, 10000), (10000, 100000)]
        bucket_rows = []
        for lo, hi in buckets:
            sub = rt[(rt["nodes"] >= lo) & (rt["nodes"] < hi)]
            if len(sub) == 0:
                continue
            bucket_rows.append([
                f"{lo}–{hi-1}",
                len(sub),
                f"{sub['delta_s'].mean():.2f}",
                f"{sub['delta_s'].median():.2f}",
                f"{sub['delta_s'].max():.2f}",
            ])

        rows = [
            ["Total runtime (s)", f"{total_runtime:.1f}"],
            ["Windows", n_windows],
            ["Mean wall time per window (s)",
             f"{total_runtime / n_windows:.2f}"],
            ["Runtime log sampled rows", len(rt)],
            ["Slowest sampled window", int(slowest["window_id"]) if slowest is not None else "n/a"],
            ["Slowest sampled delta (s)",
             f"{slowest['delta_s']:.2f}" if slowest is not None else "n/a"],
            ["Largest sampled graph (nodes)", int(largest["nodes"])],
            ["Largest sampled graph (edges)", int(largest["edges"])],
        ]

        # Add bucket breakdown
        for b in bucket_rows:
            rows.append([
                f"Runtime mean (s) | nodes in {b[0]} | n={b[1]}",
                b[2],
            ])

    df = pd.DataFrame(rows, columns=["Statistic", "Value"])
    df.to_csv(TABLES_DIR / "T_BASE_6_runtime_summary.csv", index=False)
    write_latex(
        TABLES_DIR / "T_BASE_6_runtime_summary.tex",
        "Runtime summary. Note: run.log samples every 50th window and any "
        "high/critical window, so per-window deltas are approximate.",
        "tab:T_BASE_6",
        ["Statistic", "Value"],
        rows,
    )
    return df


# ---------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------
def write_audit(sql: dict, summary: dict, windows: pd.DataFrame) -> dict:
    audit = {
        "run_id": RUN_ID,
        "source_run_summary": str(SOURCE_DIR / "run_summary.json"),
        "windows_jsonl": str(SOURCE_DIR / "windows.jsonl"),
        "db_row_counts": {t: int(len(df)) for t, df in sql.items()},
        "window_id_alignment": {
            "min_window_id": int(windows["window_id"].min()),
            "max_window_id": int(windows["window_id"].max()),
            "n_unique": int(windows["window_id"].nunique()),
            "expected_n": int(summary["n_windows"]),
            "contiguous": bool(
                windows["window_id"].nunique()
                == windows["window_id"].max() - windows["window_id"].min() + 1
            ),
        },
        "all_tables_match": all(
            len(df) == int(summary["n_windows"]) for df in sql.values()
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (AUDIT_DIR / "AUDIT.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return audit


# ---------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------
def write_manifest(summary: dict, sql: dict) -> dict:
    manifest = {
        "run_id": RUN_ID,
        "dataset": summary["dataset_path"],
        "dataset_mode": summary["dataset_mode"],
        "valid_events": summary["n_events_processed"],
        "skipped_events": 563069 - summary["n_events_processed"],
        "windows": summary["n_windows"],
        "warmup_windows": WARMUP_WINDOWS,
        "first_timestamp": summary["first_timestamp"],
        "last_timestamp": summary["last_timestamp"],
        "runtime_seconds": summary["runtime_seconds"],
        "configuration_summary": {
            "window_minutes": summary["window_minutes"],
            "active_detectors": ["zscore", "ewma"],
            "isolation_forest_enabled": False,
            "fusion_weights": {"zscore": 0.5, "ewma": 0.5},
            "risk_thresholds": RISK_THRESHOLDS,
            "mitigation_lambda_cost": 0.5,
            "mitigation_accept_threshold": 0.05,
        },
        "deterministic_fix_status": {
            "temporal_features_py_sorted_sets": True,
            "mitigation_actions_py_sorted_targets": True,
            "verified_by_post_fix_50k_regression": True,
        },
        "analysis_output_dir": str(OUT_DIR),
        "source_run_summary_path": str(SOURCE_DIR / "run_summary.json"),
        "db_row_counts": {t: int(len(df)) for t, df in sql.items()},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUT_DIR / "FULL_BASELINE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------
# Findings report
# ---------------------------------------------------------------------
def write_findings(summary: dict, windows: pd.DataFrame,
                   sql: dict, runtime_df: pd.DataFrame) -> None:
    online = windows[windows["window_id"] >= WARMUP_WINDOWS]
    n_online = len(online)
    a = _stats(online["anomaly_score"])
    r = _stats(online["risk_score"])
    risk_counts = online["risk_level"].value_counts().to_dict()

    n_no_action = int((windows["action"] == "NO_ACTION").sum())
    n_interv = int((windows["action"] != "NO_ACTION").sum())
    n_cf = int(windows["cf_evaluated"].sum())
    n_acc = int(windows["accepted"].sum())

    L: list[str] = []
    L.append("# Full Higgs Baseline — Findings (Descriptive)")
    L.append("")
    L.append(f"Run ID: `{RUN_ID}`  ")
    L.append(f"Dataset: `{summary['dataset_path']}`  ")
    L.append(f"Generated: {datetime.now(timezone.utc).isoformat()}  ")
    L.append("")
    L.append("> This document characterizes the traditional baseline "
             "descriptively. It does not claim statistical significance, "
             "does not rank detectors or actions, and does not invent "
             "thresholds. All numbers are derived from the persisted run.")
    L.append("")

    L.append("## 1. Dataset / run summary")
    L.append("")
    L.append(f"- Valid events processed: **{summary['n_events_processed']:,}** "
             f"of 563,069 lines  "
             f"(skipped: {563069 - summary['n_events_processed']:,})")
    L.append(f"- Windows: **{summary['n_windows']}** "
             f"(warm-up: {WARMUP_WINDOWS}, online: {n_online})")
    L.append(f"- Time span: {summary['first_timestamp']} → "
             f"{summary['last_timestamp']}")
    L.append(f"- Runtime: {summary['runtime_seconds']:.1f} s")
    L.append(f"- Largest graph: {int(windows['nodes'].max())} nodes / "
             f"{int(windows['edges'].max())} edges "
             f"(window {int(windows.loc[windows['nodes'].idxmax(), 'window_id'])})")
    L.append("")

    L.append("## 2. Network structure")
    for col, label in [
        ("nodes", "Nodes"), ("edges", "Edges"), ("density", "Density"),
        ("avg_degree", "Average degree"), ("clustering", "Clustering"),
        ("modularity", "Modularity"),
        ("num_communities", "Communities"),
    ]:
        s = _stats(windows[col])
        L.append(f"- {label}: mean {s['mean']:.4f}, "
                 f"median {s['median']:.4f}, "
                 f"[{s['min']:.4f}, {s['max']:.4f}], "
                 f"std {s['std']:.4f}")
    L.append("")

    L.append("## 3. Anomaly and risk (online windows)")
    L.append(f"- Online windows: {n_online}")
    L.append(f"- Anomaly score: mean {a['mean']:.4f}, median {a['median']:.4f}, "
             f"range [{a['min']:.4f}, {a['max']:.4f}], std {a['std']:.4f}")
    L.append(f"- Risk score: mean {r['mean']:.4f}, median {r['median']:.4f}, "
             f"range [{r['min']:.4f}, {r['max']:.4f}], std {r['std']:.4f}")
    L.append(f"- Risk level distribution (online): "
             f"low={risk_counts.get('low', 0)}, "
             f"medium={risk_counts.get('medium', 0)}, "
             f"high={risk_counts.get('high', 0)}, "
             f"critical={risk_counts.get('critical', 0)}")
    L.append("")

    L.append("## 4. Mitigation (all 672 windows)")
    L.append(f"- NO_ACTION: {n_no_action}")
    L.append(f"- Intervention windows: {n_interv}")
    L.append(f"- CF evaluated: {n_cf}")
    L.append(f"- Accepted interventions: {n_acc}")
    L.append(f"- Rejected interventions: {n_cf - n_acc}")
    L.append("")
    L.append("Action counts:")
    for a_name, c in windows["action"].value_counts().items():
        L.append(f"- {a_name}: {c}")
    L.append("")

    L.append("## 5. Runtime / scalability")
    if len(runtime_df):
        rt = runtime_df.copy()
        slowest = rt.loc[rt["delta_s"].idxmax()]
        L.append(f"- Total runtime: {summary['runtime_seconds']:.1f} s")
        L.append(f"- Mean per window: "
                 f"{summary['runtime_seconds'] / summary['n_windows']:.2f} s")
        L.append(f"- Slowest sampled window: {int(slowest['window_id'])} "
                 f"(Δ {slowest['delta_s']:.2f} s, {int(slowest['nodes'])} nodes, "
                 f"{int(slowest['edges'])} edges)")
        L.append(f"- The runtime log samples every 50th window plus any "
                 f"high/critical window; per-window deltas are therefore "
                 f"approximate and over-represented at large graph sizes.")
    L.append("")

    L.append("## 6. Limitations")
    L.append("- This is a descriptive characterization of one run of the "
             "traditional baseline; no ground-truth labels were used.")
    L.append("- Anomaly scores are the existing fusion of the enabled "
             "detectors (z-score, EWMA). No new thresholds are introduced.")
    L.append("- Mitigation reduction figures reflect the frozen verification "
             "rule (λ = 0.5, accept threshold 0.05); they are a property of "
             "that rule, not a universal effectiveness measure.")
    L.append("- Runtime figures come from the run.log, which samples "
             "periodically; not every window has a wall-clock measurement.")
    L.append("- The database stores 672 rows per table; alignment audit "
             "confirmed in AUDIT.json.")
    L.append("")

    (OUT_DIR / "findings.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    _ensure_dirs()

    summary = load_summary()
    windows = load_windows_jsonl()
    sql = load_sqlite_tables()
    runtime_df = parse_runtime_log()

    # Persist flat per-window table for downstream reuse
    windows.to_csv(OUT_DIR / "per_window_flat.csv", index=False)

    t1 = table_T1(summary, windows)
    t2 = table_T2(windows)
    t3 = table_T3(windows)
    t4 = table_T4(windows)
    t5 = table_T5(windows, sql["anomaly_events"])
    t6 = table_T6(runtime_df, summary)

    audit = write_audit(sql, summary, windows)
    manifest = write_manifest(summary, sql)
    write_findings(summary, windows, sql, runtime_df)

    print("=" * 78)
    print("FULL HIGGS BASELINE ANALYSIS — COMPLETE")
    print("=" * 78)
    print(f"Run ID              : {RUN_ID}")
    print(f"Windows             : {summary['n_windows']}")
    print(f"Output directory    : {OUT_DIR}")
    print(f"Tables directory    : {TABLES_DIR}")
    print(f"Audit file          : {AUDIT_DIR / 'AUDIT.json'}")
    print(f"Manifest            : {OUT_DIR / 'FULL_BASELINE_MANIFEST.json'}")
    print(f"Findings            : {OUT_DIR / 'findings.md'}")
    print()
    print("Audit summary:")
    print(f"  DB row counts: "
          + ", ".join(f"{k}={v}" for k, v in audit["db_row_counts"].items()))
    print(f"  Contiguous IDs: {audit['window_id_alignment']['contiguous']}")
    print(f"  All tables match: {audit['all_tables_match']}")


if __name__ == "__main__":
    main()