#!/usr/bin/env python3
"""Summarize an agentic research run (decisions, family coverage, counterfactuals).

Usage (project root, venv active):
    python analyze_agentic.py research_runs/<run_id>

Read-only: this script only inspects artifacts from the supplied run.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd


_NUM_REPLACEMENTS = (
    (r"np\.float64\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\)", r"\1"),
    (r"np\.float32\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\)", r"\1"),
    (r"np\.int64\((-?\d+)\)", r"\1"),
    (r"np\.int32\((-?\d+)\)", r"\1"),
)


def _parse_repr(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, int, float, bool)) or value is None:
        return value
    text = str(value)
    for pattern, repl in _NUM_REPLACEMENTS:
        text = re.sub(pattern, repl, text)
    text = text.replace("nan", "None").replace("NaN", "None")
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return {}


def _load_annotations(run_dir: Path) -> dict[int, dict[str, Any]]:
    p = run_dir / "benchmark" / "window_annotations.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return {}
    return {
        int(row["window_id"]): row
        for row in data
        if isinstance(row, dict) and "window_id" in row
    }


def _cf_value(obj: Any, key: str) -> float | bool | None:
    if not isinstance(obj, dict):
        return None
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def main(run_dir: str) -> None:
    R = Path(run_dir)
    decisions_path = R / "agentic" / "agentic_decisions.csv"
    summary_path = R / "agentic" / "agentic_summary.json"
    if not decisions_path.exists() or not summary_path.exists():
        raise SystemExit(f"Missing agentic artifacts under {R}")

    df = pd.read_csv(decisions_path)
    annotations = _load_annotations(R)

    d = df["decision"].apply(_parse_repr)
    df["action"] = d.apply(lambda x: x.get("action") if isinstance(x, dict) else None)
    df["confidence"] = d.apply(lambda x: x.get("confidence") if isinstance(x, dict) else None)

    if "target_requested" not in df.columns:
        df["target_requested"] = d.apply(
            lambda x: bool((x.get("targets") or [])) if isinstance(x, dict) else False
        )
    if "target_grounded" not in df.columns:
        df["target_grounded"] = None

    # Use the benchmark annotation artifact as the authoritative family label.
    def family_for_window(window_id: int, label: int) -> str:
        ann = annotations.get(int(window_id), {})
        types = ann.get("anomaly_types") or []
        if int(label) == 0:
            return "clean"
        return str(types[0]) if types else "unknown"

    df["family"] = [
        family_for_window(int(w), int(l))
        for w, l in zip(df["window_id"], df["label"])
    ]

    if "counterfactual" in df.columns:
        cf = df["counterfactual"].apply(_parse_repr)
        df["cf_evaluated"] = cf.apply(lambda x: bool(x) if isinstance(x, dict) else False)
        for key in ("accepted", "baseline_score", "counterfactual_score", "reduction_pct"):
            df[key] = cf.apply(lambda x, k=key: _cf_value(x, k))
    else:
        df["cf_evaluated"] = False
        for key in ("accepted", "baseline_score", "counterfactual_score", "reduction_pct"):
            df[key] = None

    cols = [
        "window_id", "family", "label", "risk_level", "action", "confidence",
        "target_requested", "target_grounded", "cf_evaluated", "accepted",
        "baseline_score", "counterfactual_score", "reduction_pct",
    ]
    print(df[cols].to_string(index=False))

    print("\n== action by label (1 = injected, 0 = clean)")
    print(pd.crosstab(df["label"], df["action"]))

    print("\n== positive-window coverage by family")
    print(df[df["label"] == 1]["family"].value_counts().to_string())

    requested = df[df["target_requested"] == True]  # noqa: E712
    print(f"\n== target grounding: {len(requested)} decisions requested targets")
    if len(requested):
        print(
            "grounded_rate=",
            float(requested["target_grounded"].fillna(False).mean()),
        )

    clean = df[df["label"] == 0]
    anomalous = df[df["label"] == 1]
    print("\n== intervention rates")
    if len(clean):
        print("clean:", float((clean["action"] != "NO_ACTION").mean()))
    if len(anomalous):
        print("anomalous:", float((anomalous["action"] != "NO_ACTION").mean()))

    ev = df[df["cf_evaluated"] == True].copy()  # noqa: E712
    print(f"\n== counterfactual: evaluated {len(ev)} of {len(df)} decisions")
    if len(ev):
        g = ev.groupby("label").agg(
            n=("window_id", "count"),
            accepted_rate=("accepted", "mean"),
            mean_reduction_pct=("reduction_pct", "mean"),
            median_reduction_pct=("reduction_pct", "median"),
            harm_rate=("reduction_pct", lambda s: float((s < 0).mean())),
        )
        print(g.to_string())

        print("\n== by action")
        print(
            ev.groupby("action").agg(
                n=("window_id", "count"),
                accepted_rate=("accepted", "mean"),
                mean_reduction_pct=("reduction_pct", "mean"),
                median_reduction_pct=("reduction_pct", "median"),
                harm_rate=("reduction_pct", lambda s: float((s < 0).mean())),
            ).to_string()
        )

        print("\n== by anomaly family (positive windows only)")
        fam = ev[ev["label"] == 1]
        if len(fam):
            print(
                fam.groupby("family").agg(
                    n=("window_id", "count"),
                    accepted_rate=("accepted", "mean"),
                    mean_reduction_pct=("reduction_pct", "mean"),
                    median_reduction_pct=("reduction_pct", "median"),
                    harm_rate=("reduction_pct", lambda s: float((s < 0).mean())),
                ).to_string()
            )

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_keys = (
        "sample_size",
        "sample_positive_count",
        "sample_negative_count",
        "lm_success_rate",
        "fallback_rate",
        "target_grounding_rate_requested",
        "target_requested_count",
        "no_action_rate_clean",
        "intervention_rate_clean",
        "intervention_rate_anomalous",
        "counterfactual_check",
    )
    print("\n== summary:")
    print({k: s[k] for k in summary_keys if k in s})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
