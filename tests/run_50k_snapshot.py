#!/usr/bin/env python
"""
Post-fix 50K regression — run one snapshot.

Invoke as:
    python -m tests.run_50k_snapshot POST_FIX_RUN_A
    python -m tests.run_50k_snapshot POST_FIX_RUN_B

Writes: experiments/post_fix_50k/<run_label>.json

READ-ONLY with respect to source. Uses persist=False so the main SQLite
database is not touched by this regression. Uses the current settings.yaml.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from app.pipeline import Pipeline


OUT_DIR = Path("experiments/post_fix_50k")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_config(path: str = "app/config/settings.yaml") -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python -m tests.run_50k_snapshot <run_label>")
        sys.exit(2)
    label = sys.argv[1]
    out_path = OUT_DIR / f"{label}.json"

    cfg = _load_config()

    # Hard assertions on the config so we cannot accidentally run with the
    # wrong sample size or mode.
    assert cfg["dataset"]["mode"] == "sample"
    assert cfg["dataset"]["sample"]["max_events"] == 50000, (
        f"expected 50000 events, got {cfg['dataset']['sample']['max_events']}"
    )
    assert cfg["dataset"]["sample"]["strategy"] == "chronological_head"

    # persist=False → do not write to the production SQLite DB
    pipeline = Pipeline(cfg, persist=False)

    t0 = time.perf_counter()
    windows: list[dict] = []

    for result in pipeline.run(max_windows=None):
        sna = result.sna
        ae = result.anomaly_event
        rk = result.risk
        mt = result.mitigation
        snap = result.snapshot

        windows.append({
            "window_id":  int(result.window_id),
            "start_time": snap.start_time.isoformat() if snap.start_time else None,
            "end_time":   snap.end_time.isoformat()   if snap.end_time   else None,
            "event_count": int(getattr(snap, "event_count", 0) or 0),

            # ---- network / SNA ----
            "nodes":     int(sna.network.num_nodes),
            "edges":     int(sna.network.num_edges),
            "density":   float(sna.network.density),
            "avg_degree": float(sna.network.avg_degree),
            "clustering": float(sna.network.avg_clustering),
            "modularity": float(sna.communities.modularity),
            "num_communities": int(sna.communities.num_communities),

            # ---- anomaly / detector ----
            "anomaly_score": float(ae.score),
            "anomaly_level": str(ae.level),
            "anomaly_sources": list(ae.sources),
            "anomaly_details": ae.details,   # includes per_detector if present

            # ---- risk ----
            "risk_score":  float(rk.risk_score),
            "risk_level":  str(rk.risk_level),
            "risk_persistence": int(rk.persistence),
            "risk_n_sources":   int(rk.n_sources),
            "risk_factors":     dict(rk.factors),

            # ---- mitigation ----
            "action":        str(mt.action),
            "cf_evaluated":  bool(mt.cf_evaluated),
            "accepted":      bool(mt.accepted),
            "baseline_score":       None if mt.baseline_score is None else float(mt.baseline_score),
            "counterfactual_score": None if mt.counterfactual_score is None else float(mt.counterfactual_score),
            "reduction":            None if mt.reduction is None else float(mt.reduction),
            "reduction_pct":        None if mt.reduction_pct is None else float(mt.reduction_pct),
            "intervention_cost":    float(mt.intervention_cost),
            "mitigation_score":     None if mt.mitigation_score is None else float(mt.mitigation_score),
            "modifications":        dict(mt.modifications or {}),
            "source":               str(mt.source),
        })

    runtime = time.perf_counter() - t0

    snapshot = {
        "label": label,
        "config": {
            "mode": cfg["dataset"]["mode"],
            "max_events": cfg["dataset"]["sample"]["max_events"],
            "strategy": cfg["dataset"]["sample"]["strategy"],
            "window_minutes": cfg["stream"]["window_minutes"],
        },
        "runtime_seconds": runtime,
        "n_windows": len(windows),
        "windows": windows,
    }

    out_path.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
    print(f"[{label}] wrote {out_path}")
    print(f"[{label}] windows = {len(windows)}  runtime = {runtime:.2f}s")


if __name__ == "__main__":
    main()