"""
Detector Diagnostic — Batch 2
"""

from __future__ import annotations

import logging
import statistics
import sys
import time

import yaml

from app.pipeline import Pipeline


logging.basicConfig(level=logging.WARNING,
                    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
logger = logging.getLogger("diagnose")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def percentile(values: list[float], p: float) -> float:
    if not values: return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k); c = min(f + 1, len(s) - 1)
    if f == c: return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize(name: str, values: list[float]) -> dict:
    if not values: return {"detector": name, "n": 0}
    return {
        "detector": name, "n": len(values),
        "mean": round(statistics.fmean(values), 4),
        "std": round(statistics.pstdev(values), 4),
        "min": round(min(values), 4),
        "p25": round(percentile(values, 25), 4),
        "p50": round(percentile(values, 50), 4),
        "p75": round(percentile(values, 75), 4),
        "p90": round(percentile(values, 90), 4),
        "p95": round(percentile(values, 95), 4),
        "p99": round(percentile(values, 99), 4),
        "max": round(max(values), 4),
    }


def main() -> int:
    cfg = load_config()

    print("=" * 90)
    print("DETECTOR SCORE DISTRIBUTION DIAGNOSTIC — Batch 2 (post-fixes)")
    print("=" * 90)
    print(f"Dataset         : {cfg['dataset']['name']}")
    print(f"Mode            : {cfg['dataset'].get('mode', 'full')}")
    if cfg['dataset'].get('mode') == 'sample':
        print(f"Sample size     : {cfg['dataset']['sample']['max_events']} events")
    print(f"Warm-up         : {cfg['anomaly'].get('min_history_windows', 22)} windows")
    print(f"Rolling window  : {cfg['features'].get('rolling_window', 20)}")
    print(f"Window (min)    : {cfg['stream']['window_minutes']}")
    print(f"Betweenness     : {cfg['sna']['metrics'].get('compute_betweenness', True)}")
    print(f"IF enabled      : {cfg['anomaly']['detectors']['isolation_forest'].get('enabled', True)}")
    print(f"CF enabled for  : {cfg['mitigation'].get('cf_enabled_for_risks', [])}")
    print("=" * 90)
    print()

    pipeline = Pipeline(cfg, persist=False)

    z_scores, ewma_scores, if_scores, fused_scores = [], [], [], []
    warmup_windows = 0
    total_windows = 0
    first_online_window = None
    first_online_row = None
    run_t0 = time.perf_counter()

    print("[diagnostic] Running...", flush=True)
    for result in pipeline.run(max_windows=None):
        total_windows += 1
        ae = result.anomaly_event
        phase = (ae.details or {}).get("phase", "unknown")

        # progress
        print(
            f"[diagnostic] w={result.window_id:03d} "
            f"phase={phase:6s} "
            f"score={ae.score:.4f} "
            f"risk={result.risk.risk_level:8s} "
            f"action={result.mitigation.action:32s} "
            f"cf={'yes' if result.mitigation.cf_evaluated else 'no ':3s} "
            f"elapsed={time.perf_counter()-run_t0:6.1f}s",
            flush=True,
        )

        if phase == "warmup":
            warmup_windows += 1
            continue

        pd = (ae.details or {}).get("per_detector", {})
        if "zscore" in pd and pd["zscore"].get("ready"):
            z_scores.append(float(pd["zscore"]["score"]))
        if "ewma" in pd and pd["ewma"].get("ready"):
            ewma_scores.append(float(pd["ewma"]["score"]))
        if "isolation_forest" in pd and pd["isolation_forest"].get("ready"):
            if_scores.append(float(pd["isolation_forest"]["score"]))
        fused_scores.append(float(ae.score))

        if first_online_window is None:
            first_online_window = result.window_id
            mt = result.mitigation
            first_online_row = {
                "window_id": result.window_id,
                "zscore": pd.get("zscore", {}).get("score"),
                "ewma": pd.get("ewma", {}).get("score"),
                "isolation_forest": pd.get("isolation_forest", {}).get("score"),
                "fused": ae.score,
                "risk": result.risk.risk_level,
                "risk_score": result.risk.risk_score,
                "action": mt.action,
                "baseline": mt.baseline_score,
                "counterfactual": mt.counterfactual_score,
                "reduction": mt.reduction,
                "reduction_pct": mt.reduction_pct,
                "cf_evaluated": mt.cf_evaluated,
                "accepted": mt.accepted,
            }

    perf = pipeline.perf_report()

    print()
    print("-" * 90)
    print("PERFORMANCE REPORT")
    print("-" * 90)
    print(f"Total events                : {cfg['dataset']['sample']['max_events']}")
    print(f"Total windows               : {perf['n_windows']}")
    print(f"Warm-up windows             : {perf['n_warmup_windows']}")
    print(f"Online windows              : {perf['n_online_windows']}")
    print(f"NO_ACTION windows           : {perf['n_no_action_windows']}")
    print(f"CF evaluations              : {perf['n_cf_evaluations']}")
    print(f"SNA computations            : {perf['n_sna_computations']}")
    print(f"Risk low/med/high/crit      : {perf['n_low_risk']}/{perf['n_medium_risk']}/{perf['n_high_risk']}/{perf['n_critical_risk']}")
    print(f"Total runtime (s)           : {perf['total_runtime_s']:.1f}")
    if perf['n_windows']:
        print(f"Avg runtime / window (s)    : {perf['total_runtime_s']/perf['n_windows']:.2f}")
    print("-" * 90)

    if first_online_row:
        print()
        print("FIRST ONLINE WINDOW BREAKDOWN")
        print("-" * 90)
        for k, v in first_online_row.items():
            if isinstance(v, float):
                print(f"  {k:22s} : {v:.6f}")
            else:
                print(f"  {k:22s} : {v}")
        print("-" * 90)

    print()
    print("DETECTOR SCORE DISTRIBUTIONS (online windows only)")
    print("-" * 90)
    rows = [
        summarize("zscore", z_scores),
        summarize("ewma", ewma_scores),
        summarize("isolation_forest", if_scores),
        summarize("fused", fused_scores),
    ]
    headers = ["detector","n","mean","std","min","p25","p50","p75","p90","p95","p99","max"]
    print("  ".join(f"{h:>15s}" for h in headers))
    for r in rows:
        cells = []
        for h in headers:
            val = r.get(h, "")
            cells.append(f"{val:>15.4f}" if isinstance(val, float) else f"{val!s:>15s}")
        print("  ".join(cells))

    print()
    print("=" * 90)
    print("Checks:")
    print(f"  Warm-up = 22            : {'✅' if perf['n_warmup_windows'] == 22 else '❌ got ' + str(perf['n_warmup_windows'])}")
    print(f"  IF disabled             : {'✅' if 'isolation_forest' in pipeline.anomaly_engine._disabled_names else '❌'}")
    print(f"  CF skipped for NO_ACTION: {'✅' if perf['n_cf_evaluations'] < perf['n_windows'] else '❌'}")
    print(f"  Runtime reduced         : compare with 4918.88s previously")
    print("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())