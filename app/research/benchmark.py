"""Controlled anomaly benchmark with balanced validation/test anomaly families."""
from __future__ import annotations

from typing import Any

from experiments.injector import Injector, InjectionSpec
from app.research.representation import RepresentationBuilder, RepresentationResult
from app.research.benchmark_plan import build_benchmark_plan, estimate_window_count



def _relocate_realistic_targets_to_observed_windows(events, builder, plan):
    """Move opt-in realistic injections only to baseline-populated valid windows.

    Placement uses timestamps, source-window counts, historical node availability,
    temporal spans, partition bounds, guards and the protocol's min-separation.
    It does not use detector scores, predictions, labels or results to choose targets.
    """
    from collections import Counter, defaultdict
    from datetime import timezone
    import math

    if not events:
        raise ValueError("Realistic injection placement requires observed baseline events")
    stream_cfg = dict(builder.config.get("stream", {}) or {})
    width = max(1, int(stream_cfg.get("window_minutes", 15)) * 60)
    ordered = sorted(events, key=lambda e: (e.timestamp.timestamp(), str(getattr(e, "event_id", ""))))
    first_ts = ordered[0].timestamp
    if first_ts.tzinfo is None:
        first_ts = first_ts.replace(tzinfo=timezone.utc)
    anchor_epoch = (int(first_ts.timestamp()) // width) * width
    counts = Counter()
    nodes_by_window = defaultdict(set)
    n_windows = int(plan.get("n_windows", 0))
    for event in ordered:
        ts = event.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        wid = int((int(ts.timestamp()) - anchor_epoch) // width)
        if 0 <= wid < n_windows:
            counts[wid] += 1
            nodes_by_window[wid].add(str(getattr(event, "source_node", "")))
            nodes_by_window[wid].add(str(getattr(event, "target_node", "")))
    # Injectors need a nonempty source in every active window and enough past
    # context to avoid their warm-up guard. Never manufacture baseline events.
    warmup = max(0, int(builder.config.get("anomaly", {}).get("min_history_windows", 22)))
    guard = max(0, int(plan.get("guard_windows", 0)))
    bounds = plan.get("partition_bounds", {}) or {}
    separation = plan.get("min_injection_separation_windows_by_partition", {}) or {}
    prefix_nodes = [set() for _ in range(n_windows + 1)]
    for wid in range(n_windows):
        prefix_nodes[wid + 1] = prefix_nodes[wid] | nodes_by_window.get(wid, set())
    original_targets = {}
    family_to_span = {}
    all_rows = [dict(r) for r in (plan.get("all_injections", []) or [])]
    if not all_rows:
        plan["realistic_target_placement_audit"] = {"status": "no_injections", "events_per_window": dict(counts)}
        return plan
    chosen_targets = {}
    audit_partitions = {}
    for partition in ("validation", "test"):
        rows = sorted([r for r in all_rows if str(r.get("partition")) == partition], key=lambda r: int(r["target_window"]))
        if not rows:
            audit_partitions[partition] = {"status": "no_injections", "records": []}
            continue
        part = bounds.get(partition, {})
        pstart, pend = int(part.get("start", 0)), int(part.get("end", -1))
        sep = max(1, int(separation.get(partition, 1)))
        candidate_map = {}
        original_map = {}
        for row_idx, row in enumerate(rows):
            orig = int(row["target_window"])
            span = max(1, int(row.get("effective_duration_windows", row.get("duration_windows", 1))))
            lo = max(pstart + guard, warmup + 2)
            hi = min(pend - guard - span + 1, n_windows - span)
            candidates = []
            if hi >= lo:
                for target in range(lo, hi + 1):
                    if target + span > n_windows:
                        continue
                    if any(int(counts.get(w, 0)) <= 0 for w in range(target, target + span)):
                        continue
                    if len({n for n in prefix_nodes[target] if n != ""}) < 2:
                        continue
                    candidates.append(target)
            key = (partition, str(row["anomaly_type"]), int(row["seed"]))
            if not candidates:
                raise ValueError(
                    f"Cannot place realistic injection {key}: no populated baseline window-span candidates "
                    f"inside partition [{pstart}, {pend}] with guard={guard}, warmup={warmup}, span={span}. "
                    "Do not fabricate baseline data; increase available source duration or reduce the dev protocol load."
                )
            candidate_map[row_idx] = candidates
            original_map[row_idx] = orig
            original_targets[key] = orig
            family_to_span[key] = span
        # Dynamic programming finds the minimum total displacement assignment while
        # keeping injection target windows in chronological order and separated.
        dp = {}
        parents = {}
        first = rows[0]
        for cand in candidate_map[0]:
            dp[(0, cand)] = abs(cand - original_map[0])
            parents[(0, cand)] = None
        for i in range(1, len(rows)):
            prior_candidates = candidate_map[i - 1]
            current_candidates = candidate_map[i]
            for cand in current_candidates:
                valid = [(dp[(i - 1, prev)], prev) for prev in prior_candidates
                         if (i - 1, prev) in dp and prev + sep <= cand]
                if valid:
                    best_cost, best_prev = min(valid, key=lambda item: (item[0], item[1]))
                    dp[(i, cand)] = best_cost + abs(cand - original_map[i])
                    parents[(i, cand)] = best_prev
        finals = [(cost, cand) for (i, cand), cost in dp.items() if i == len(rows) - 1]
        if not finals:
            raise ValueError(
                f"Cannot safely place all realistic injections in {partition}: baseline-populated windows "
                f"cannot satisfy min_separation={sep} while preserving partition guards. Use fewer families per run or a longer dataset."
            )
        _, target = min(finals, key=lambda item: (item[0], item[1]))
        for i in range(len(rows) - 1, -1, -1):
            row = rows[i]
            key = (partition, str(row["anomaly_type"]), int(row["seed"]))
            chosen_targets[key] = int(target)
            if i > 0:
                target = parents[(i, target)]
        partition_records = []
        for row in rows:
            key = (partition, str(row["anomaly_type"]), int(row["seed"]))
            old = int(row["target_window"])
            new = chosen_targets[key]
            span = family_to_span[key]
            partition_records.append({
                "partition": partition, "family": key[1], "seed": key[2],
                "planned_target_window": old, "realized_target_window": new,
                "target_moved": old != new, "effective_span_windows": span,
                "baseline_event_counts_by_span": [int(counts.get(w, 0)) for w in range(new, new + span)],
            })
        audit_partitions[partition] = {
            "status": "targets_relocated_to_observed_baseline_windows",
            "min_separation": sep,
            "eligible_candidate_counts": {str(rows[i]["anomaly_type"]): len(candidate_map[i]) for i in range(len(rows))},
            "records": partition_records,
        }
    # Update all redundant plan views by stable partition/family/seed key.
    def update_rows(rows):
        out = []
        for source in rows:
            row = dict(source)
            key = (str(row.get("partition")), str(row.get("anomaly_type")), int(row.get("seed", 0)))
            if key in chosen_targets:
                row["target_window"] = int(chosen_targets[key])
                row["target_placement"] = "baseline_populated_window_minimum_displacement_no_score_leakage"
            out.append(row)
        return out
    plan["all_injections"] = update_rows(plan.get("all_injections", []))
    plan["validation"] = update_rows(plan.get("validation", []))
    plan["test"] = update_rows(plan.get("test", []))
    plan["realistic_target_placement_audit"] = {
        "status": "complete", "source_event_count": len(events),
        "nonempty_baseline_windows_in_plan": int(sum(counts.get(w, 0) > 0 for w in range(n_windows))),
        "empty_baseline_windows_in_plan": int(sum(counts.get(w, 0) == 0 for w in range(n_windows))),
        "total_targets_moved": int(sum(v != original_targets[k] for k, v in chosen_targets.items())),
        "targets_selected_using_detector_output": False,
        "family_label_semantics": "synthetic injected anomalies; not native social abuse labels",
        "partitions": audit_partitions,
    }
    return plan


class AnomalyBenchmark:
    def __init__(self, config: dict):
        self.config = config or {}

    def run(
        self,
        builder: RepresentationBuilder,
        max_windows: int | None = None,
    ) -> tuple[RepresentationResult, list[dict], list[int], list[dict], dict[str, Any]]:
        events = builder.load_events()
        estimated_windows = estimate_window_count(
            events,
            builder.config.get("stream", {}),
            max_windows,
        )
        if estimated_windows <= 0:
            raise ValueError("Unable to estimate a positive benchmark window count")

        plan = build_benchmark_plan(self.config, n_windows=estimated_windows)
        backend_for_placement = str(self.config.get("injector_backend", "legacy")).lower()
        if backend_for_placement in {"realistic_temporal_v3", "realistic", "v3"}:
            _relocate_realistic_targets_to_observed_windows(events, builder, plan)
        specs = [
            InjectionSpec(
                anomaly_type=item["anomaly_type"],
                target_window=int(item["target_window"]),
                severity=item["severity"],
                duration_windows=int(item.get("duration_windows", 1)),
                persist_windows=int(item.get("persist_windows", 0)),
                n_nodes=int(item.get("n_nodes", 0)),
                mode=item.get("mode"),
                preserve_volume=bool(item.get("preserve_volume", False)),
                seed=int(item["seed"]),
            )
            for item in plan["all_injections"]
        ]
        partition_by_family_and_seed = {
            (r["anomaly_type"], int(r["seed"])): r["partition"]
            for r in plan["all_injections"]
        }
        planned_effective_span = {
            (r["anomaly_type"], int(r["seed"])): int(
                r["effective_duration_windows"]
            )
            for r in plan["all_injections"]
        }

        backend = str(self.config.get("injector_backend", "legacy")).lower()
        injector_cls = Injector
        if backend in {"realistic_temporal_v3", "realistic", "v3"}:
            try:
                from experiments.realistic_injector import RealisticTemporalInjector
            except Exception as exc:
                raise RuntimeError(
                    "benchmark.injector_backend=realistic_temporal_v3 requires "
                    "experiments.realistic_injector.RealisticTemporalInjector"
                ) from exc
            injector_cls = RealisticTemporalInjector
        elif backend not in {"legacy", "v1", "classic"}:
            raise ValueError(f"Unknown benchmark.injector_backend: {backend}")
        injector = injector_cls(
            window_minutes=int(builder.config.get("stream", {}).get("window_minutes", 15)),
            warmup_windows=int(builder.config.get("anomaly", {}).get("min_history_windows", 22)),
            seed=int(self.config.get("_seed_override", self.config.get("seed", 42))),
            volume_preservation_tolerance=float(self.config.get("volume_preservation_tolerance", 0.05)),
        )
        injected_events, records = injector.inject(events, specs)
        rep = builder.run_from_events(
            injected_events,
            max_windows=max_windows,
            dataset_stats=builder.adapter.stats(),
        )
        records_dict = [injector.record_to_dict(r) if hasattr(injector, "record_to_dict") else r.to_dict() for r in records]
        for record in records_dict:
            key = (record["anomaly_type"], int(record["seed"]))
            record["partition"] = partition_by_family_and_seed.get(key, "unknown")
            expected_span = planned_effective_span.get(key)
            actual_span = int(record["end_window"]) - int(record["start_window"]) + 1
            record["planned_effective_duration_windows"] = expected_span
            record["actual_duration_span_windows"] = actual_span
            if expected_span is not None and actual_span != expected_span:
                raise ValueError(
                    f"Injector span mismatch for {record['anomaly_type']} seed={record['seed']}: "
                    f"planned={expected_span}, actual={actual_span}"
                )

        tolerance = int(self.config.get("tolerance", 2))
        annotations = [
            {
                "window_id": i,
                "positive": 0,
                "anomaly_types": [],
                "injection_ids": [],
                "partitions": [],
            }
            for i in range(len(rep.feature_vectors))
        ]
        for rec in records_dict:
            start = max(0, int(rec["start_window"]) - tolerance)
            end = min(len(annotations) - 1, int(rec["end_window"]) + tolerance)
            for i in range(start, end + 1):
                annotations[i]["positive"] = 1
                annotations[i]["anomaly_types"].append(str(rec["anomaly_type"]))
                annotations[i]["injection_ids"].append(str(rec["injection_id"]))
                annotations[i]["partitions"].append(str(rec["partition"]))

        # Recovery metadata is separate from the injection/tolerance labels. It
        # preserves the operational label (clean unless an injection is active)
        # while exposing windows whose feature/model context may still reflect a
        # recent injected episode.
        from app.research.temporal_protocol import temporal_support, annotate_recovery_windows
        support = temporal_support(builder.config)
        forward_support = int(support["max_forward_support_after_injection"])
        recovery_rows = annotate_recovery_windows(
            annotations,
            records_dict,
            tolerance=tolerance,
            forward_support=forward_support,
        )
        plan["temporal_support"] = support
        plan["recovery_window_count"] = len({int(r["window_id"]) for r in recovery_rows})
        plan["recovery_horizon_after_injection_windows"] = forward_support
        labels = [int(a["positive"]) for a in annotations]
        return rep, records_dict, labels, annotations, plan
