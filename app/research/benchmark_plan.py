"""Dataset/run-length-aware benchmark planning.

The protocol guarantees that every configured anomaly family appears in both
chronological validation and final-test partitions, while keeping injected
windows away from train/test boundaries and keeping validation/test seeds
independent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from app.streaming.replay_engine import ReplayEngine


@dataclass(frozen=True)
class BenchmarkInjection:
    partition: str
    anomaly_type: str
    target_window: int
    severity: str
    duration_windows: int
    effective_duration_windows: int
    seed: int
    mode: str | None = None
    preserve_volume: bool = False
    ramp_windows: int = 0
    persist_windows: int = 0
    n_nodes: int = 0

    def to_dict(self) -> dict[str, Any]:
        out = {
            "partition": self.partition,
            "anomaly_type": self.anomaly_type,
            "target_window": self.target_window,
            "severity": self.severity,
            "duration_windows": self.duration_windows,
            "effective_duration_windows": self.effective_duration_windows,
            "seed": self.seed,
            "preserve_volume": self.preserve_volume,
            "ramp_windows": self.ramp_windows,
            "persist_windows": self.persist_windows,
            "n_nodes": self.n_nodes,
        }
        if self.mode is not None:
            out["mode"] = self.mode
        return out


def chronological_partition_bounds(
    n_windows: int,
    train_fraction: float,
    validation_fraction: float,
) -> dict[str, tuple[int, int]]:
    if n_windows <= 0:
        raise ValueError("n_windows must be positive")
    n_train = int(n_windows * train_fraction)
    n_val = int(n_windows * validation_fraction)
    if n_train < 1 or n_val < 1 or n_windows - n_train - n_val < 1:
        raise ValueError("Split fractions produce an empty partition")
    return {
        "train": (0, n_train - 1),
        "validation": (n_train, n_train + n_val - 1),
        "test": (n_train + n_val, n_windows - 1),
    }


def estimate_window_count(events: list[Any], stream_cfg: dict, max_windows: int | None) -> int:
    """Estimate ReplayEngine's emitted window count without running SNA.

    ReplayEngine emits every aligned window between the first and last eligible
    event, including empty windows. This mirrors that alignment logic so the
    benchmark can place injections without an extra expensive SNA pass.
    """
    if not events:
        return 0
    replay = ReplayEngine(stream_cfg)
    first_ts = events[0].timestamp
    last_ts = events[-1].timestamp
    if replay.start_time is not None:
        first_ts = max(first_ts, replay.start_time)
    if replay.end_time is not None:
        last_ts = min(last_ts, replay.end_time)
    if last_ts < first_ts:
        return 0
    first_aligned = replay._align_to_window(first_ts)
    last_aligned = replay._align_to_window(last_ts)
    n = int((last_aligned - first_aligned).total_seconds() // replay.window_seconds) + 1
    if max_windows is not None:
        n = min(n, int(max_windows))
    return max(0, n)


def _evenly_spaced_targets(
    start: int,
    end: int,
    count: int,
    guard_windows: int,
    max_duration: int,
    *,
    min_separation: int | None = None,
) -> list[int]:
    low = start + guard_windows
    high = end - guard_windows - max_duration + 1
    if high < low:
        raise ValueError(
            f"Partition [{start}, {end}] is too short for {count} injections "
            f"with guard={guard_windows} and max_duration={max_duration}"
        )
    raw = np.linspace(low, high, count)
    targets: list[int] = []
    for value in raw:
        target = int(round(float(value)))
        if targets and target <= targets[-1]:
            target = targets[-1] + 1
        if target > high:
            target = high
        targets.append(target)
    if len(set(targets)) != count:
        raise ValueError("Unable to create unique anomaly target windows")
    if min_separation is not None and any(
        (b - a) < int(min_separation) for a, b in zip(targets, targets[1:])
    ):
        raise ValueError(
            f"Fixed target placement cannot satisfy minimum separation={min_separation}; "
            "enable randomize_target_windows or enlarge the partition"
        )
    return targets



def _randomized_spaced_targets(
    start: int,
    end: int,
    count: int,
    guard_windows: int,
    max_duration: int,
    seed: int,
    *,
    min_separation: int | None = None,
) -> list[int]:
    """Pick reproducible targets, keeping split-edge and episode spacing separate.

    The guard is a boundary embargo around the partition; it must not also be
    imposed between every injection inside the same validation/test partition.
    For the temporal-guard v2 protocol, callers set min_separation to duration
    plus label tolerance, while recovery overlap is measured explicitly.
    ``None`` preserves v1 placement semantics.
    """
    low = start + guard_windows
    high = end - guard_windows - max_duration + 1
    if high < low:
        raise ValueError(
            f"Partition [{start}, {end}] is too short for {count} randomized injections "
            f"with guard={guard_windows} and max_duration={max_duration}"
        )
    if min_separation is None:
        min_separation = guard_windows + max_duration
    min_separation = max(1, int(min_separation))
    candidates = np.arange(low, high + 1, dtype=int)
    if count > len(candidates):
        raise ValueError("More anomaly families than eligible target windows")
    # Construct a valid placement instead of rejection-sampling. Rejection
    # sampling becomes effectively impossible when a long history guard leaves
    # only a small amount of slack between six family-balanced injections.
    slack = int(high - low - (count - 1) * min_separation)
    if slack < 0:
        raise ValueError(
            "Unable to create randomized targets with the required guard spacing; "
            "increase the partition length or reduce the number/duration of injections"
        )
    rng = np.random.default_rng(int(seed))
    offsets = np.sort(rng.integers(0, slack + 1, size=count))
    proposed = [int(low + offsets[i] + i * min_separation) for i in range(count)]
    if any(x > high for x in proposed) or any(
        (b - a) < min_separation for a, b in zip(proposed, proposed[1:])
    ):
        raise RuntimeError("internal randomized target placement invariant failed")
    return proposed

def _seed_list(
    protocol_cfg: dict, partition: str, namespace_seed: int, count: int,
    *, family_indices: list[int] | None = None, total_family_count: int | None = None,
) -> list[int]:
    explicit = protocol_cfg.get(f"{partition}_seeds")
    if explicit is not None:
        seeds = [int(s) for s in explicit]
        if len(seeds) == count:
            selected = seeds
        elif family_indices is not None and total_family_count == len(seeds):
            selected = [seeds[i] for i in family_indices]
        else:
            raise ValueError(
                f"{partition}_seeds must contain either {count} selected values "
                f"or {total_family_count or count} values aligned to the family list"
            )
        base_namespace = int(protocol_cfg.get("primary_seed_namespace", 42))
        if namespace_seed == base_namespace:
            return selected
        offset = (namespace_seed - base_namespace) * 100_003
        return [s + offset for s in selected]

    base = int(protocol_cfg.get(f"{partition}_seed_base", 101 if partition == "validation" else 1001))
    stride = int(protocol_cfg.get("seed_stride", 100))
    indexes = family_indices if family_indices is not None else list(range(count))
    return [base + i * stride + namespace_seed * 100_003 for i in indexes]


def _effective_duration_windows(template: dict[str, Any]) -> int:
    """Return the actual temporal span produced by the existing injector.

    Most anomaly families use duration_windows directly. TEMPORAL_DRIFT is
    different: the frozen injector derives its span from ramp_windows +
    persist_windows from the severity profile. The research planner must use
    that effective span for target placement and audit metadata.
    """
    anomaly_type = str(template.get("anomaly_type"))
    if anomaly_type == "TEMPORAL_DRIFT":
        ramp = int(template.get("ramp_windows", 0))
        persist = int(template.get("persist_windows", 0))
        if ramp < 1 or persist < 0:
            raise ValueError(
                "TEMPORAL_DRIFT requires ramp_windows >= 1 and persist_windows >= 0"
            )
        return ramp + persist
    return int(template.get("duration_windows", 1))


def temporal_support_required_for_recovery(max_duration: int, tolerance: int, guard: int) -> bool:
    """Return whether the configured split guard extends beyond episode labels.

    This is a metadata flag, not a proof that two specific recovery spans
    overlap; exact recovery annotations are calculated after injection.
    """
    return int(guard) > int(max_duration) + int(tolerance)


def build_benchmark_plan(
    config: dict,
    *,
    n_windows: int,
) -> dict[str, Any]:
    # AnomalyBenchmark passes the benchmark subsection directly, while some
    # tests/callers pass the full research config. Support both shapes.
    if "benchmark" in config:
        benchmark_cfg = config.get("benchmark", {}) or {}
    else:
        benchmark_cfg = config or {}
    protocol = benchmark_cfg.get("protocol", {}) or {}
    supported_protocols = {"balanced_all_types_v1", "balanced_all_types_temporal_guard_v2", "balanced_recovery_isolated_family_v3"}
    if str(protocol.get("name", "balanced_all_types_v1")) not in supported_protocols:
        raise ValueError(f"Unsupported benchmark protocol: {protocol.get('name')}")

    train_fraction = float(benchmark_cfg.get("train_fraction", 0.60))
    validation_fraction = float(benchmark_cfg.get("validation_fraction", 0.20))
    bounds = chronological_partition_bounds(n_windows, train_fraction, validation_fraction)

    templates = benchmark_cfg.get("injection_templates") or benchmark_cfg.get("injections") or []
    if not templates:
        raise ValueError("Benchmark requires injection_templates")

    # One template per anomaly family. Duplicated families are rejected because
    # validation/test balance is defined at the family level.
    families: list[str] = []
    clean_templates: list[dict[str, Any]] = []
    for raw in templates:
        item = dict(raw)
        anomaly_type = str(item["anomaly_type"])
        if anomaly_type in families:
            raise ValueError(f"Duplicate anomaly family in templates: {anomaly_type}")
        families.append(anomaly_type)
        item.pop("target_window", None)
        item.pop("seed", None)
        clean_templates.append(item)

    expected_families = protocol.get("anomaly_families")
    if expected_families:
        expected = [str(x) for x in expected_families]
        if set(expected) != set(families):
            raise ValueError("Configured anomaly_families must match injection_templates exactly")
        clean_templates = sorted(clean_templates, key=lambda x: expected.index(str(x["anomaly_type"])))

    guard = int(protocol.get("guard_windows", max(5, int(benchmark_cfg.get("tolerance", 2)) + 3)))
    max_duration = max(_effective_duration_windows(t) for t in clean_templates)
    namespace_seed = int(benchmark_cfg.get("_seed_override", benchmark_cfg.get("seed", 42)))

    plan: list[BenchmarkInjection] = []
    partition_records: dict[str, list[dict[str, Any]]] = {}
    randomize_targets = bool(protocol.get("randomize_target_windows", False))
    protocol_name = str(protocol.get("name", "balanced_all_types_v1"))
    tolerance = max(0, int(benchmark_cfg.get("tolerance", 2)))
    temporal_support_cfg = protocol.get("temporal_support", {}) or {}
    forward_support = int(temporal_support_cfg.get("max_forward_support_after_injection", 0))
    isolated_episode_protocol = protocol_name == "balanced_recovery_isolated_family_v3"
    families_per_partition = int(protocol.get("families_per_partition", 3)) if isolated_episode_protocol else len(clean_templates)
    if families_per_partition < 1 or families_per_partition > len(clean_templates):
        raise ValueError("families_per_partition must be between 1 and the configured family count")

    placement_seeds: dict[str, int] = {}
    selected_family_indices_by_partition: dict[str, list[int]] = {}
    required_separation_by_partition: dict[str, int] = {}
    actual_min_gap_by_partition: dict[str, int] = {}
    for partition in ("validation", "test"):
        start, end = bounds[partition]
        placement_seed = namespace_seed * 1_000_003 + (17 if partition == "validation" else 29)
        placement_seeds[partition] = placement_seed

        if isolated_episode_protocol:
            # Select a rotating subset of families per run. The suite auditor
            # verifies that the union over seeds covers all families in both
            # validation and test. Rotation is deterministic and depends only
            # on the declared seed namespace, never on scores or labels.
            configured_offset = protocol.get("_family_rotation_offset")
            offset = (int(configured_offset) if configured_offset is not None else namespace_seed) % len(clean_templates)
            if partition == "test":
                offset = (offset + len(clean_templates) // 2) % len(clean_templates)
            selected_indices = [
                (offset + j) % len(clean_templates)
                for j in range(families_per_partition)
            ]
        else:
            selected_indices = list(range(len(clean_templates)))
        selected_family_indices_by_partition[partition] = selected_indices
        partition_templates = [clean_templates[i] for i in selected_indices]
        partition_max_duration = max(_effective_duration_windows(t) for t in partition_templates)

        if isolated_episode_protocol:
            # A prior injection ends at target + duration - 1; its recovery
            # support ends at injection_end + forward_support. The next active
            # tolerance interval begins at next_target - tolerance. This spacing
            # ensures the prior support ends before the next active interval.
            min_injection_separation = partition_max_duration + tolerance + forward_support
        elif protocol_name == "balanced_all_types_temporal_guard_v2":
            min_injection_separation = partition_max_duration + tolerance + 1
        else:
            min_injection_separation = guard + partition_max_duration
        required_separation_by_partition[partition] = int(min_injection_separation)

        if randomize_targets:
            targets = _randomized_spaced_targets(
                start, end, len(partition_templates), guard, partition_max_duration, placement_seed,
                min_separation=min_injection_separation,
            )
        else:
            targets = _evenly_spaced_targets(
                start, end, len(partition_templates), guard, partition_max_duration,
                min_separation=(min_injection_separation if protocol_name in {
                    "balanced_all_types_temporal_guard_v2", "balanced_recovery_isolated_family_v3"
                } else None),
            )
        seeds = _seed_list(
            protocol, partition, namespace_seed, len(partition_templates),
            family_indices=selected_indices, total_family_count=len(clean_templates),
        )
        records: list[dict[str, Any]] = []
        for template, target, seed in zip(partition_templates, targets, seeds):
            spec = BenchmarkInjection(
                partition=partition,
                anomaly_type=str(template["anomaly_type"]),
                target_window=int(target),
                severity=str(template.get("severity", "medium")),
                duration_windows=int(template.get("duration_windows", 1)),
                effective_duration_windows=_effective_duration_windows(template),
                seed=int(seed),
                mode=template.get("mode"),
                preserve_volume=bool(template.get("preserve_volume", False)),
                ramp_windows=int(template.get("ramp_windows", 0)),
                persist_windows=int(template.get("persist_windows", 0)),
                n_nodes=int(template.get("n_nodes", 0)),
            )
            plan.append(spec)
            records.append(spec.to_dict())
        partition_records[partition] = records
        target_windows = sorted(int(r["target_window"]) for r in records)
        actual_min_gap_by_partition[partition] = min(
            (b - a for a, b in zip(target_windows, target_windows[1:])), default=0,
        )

    validation_targets = {x.target_window for x in plan if x.partition == "validation"}
    test_targets = {x.target_window for x in plan if x.partition == "test"}
    if validation_targets & test_targets:
        raise AssertionError("Validation and test anomaly targets overlap")
    if bounds["train"] != (0, bounds["train"][1]) or any(p[0] < 0 or p[1] >= n_windows for p in bounds.values()):
        raise AssertionError("Invalid partition bounds")

    all_validation_families = {r["anomaly_type"] for r in partition_records["validation"]}
    all_test_families = {r["anomaly_type"] for r in partition_records["test"]}
    if isolated_episode_protocol:
        if len(all_validation_families) != families_per_partition or len(all_test_families) != families_per_partition:
            raise AssertionError("Isolated-episode protocol selected an unexpected number of families")
    elif all_validation_families != set(families) or all_test_families != set(families):
        raise AssertionError("Not every anomaly family is present in both validation and test")

    return {
        "protocol": str(protocol.get("name", "balanced_all_types_v1")),
        "n_windows": int(n_windows),
        "guard_windows": guard,
        "configured_guard_windows": int(protocol.get("configured_guard_windows", guard)),
        "temporal_support": protocol.get("temporal_support", {}),
        "max_effective_duration_windows": int(max_duration),
        "tolerance_windows": int(tolerance),
        "max_forward_support_after_injection_windows": int(forward_support),
        "min_injection_separation_windows": int(max(required_separation_by_partition.values(), default=0)),
        "min_injection_separation_windows_by_partition": required_separation_by_partition,
        "actual_min_target_gap_windows_by_partition": actual_min_gap_by_partition,
        "recovery_overlap_across_injections_possible": bool(
            protocol_name == "balanced_all_types_temporal_guard_v2"
            and temporal_support_required_for_recovery(max_duration, tolerance, guard)
        ),
        "families_per_partition": int(families_per_partition),
        "family_coverage_scope": "aggregated_across_suite_seeds" if isolated_episode_protocol else "per_run",
        "validation_families": sorted(all_validation_families),
        "test_families": sorted(all_test_families),
        "selected_family_indices_by_partition": selected_family_indices_by_partition,
        "partition_bounds": {k: {"start": int(v[0]), "end": int(v[1])} for k, v in bounds.items()},
        "anomaly_families": families,
        "validation": partition_records["validation"],
        "test": partition_records["test"],
        "all_injections": [p.to_dict() for p in plan],
        "namespace_seed": namespace_seed,
        "target_placement_mode": "seeded_random_within_partition" if randomize_targets else "fixed_evenly_spaced",
        "target_placement_seeds": placement_seeds,
        "train_is_clean": True,
        "validation_test_seeds_disjoint": len({r["seed"] for r in partition_records["validation"]}.intersection({r["seed"] for r in partition_records["test"]})) == 0,
    }
