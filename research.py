#!/usr/bin/env python3
"""Single command entry point for the research program."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from app.research.orchestrator import ResearchOrchestrator
from app.research.robustness import ResearchSeedSuite
from app.research.protocol_guard import validate_research_config


def _parse_seeds(text: str) -> list[int]:
    values = [x.strip() for x in text.split(",") if x.strip()]
    if not values:
        raise argparse.ArgumentTypeError("--seeds must contain at least one integer")
    try:
        return [int(x) for x in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--seeds must be comma-separated integers") from exc


def main() -> int:
    # Reporting is part of the primary CLI, not a separate analysis script.
    # Existing suites can be reported without replaying the event stream.
    if len(sys.argv) > 1 and sys.argv[1] in {"report", "audit-report"}:
        from app.research.suite_report import main as report_main
        return report_main(sys.argv[2:])

    parser = argparse.ArgumentParser(
        description="Temporal SNA Research Engine",
        epilog="Integrated report: python research.py report --suite research_runs/suite_<id>",
    )
    parser.add_argument("--config", default="app/config/research.yaml")
    parser.add_argument("--overlay", action="append", default=[], metavar="YAML",
                        help="Extra YAML deep-merged over --config (repeatable), "
                             "e.g. --overlay research_remaining.yaml to enable post-v5 phases")
    parser.add_argument("--benchmark", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--seeds", type=_parse_seeds, default=None,
                        help="Run a multi-seed robustness suite, e.g. 42,101,202,303,404")
    parser.add_argument("--agentic", choices=["auto", "on", "off"], default="auto",
                        help="Enable the local-only LM Studio advisory agent experiment")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    config = ResearchOrchestrator.load_config(Path(args.config), overlays=[Path(o) for o in args.overlay])

    # BEGIN CSO-HAN RESEARCH ADAPTER REGISTRATION v1.5.3
    from app.ingestion.cso_research_adapters import register_research_adapters
    register_research_adapters()
    # END CSO-HAN RESEARCH ADAPTER REGISTRATION v1.5.3
    run_cfg = config.setdefault("run", {})
    if args.max_windows is not None:
        run_cfg["max_windows"] = args.max_windows
    run_cfg["benchmark_mode"] = args.benchmark
    # Fail before loading/replaying the full event stream if a sensitivity study
    # would tune on the wrong partition or omit the shared fixed-action panel.
    protocol_audit = validate_research_config(
        config, benchmark_mode=args.benchmark, max_windows=args.max_windows
    )
    if protocol_audit.get("decision_sensitivity_enabled"):
        logging.getLogger(__name__).info("Decision-sensitivity protocol preflight passed: %s", protocol_audit)

    if args.agentic != "auto":
        config.setdefault("agentic", {})["enabled"] = args.agentic == "on"

    if args.seeds:
        suite = ResearchSeedSuite(config, args.seeds)
        summary = suite.run(max_windows=args.max_windows, benchmark_mode=args.benchmark)
        print(f"Research suite finished: {summary['suite_id']}")
        print(f"Artifacts: {summary['artifact_root']}")
        try:
            from app.research.suite_report import write_report
            paths = write_report(summary["artifact_root"], print_markdown=False)
        except Exception:
            logging.getLogger(__name__).exception("Integrated suite report generation failed")
            return 2
        report_doc = json.loads(paths["json"].read_text(encoding="utf-8"))
        print(f"Integrated report: {paths['markdown']}")
        print(f"Machine-readable report: {paths['json']}")
        print(f"Execution state: {report_doc.get('execution_state')}")
        print(f"Research readiness: {report_doc.get('research_state')}")
        if report_doc.get("hard_failures"):
            logging.getLogger(__name__).error(
                "Integrated report found %d hard integrity failure(s); see suite_report.md",
                len(report_doc["hard_failures"]),
            )
            return 1
        return 0

    result = ResearchOrchestrator(config).run()
    run_root = Path(config.get("run", {}).get("artifact_root", "research_runs")) / str(result["run_id"])
    print(f"Research run finished: {result['run_id']}")
    print(f"Artifacts: {run_root}")
    try:
        from app.research.suite_report import write_report
        paths = write_report(run_root, print_markdown=False)
    except Exception:
        logging.getLogger(__name__).exception("Integrated run report generation failed")
        return 2
    report_doc = json.loads(paths["json"].read_text(encoding="utf-8"))
    print(f"Integrated report: {paths['markdown']}")
    print(f"Machine-readable report: {paths['json']}")
    print(f"Execution state: {report_doc.get('execution_state')}")
    print(f"Research readiness: {report_doc.get('research_state')}")
    if report_doc.get("hard_failures"):
        logging.getLogger(__name__).error(
            "Integrated report found %d hard integrity failure(s); see research_report.md",
            len(report_doc["hard_failures"]),
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
