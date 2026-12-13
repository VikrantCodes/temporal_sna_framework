#!/usr/bin/env python3
"""Run the frozen core Pipeline with non-invasive research sidecar observers."""
from __future__ import annotations
import argparse
import yaml
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from app.research.orchestrator import ResearchOrchestrator
from app.pipeline import Pipeline
from app.research.v6_pipeline_observer import PipelineObserver


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', default='app/config/settings.yaml')
    ap.add_argument('--overlay', action='append', default=[], help='Repeatable YAML overlay applied in order')
    ap.add_argument('--max-windows', type=int, default=120)
    ap.add_argument('--output-dir', default='research_runs/v6_pipeline_observed_dev')
    ap.add_argument('--community-refresh-every', type=int, default=100)
    ap.add_argument('--capture-event-rows', action='store_true')
    args = ap.parse_args()
    cfg = ResearchOrchestrator.load_config(Path(args.config), overlays=[Path(x) for x in args.overlay])
    pipeline = Pipeline(cfg, persist=False)
    observer = PipelineObserver(community_refresh_every=args.community_refresh_every, capture_event_rows=args.capture_event_rows, community_algorithm=str((cfg.get("sna_community_observer", {}) or {}).get("algorithm", "louvain")))
    result = observer.run(pipeline, max_windows=args.max_windows, output_dir=args.output_dir)
    print(yaml.safe_dump(result, sort_keys=False))
    return 0 if result.get('status') == 'complete' else 2

if __name__ == '__main__':
    raise SystemExit(main())
