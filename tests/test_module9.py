"""
Module 9 Verification
=====================
Runs the full pipeline with persistence and prints DB stats.
"""

import logging
import sys
from pathlib import Path

import yaml

from app.pipeline import Pipeline
from app.storage import Database, RepositoryBundle
from app.agent.lm_studio_client import LMStudioClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("test_module9")


def load_config(path: str = "app/config/settings.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> int:
    logger.info("=" * 80)
    logger.info("MODULE 9 VERIFICATION — Persistence + Full Pipeline")
    logger.info("=" * 80)

    config = load_config()

    # --- LM Studio preflight ---
    lm_cfg = config.get("agent", {}).get("lm_studio", {})
    client = LMStudioClient(lm_cfg)
    health = client.health()
    if health["available"]:
        logger.info(f"✅ LM Studio ready — model={health['models_available'][0]}")
    else:
        logger.warning(
            f"⚠️  LM Studio not available: {health.get('last_error') or 'no models'}"
        )
        logger.warning("   Agent will use fallback policy (this is still valid).")

    # Fresh DB
    test_db_path = "data/db/test_module9.db"
    Path(test_db_path).unlink(missing_ok=True)
    config["storage"] = {"path": test_db_path}

    pipeline = Pipeline(config, persist=True)

    n_windows = 0
    n_anomalies = 0
    n_accepted = 0
    n_llm = 0
    n_fallback = 0

    for result in pipeline.run(max_windows=20):
        n_windows += 1
        if result.risk.risk_level in {"high", "critical"}:
            n_anomalies += 1
        if result.mitigation.accepted:
            n_accepted += 1
        if result.decision.source == "lm_studio":
            n_llm += 1
        else:
            n_fallback += 1

        if n_windows % 5 == 0:
            logger.info(
                f"  w={result.window_id:02d}  "
                f"score={result.anomaly_event.score:.3f}  "
                f"risk={result.risk.risk_level:8s}  "
                f"action={result.mitigation.action:32s}  "
                f"src={result.decision.source:8s}  "
                f"Δ={result.mitigation.reduction:+.3f}  "
                f"acc={result.mitigation.accepted}"
            )

    assert n_windows > 0

    logger.info("-" * 80)
    logger.info(f"Decision source breakdown: lm_studio={n_llm}, fallback={n_fallback}")
    logger.info(
        f"Agent final stats: {pipeline.agent.stats()}"
    )
    logger.info("-" * 80)

    # DB inspection
    db = Database(test_db_path)
    repos = RepositoryBundle(db)
    run = repos.runs.latest()
    assert run, "No run persisted"
    run_id = run["run_id"]

    windows_db = repos.windows.get_recent(run_id, limit=500)
    anomalies_db = repos.anomalies.get_recent(run_id, limit=500)
    mit_db = repos.mitigations.get_recent(run_id, limit=500)

    logger.info(f"✅ Run: {run_id}")
    logger.info(f"✅ window_metrics rows: {len(windows_db)}")
    logger.info(f"✅ anomaly_events rows: {len(anomalies_db)}")
    logger.info(f"✅ mitigation_results rows: {len(mit_db)}")

    logger.info("=" * 80)
    logger.info("✅ MODULE 9 VERIFIED — FRAMEWORK COMPLETE")
    logger.info("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())