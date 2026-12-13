# Temporal SNA Framework

A streaming temporal-network analysis pipeline with a separate research and benchmark layer. The online layer replays a temporal graph window by window, extracts structural and anomaly features, scores risk, and evaluates mitigation actions. The research layer runs offline suites over public and synthetic datasets with ML, DL, and GNN baselines.

## Screenshots

The FastAPI application exposes four browser surfaces. Screenshots are captured from a running server with `scripts/shoot_screenshots.py` and stored in `docs/`.

![Entry point: the two dashboard surfaces](docs/home_selector.png)

![The traditional pipeline dashboard](docs/dashboard.png)

![The live monitoring dashboard](docs/monitor.png)

![The asynchronous research-job console](docs/research.png)

![The injected-simulation runner](docs/injected_simulation.png)

## Architecture

The online pipeline is a single-window streaming loop. Each replayed window rebuilds graph state, computes SNA metrics, extracts temporal features, runs anomaly detectors, scores risk, selects an agent action, evaluates mitigation, and persists the result.

```mermaid
flowchart LR
    raw[Raw temporal events] --> adapter[Dataset adapter]
    adapter --> cleaner[Event cleaner]
    cleaner --> normalizer[Event normalizer]
    normalizer --> replay[Replay engine]
    replay --> builder[Dynamic graph builder]
    builder --> sna[SNA engine]
    sna --> features[Temporal feature extractor]
    features --> anomaly[Anomaly engine]
    anomaly --> risk[Risk assessor]
    risk --> agent[Monitoring agent]
    agent --> mitigation[Mitigation evaluator and engine]
    mitigation --> storage[(SQLite run, window, feature, anomaly, risk, action, and mitigation tables)]
    mitigation --> websocket[WebSocket broadcaster]
    websocket --> technical[Technical dashboard]
    websocket --> monitoring[Monitoring dashboard]
```

The research layer is separate from live replay. It runs offline suites, supports YAML overlays, persists artifacts, and can be launched from the CLI or the asynchronous web console.

```mermaid
flowchart TB
    cli[research.py CLI] --> orchestrator[Research orchestrator]
    orchestrator --> models[ML, DL, and GNN baselines]
    models --> artifacts[Suite artifacts and reports]
    jobmanager[ResearchJobManager] --> cli
    jobmanager --> console[Research jobs web console]
```

## Key capabilities

- Dataset adapters for Higgs, CollegeMsg, generic CSV/JSON, and CSO research data.
- Temporal graph construction with directed, weighted, historical-window state.
- SNA metrics including density, degree, components, clustering, transitivity, PageRank, and Louvain communities.
- Anomaly detection through z-score, EWMA/CUSUM, optional isolation forest, and weighted fusion.
- Risk scoring from magnitude, persistence, source count, and peak z-score.
- Agent decisions with a fallback policy and optional LM Studio integration.
- Counterfactual mitigation evaluation with accepted/rejected outcomes.
- SQLite persistence for runs, windows, features, anomalies, risks, actions, and mitigations.
- Historical run browsing through REST APIs and dashboard timeline reconstruction.
- Injected timeline simulation with ground-truth annotations kept outside detector inputs.
- Offline research suites with reproducible overlay configuration and artifact reporting.

## Project layout

- `app/pipeline.py` and the supporting `app/ingestion`, `app/preprocessing`, `app/streaming`, `app/graph`, `app/sna`, `app/features`, `app/anomaly`, `app/risk`, `app/agent`, `app/mitigation`, and `app/storage` modules implement the traditional online pipeline.
- `app/api/server.py`, `app/api/dashboard.html`, and `app/api/monitor.html` provide the FastAPI service and two dashboards for that online pipeline.
- `research.py` and `app/research/` implement the separate CLI/orchestrated research layer. Research runs can also be launched and monitored through the separate asynchronous `/research` page.
- `experiments/` contains experiment scripts, analysis, reports, and results. `data/db/` contains persisted data and must not be casually deleted or replaced.
- `docs/` contains canonical documentation; generated handoff, patch, and audit markdown files are excluded from version control.

## API surface

Browser and API routes exposed by `app/api/server.py`:

- `GET /`, `/dashboard`, `/monitor`, `/research`, `/injected-simulation`
- `GET /api/health`
- `GET /api/config/thresholds`
- `GET /api/runs`
- `GET /api/run/{run_id}`
- `GET /api/run/{run_id}/timeline`
- `WS /ws`
- `POST /api/replay/start`, `/pause`, `/resume`, `/stop`, `/reset`, `/speed`
- `GET /api/replay/status`
- `POST /api/simulation/injected/start`
- `GET /api/simulation/injected/{simulation_id}`
- `GET /api/simulation/injected/{simulation_id}/report`
- `GET`, `POST`, and reporting routes under `/api/research/jobs`
- Additional dual-society routes mounted from `app/dual_society/api.py`

## Storage model

SQLite tables in `app/storage/schema.sql`:

- `runs`: run metadata, dataset, config, and final counts.
- `window_metrics`: graph and community metrics per window.
- `feature_vectors`: scalar features and node deltas as JSON.
- `anomaly_events`: scores, levels, sources, and details.
- `risk_assessments`: risk scores, levels, factors, and explanations.
- `action_decisions`: selected action, targets, parameters, confidence, and source.
- `mitigation_results`: baseline and counterfactual scores, reduction, cost, and tried actions.

## Configuration

`app/config/settings.yaml` controls dataset loading, preprocessing, replay windows, graph construction, SNA metrics, features, detectors, fusion weights, risk thresholds, agent behavior, mitigation, storage, API, and logging. Research runs use `app/config/research.yaml` plus repeatable YAML overlays.

## Outputs and artifacts

- Online runs persist to `data/db/sna_framework.db` by default.
- Research suites write under `research_runs/` or the configured artifact root.
- Injected simulations write artifacts under `research_runs/injected_timeline/`.
- Screenshots are written to `docs/` by `scripts/shoot_screenshots.py`.

## Environment setup (macOS / Linux)

Run from the project root. Use the virtual environment you already maintain; the commands below create one only when needed.

```bash
python3 -m venv venv
source bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `bin/activate` script is a thin, project-local wrapper around the virtual environment. It prefers `venv/`, then `.venv/`, and creates `venv/` from `requirements.txt` when neither exists. It must be sourced, not executed:

```bash
source bin/activate
```

The research layer has additional PyTorch requirements. Install them only when running the ML/DL/GNN research modules and when the matching PyTorch wheel is appropriate for your platform:

```bash
python -m pip install -r requirements-research.txt
```

## Run the traditional dashboard service

```bash
source bin/activate
python run_server.py
```

Open `http://127.0.0.1:8000/`, then choose `/dashboard` or `/monitor`. Starting the web server does not automatically begin replay; use the dashboard's replay controls. Stop with `Ctrl+C`.

The default online configuration is `app/config/settings.yaml`. The API can also be constructed with a different config path through `create_app(config_path=...)` for isolated tests.

## Run and inspect research experiments

Inspect options without starting a research run:

```bash
python research.py --help
python research.py report --help
```

The research CLI accepts a base config and one or more YAML overlays. Overlays are deep-merged in the specified order, with later overlays taking precedence:

```bash
python research.py --config app/config/research.yaml --overlay research_remaining.yaml --help
```

The final command above is only a CLI example; `argparse` handles `--help` without executing an experiment. To actually run a suite, remove `--help` and deliberately choose the intended overlay, benchmark mode, window limit, and seeds. Research runs can be computationally expensive and write artifacts under `research_runs/` (or the configured artifact root); do not launch them accidentally during setup checks.

To report an existing suite without rerunning models, use its real path:

```bash
python research.py report --suite research_runs/suite_<existing-suite-id>
```

Replace the placeholder with an existing suite directory. Do not treat successful artifact generation or zero hard-integrity failures as proof of scientific validity.

## Configuration overlays

The YAML overlays are distinct experiment profiles, not duplicates to delete by filename similarity. Review their contents and intended combinations before launching runs. `research.py --help` documents repeatable `--overlay` usage. `app/research/orchestrator.py` defines the deep-merge behavior. Record the exact config and overlays with experiment outputs so an evaluation can be reproduced.

## Tests and checks

```bash
source bin/activate
python -m pytest -q
python -m pytest -q tests/test_temporal_sna_audit_patch.py
```

The tests do not replace a browser-level integration test. Verify actual browser navigation, replay actions, live WebSocket updates, historical-run browsing, and visible error messages before claiming end-to-end UI validation.

To check the frozen baseline manifest without starting a research run, use the project's protocol verification command only after reviewing its options:

```bash
python verify_research_protocol.py --help
```

The committed freeze manifest is `experiments/full_higgs_baseline_analysis/FULL_BASELINE_FREEZE_MANIFEST.json`. Changes to files listed in that manifest will invalidate the corresponding integrity check. Keep baseline analytical modules and the frozen database unchanged unless a separately versioned baseline change is explicitly intended.

## Screenshots

Screenshots are regenerated from a running server:

```bash
source bin/activate
python run_server.py
# In a second shell:
source bin/activate
python scripts/shoot_screenshots.py http://127.0.0.1:8000 docs
```

The script writes `docs/home_selector.png`, `docs/dashboard.png`, `docs/monitor.png`, `docs/research.png`, and `docs/injected_simulation.png`.

## Current integration and scientific limitations

The codebase is a working baseline, but it is not fully integrated end to end and it is not scientifically complete. In particular:

- `/research` wraps the existing `research.py` CLI in a bounded asynchronous worker. It does not certify scientific validity or replace manual browser acceptance testing.
- Learned-risk evaluation still requires independently sourced, provenance-documented labels.
- Cross-dataset generalization requires independent source/target features and independently sourced labels under a fixed transfer protocol.
- Representation parity requires a clean candidate feature table and a separately saved frozen-baseline feature table from the same unchanged input/configuration.
- Agentic evaluation needs an explicitly enabled local LM Studio run with the intended model verified; an open model in another application is not evidence that this integration ran.
- Fixed-action versus agent mitigation comparison is blocked until agentic evaluation is enabled and validated.
- A final decision policy and one-time untouched held-out evaluation remain outstanding.
- Reported detector operating points need scientific review where recall is zero or ROC-AUC is near chance.
- The current AI Twin is a next-window feature-state forecast/surrogate, not a full graph-state digital twin. Existing development-period test results are diagnostic, not an unbiased final estimate.
- Baseline dashboard backend tests are not browser automation. Do not claim live/history UI behavior is verified solely from route tests.

Keep the distinction explicit between a module being present in source, connected to its caller, successfully executed, and scientifically validated.

## Frozen data and cleanup policy

Do not delete or replace `data/db/sna_framework.db`, `data/db/test_module9.db`, archived database backups, experiment result CSV/JSON/figures, or audit files as generic cleanup. Patch installers and one-time patch documents are moved under `docs/archive/patch-history/`; logs are kept under `experiments/logs/`. macOS metadata and Python cache files are regenerated and are excluded from release archives.

## Research Jobs dashboard

Start `python run_server.py`, open `http://127.0.0.1:8000/research`, and submit a research job with a project-relative YAML config and optional overlays. Jobs run in a separate Python child process, are limited to one active worker by default, and persist logs/status/artifacts under `research_runs/api_jobs/`. Install test dependencies with `python -m pip install -r requirements-test.txt`. See `docs/RESEARCH_JOB_API_V6.md` for the routes, lifecycle semantics, and limitations.
