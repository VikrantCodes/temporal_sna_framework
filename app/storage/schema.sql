-- ============================================================
-- Temporal SNA Framework — SQLite schema
-- ============================================================

PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- One row per pipeline run
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    dataset         TEXT,
    config_json     TEXT,
    n_windows       INTEGER DEFAULT 0,
    n_anomalies     INTEGER DEFAULT 0,
    n_accepted      INTEGER DEFAULT 0
);

-- SNA metrics per window
CREATE TABLE IF NOT EXISTS window_metrics (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                TEXT NOT NULL,
    window_id             INTEGER NOT NULL,
    start_time            TEXT NOT NULL,
    end_time              TEXT NOT NULL,
    num_nodes             INTEGER,
    num_edges             INTEGER,
    density               REAL,
    avg_degree            REAL,
    max_degree            INTEGER,
    num_components        INTEGER,
    giant_component_ratio REAL,
    avg_clustering        REAL,
    transitivity          REAL,
    modularity            REAL,
    num_communities       INTEGER,
    largest_community_size INTEGER,
    community_entropy     REAL,
    avg_edge_weight       REAL
);
CREATE INDEX IF NOT EXISTS idx_wm_run_window ON window_metrics(run_id, window_id);

-- Feature vectors per window (scalars stored as JSON)
CREATE TABLE IF NOT EXISTS feature_vectors (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    window_id    INTEGER NOT NULL,
    scalars_json TEXT NOT NULL,
    node_deltas_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_fv_run_window ON feature_vectors(run_id, window_id);

-- Anomaly events
CREATE TABLE IF NOT EXISTS anomaly_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    anomaly_id   TEXT NOT NULL,
    window_id    INTEGER NOT NULL,
    score        REAL,
    level        TEXT,
    risk         TEXT,
    sources_json TEXT,
    top_features_json TEXT,
    details_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_ae_run_window ON anomaly_events(run_id, window_id);

-- Risk assessments
CREATE TABLE IF NOT EXISTS risk_assessments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    window_id    INTEGER NOT NULL,
    anomaly_id   TEXT,
    risk_score   REAL,
    risk_level   TEXT,
    persistence  INTEGER,
    n_sources    INTEGER,
    factors_json TEXT,
    explanation  TEXT
);
CREATE INDEX IF NOT EXISTS idx_ra_run_window ON risk_assessments(run_id, window_id);

-- Action decisions (from the AI agent)
CREATE TABLE IF NOT EXISTS action_decisions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    window_id    INTEGER NOT NULL,
    action       TEXT,
    targets_json TEXT,
    params_json  TEXT,
    reason       TEXT,
    confidence   REAL,
    source       TEXT
);
CREATE INDEX IF NOT EXISTS idx_ad_run_window ON action_decisions(run_id, window_id);

-- Mitigation results
CREATE TABLE IF NOT EXISTS mitigation_results (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               TEXT NOT NULL,
    window_id            INTEGER NOT NULL,
    action               TEXT,
    accepted             INTEGER,
    baseline_score       REAL,
    counterfactual_score REAL,
    reduction            REAL,
    reduction_ratio      REAL,
    intervention_cost    REAL,
    mitigation_score     REAL,
    modifications_json   TEXT,
    tried_actions_json   TEXT,
    source               TEXT,
    reason               TEXT
);
CREATE INDEX IF NOT EXISTS idx_mr_run_window ON mitigation_results(run_id, window_id);