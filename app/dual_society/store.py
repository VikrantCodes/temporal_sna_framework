from __future__ import annotations
import json, sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS run_metadata(key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nodes(
  society TEXT NOT NULL CHECK(society IN ('human','ai')),
  node_id TEXT NOT NULL,
  role TEXT,
  created_window INTEGER,
  spawned INTEGER NOT NULL DEFAULT 0,
  spawner_id TEXT,
  cohort TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  PRIMARY KEY(society,node_id),
  FOREIGN KEY(society,spawner_id) REFERENCES nodes(society,node_id) DEFERRABLE INITIALLY DEFERRED
);
CREATE TABLE IF NOT EXISTS stimuli(
  stimulus_id TEXT PRIMARY KEY, timestamp_epoch REAL NOT NULL, headline TEXT NOT NULL, topic TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS events(
  society TEXT NOT NULL CHECK(society IN ('human','ai')),
  event_id TEXT NOT NULL,
  timestamp_epoch REAL NOT NULL,
  window_id INTEGER NOT NULL,
  event_type TEXT NOT NULL,
  source_node TEXT NOT NULL,
  target_node TEXT,
  content TEXT,
  sentiment REAL,
  stimulus_id TEXT,
  topic TEXT,
  controlled_injection_label INTEGER,
  injection_family TEXT,
  simulated_operator_id TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  PRIMARY KEY(society,event_id),
  FOREIGN KEY(society,source_node) REFERENCES nodes(society,node_id),
  FOREIGN KEY(society,target_node) REFERENCES nodes(society,node_id),
  FOREIGN KEY(stimulus_id) REFERENCES stimuli(stimulus_id)
);
CREATE INDEX IF NOT EXISTS idx_events_window ON events(society,window_id);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(society,timestamp_epoch);
CREATE TABLE IF NOT EXISTS window_metrics(
  society TEXT NOT NULL CHECK(society IN ('human','ai')),
  window_id INTEGER NOT NULL, window_start_epoch REAL NOT NULL, window_end_epoch REAL NOT NULL,
  metrics_json TEXT NOT NULL, controlled_window_label INTEGER, injection_family TEXT,
  PRIMARY KEY(society,window_id)
);
CREATE TABLE IF NOT EXISTS comparisons(
  window_id INTEGER NOT NULL, metric TEXT NOT NULL, human_value REAL, ai_value REAL,
  difference_ai_minus_human REAL, prior_mean REAL, prior_sd REAL, z_score REAL,
  is_divergence_anomaly INTEGER NOT NULL, comparison_status TEXT NOT NULL,
  PRIMARY KEY(window_id,metric)
);
CREATE TABLE IF NOT EXISTS anomaly_signals(
  signal_id INTEGER PRIMARY KEY AUTOINCREMENT, window_id INTEGER NOT NULL, society TEXT NOT NULL,
  detector TEXT NOT NULL, metric TEXT NOT NULL, score REAL, threshold REAL,
  flagged INTEGER NOT NULL, label_scope TEXT NOT NULL, controlled_window_label INTEGER,
  explanation TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mitigation_counterfactuals(
  mitigation_id INTEGER PRIMARY KEY AUTOINCREMENT, window_id INTEGER NOT NULL, society TEXT NOT NULL,
  trigger TEXT NOT NULL, action TEXT NOT NULL, target_node TEXT,
  before_divergence_score REAL, after_divergence_score REAL, edge_retention_ratio REAL,
  raw_accepted INTEGER NOT NULL, strict_accepted INTEGER NOT NULL,
  graph_copy_only INTEGER NOT NULL DEFAULT 1, executed INTEGER NOT NULL DEFAULT 0,
  observed_outcome INTEGER NOT NULL DEFAULT 0, details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS human_anomaly_annotations(
  annotation_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, society TEXT NOT NULL,
  window_id INTEGER NOT NULL, reviewer_code TEXT, label TEXT CHECK(label IN ('anomaly','not_anomaly','uncertain') OR label IS NULL),
  confidence REAL, rationale TEXT, protocol_version TEXT NOT NULL, created_at_utc TEXT
);
"""

class ObservatoryStore:
    def __init__(self, path: str | Path):
        self.path=Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn=sqlite3.connect(self.path)
        self.conn.row_factory=sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()
    def close(self): self.conn.close()
    def add_metadata(self, values: dict[str,Any]):
        self.conn.executemany("INSERT OR REPLACE INTO run_metadata(key,value_json) VALUES(?,?)",[(k,json.dumps(v,default=str,sort_keys=True)) for k,v in values.items()])
        self.conn.commit()
    def add_stimuli(self, stimuli):
        self.conn.executemany("INSERT OR REPLACE INTO stimuli(stimulus_id,timestamp_epoch,headline,topic,source) VALUES(?,?,?,?,?)",
                              [(s.stimulus_id,s.timestamp_epoch,s.headline,s.topic,s.source) for s in stimuli]); self.conn.commit()
    def add_nodes(self, society: str, nodes: dict[str,dict]):
        # Parents are inserted before spawned children to satisfy foreign keys.
        ordered=sorted(nodes.items(),key=lambda item:(bool(item[1].get("spawned")),int(item[1].get("created_window",0)),item[0]))
        for node_id,meta in ordered:
            self.conn.execute("INSERT OR REPLACE INTO nodes(society,node_id,role,created_window,spawned,spawner_id,cohort,metadata_json) VALUES(?,?,?,?,?,?,?,?)",
                (society,node_id,meta.get("role"),int(meta.get("created_window",0)),int(bool(meta.get("spawned"))),meta.get("spawner_id"),str(meta.get("cohort","")),json.dumps(meta,sort_keys=True,default=str)))
        self.conn.commit()
    def add_events(self, events, *, retain_content: bool = False):
        rows=[]
        for e in events:
            rows.append((e.society,e.event_id,e.timestamp_epoch,e.window_id,e.event_type,e.source_node,e.target_node,
                         e.text if retain_content or e.society=="ai" else None,e.sentiment,e.stimulus_id,e.topic,
                         e.controlled_injection_label,e.injection_family,e.simulated_operator_id,json.dumps(e.metadata,sort_keys=True,default=str)))
        self.conn.executemany("""INSERT OR REPLACE INTO events(society,event_id,timestamp_epoch,window_id,event_type,source_node,target_node,content,sentiment,stimulus_id,topic,controlled_injection_label,injection_family,simulated_operator_id,metadata_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",rows)
        self.conn.commit()
    def add_metrics(self, society: str, rows: list[dict]):
        self.conn.executemany("INSERT OR REPLACE INTO window_metrics(society,window_id,window_start_epoch,window_end_epoch,metrics_json,controlled_window_label,injection_family) VALUES(?,?,?,?,?,?,?)",
            [(society,int(r["window_id"]),float(r["window_start_epoch"]),float(r["window_end_epoch"]),json.dumps(r,sort_keys=True,default=str),r.get("controlled_window_label"),r.get("injection_family")) for r in rows])
        self.conn.commit()
    def add_comparisons(self, rows: list[dict]):
        self.conn.executemany("INSERT OR REPLACE INTO comparisons(window_id,metric,human_value,ai_value,difference_ai_minus_human,prior_mean,prior_sd,z_score,is_divergence_anomaly,comparison_status) VALUES(?,?,?,?,?,?,?,?,?,?)",
            [(r["window_id"],r["metric"],r.get("human_value"),r.get("ai_value"),r.get("difference_ai_minus_human"),r.get("prior_mean"),r.get("prior_sd"),r.get("z_score"),int(bool(r.get("is_divergence_anomaly"))),r["comparison_status"]) for r in rows])
        self.conn.commit()
    def add_anomalies(self, rows: list[dict]):
        self.conn.executemany("INSERT INTO anomaly_signals(window_id,society,detector,metric,score,threshold,flagged,label_scope,controlled_window_label,explanation) VALUES(?,?,?,?,?,?,?,?,?,?)",
            [(r["window_id"],r["society"],r["detector"],r["metric"],r.get("score"),r.get("threshold"),int(bool(r.get("flagged"))),r["label_scope"],r.get("controlled_window_label"),r.get("explanation", "")) for r in rows])
        self.conn.commit()
    def add_mitigations(self, rows: list[dict]):
        self.conn.executemany("INSERT INTO mitigation_counterfactuals(window_id,society,trigger,action,target_node,before_divergence_score,after_divergence_score,edge_retention_ratio,raw_accepted,strict_accepted,graph_copy_only,executed,observed_outcome,details_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(r["window_id"],r["society"],r["trigger"],r["action"],r.get("target_node"),r.get("before_divergence_score"),r.get("after_divergence_score"),r.get("edge_retention_ratio"),int(bool(r.get("raw_accepted"))),int(bool(r.get("strict_accepted"))),1,0,0,json.dumps(r.get("details",{}),sort_keys=True,default=str)) for r in rows])
        self.conn.commit()
