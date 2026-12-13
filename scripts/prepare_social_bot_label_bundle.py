#!/usr/bin/env python3
"""Normalize a locally downloaded account-label CSV and optional edge CSV for social bot evaluation.

The source data are never downloaded or bundled here. Node identifiers are SHA-256 pseudonymized by
 default and mapped consistently in the edge list. Static account labels are never turned into event times.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def _hash_id(value: object) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:24]


def prepare_bundle(
    nodes_csv: str | Path,
    output_dir: str | Path,
    *,
    node_id_col: str = "node_id",
    label_col: str = "label",
    positive_label: str = "bot",
    negative_label: str = "human",
    feature_columns: list[str] | None = None,
    edges_csv: str | Path | None = None,
    edge_source_col: str = "source",
    edge_target_col: str = "target",
    dataset_name: str = "MGTAB or compatible public social-account benchmark",
    source_url: str = "https://github.com/GraphDetec/MGTAB",
    license_name: str = "CC BY-NC-ND 4.0",
    seed: int = 1701,
    hash_node_ids: bool = True,
) -> dict:
    source = Path(nodes_csv).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(source)
    if not {node_id_col, label_col}.issubset(frame.columns):
        raise ValueError(f"Input node table must contain {node_id_col!r} and {label_col!r}")
    if frame[node_id_col].isna().any() or frame[node_id_col].astype(str).duplicated().any():
        raise ValueError("Input node identifiers must be unique and non-null")
    positive, negative = positive_label.strip().lower(), negative_label.strip().lower()
    normalized = frame[label_col].astype(str).str.strip().str.lower()
    keep = normalized.isin({positive, negative})
    excluded = int((~keep).sum())
    frame = frame.loc[keep].copy()
    normalized = normalized.loc[keep]
    frame["label"] = normalized.map({positive: positive_label, negative: negative_label}).to_numpy()
    if len(frame) < 30 or normalized.value_counts().min() < 10:
        raise ValueError("Need at least 30 labelled accounts and at least 10 per class to create stratified splits")
    if feature_columns is None:
        cols = [col for col in frame.columns if col not in {node_id_col, label_col, "label", "split", "timestamp", "created_at"} and pd.api.types.is_numeric_dtype(frame[col])]
    else:
        cols = list(feature_columns)
        missing = [col for col in cols if col not in frame.columns]
        if missing:
            raise ValueError(f"Requested feature columns are missing: {missing}")
        cols = [col for col in cols if col not in {node_id_col, label_col}]
        for col in cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if not cols:
        raise ValueError("No numeric account-feature columns remain; specify --feature-columns")
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame[col] = frame[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    idx = np.arange(len(frame))
    train_idx, hold_idx = train_test_split(idx, test_size=0.30, random_state=int(seed), stratify=frame["label"])
    val_idx, test_idx = train_test_split(hold_idx, test_size=0.5, random_state=int(seed), stratify=frame.iloc[hold_idx]["label"])
    split = np.full(len(frame), "", dtype=object)
    split[train_idx], split[val_idx], split[test_idx] = "train", "validation", "test"
    source_ids = frame[node_id_col].astype(str).tolist()
    normalized_ids = [_hash_id(value) for value in source_ids] if hash_node_ids else source_ids
    mapping = dict(zip(source_ids, normalized_ids))
    nodes_out = frame[cols].copy()
    nodes_out.insert(0, "split", split)
    nodes_out.insert(0, "label", frame["label"].to_numpy())
    nodes_out.insert(0, "node_id", normalized_ids)
    nodes_out.to_csv(out / "nodes.csv", index=False)
    edge_info = {"provided": False, "rows": 0, "unmatched_endpoints": None, "hashed_node_ids": bool(hash_node_ids)}
    if edges_csv:
        edge_path = Path(edges_csv).expanduser().resolve()
        if not edge_path.is_file(): raise FileNotFoundError(edge_path)
        edges = pd.read_csv(edge_path)
        if not {edge_source_col, edge_target_col}.issubset(edges.columns):
            raise ValueError(f"Input edge table must contain {edge_source_col!r},{edge_target_col!r}")
        src, dst = edges[edge_source_col].astype(str), edges[edge_target_col].astype(str)
        valid = src.isin(mapping) & dst.isin(mapping)
        out_edges = pd.DataFrame({"source": src.loc[valid].map(mapping), "target": dst.loc[valid].map(mapping)})
        extra_relation = next((c for c in ("relation_type", "edge_type", "relation") if c in edges.columns), None)
        if extra_relation:
            out_edges["relation_type"] = edges.loc[valid, extra_relation].astype(str).to_numpy()
        out_edges.to_csv(out / "edges.csv", index=False)
        edge_info = {"provided": True, "rows": int(len(out_edges)), "input_rows": int(len(edges)), "unmatched_endpoints": int((~valid).sum()), "hashed_node_ids": bool(hash_node_ids), "edge_types_preserved_as_metadata": bool(extra_relation)}
    manifest = {
        "dataset_name": dataset_name, "source_url": source_url, "license": license_name,
        "label_definition": f"{positive_label}=positive account/bot class; {negative_label}=negative account/human class",
        "positive_label": positive_label, "negative_label": negative_label,
        "split_provenance": f"stratified node-level 70/15/15 split; random_state={int(seed)}; split is not temporal",
        "labeling_method": "source dataset annotations retained without relabelling; unknown/unmapped labels excluded",
        "source_nodes_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_edge_sha256": hashlib.sha256(Path(edges_csv).expanduser().resolve().read_bytes()).hexdigest() if edges_csv else None,
        "source_node_rows": int(len(pd.read_csv(source))), "retained_labelled_accounts": int(len(frame)),
        "excluded_unmapped_or_unlabelled_accounts": excluded,
        "split_counts": {name: int(np.sum(split == name)) for name in ("train", "validation", "test")},
        "feature_columns": cols, "edge_info": edge_info,
        "node_ids_hashed": bool(hash_node_ids), "unit_of_analysis": "account/node",
        "temporal_event_anomaly_labels_available": False,
        "note": "Static account classification only; do not fabricate event timestamps or claim temporal-window anomaly ground truth.",
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes-csv", required=True)
    parser.add_argument("--output-dir", default="data/public/mgtab_normalized")
    parser.add_argument("--node-id-col", default="node_id")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--positive-label", default="bot")
    parser.add_argument("--negative-label", default="human")
    parser.add_argument("--feature-columns", default="", help="Optional comma-separated feature column names")
    parser.add_argument("--edges-csv", default=None)
    parser.add_argument("--edge-source-col", default="source")
    parser.add_argument("--edge-target-col", default="target")
    parser.add_argument("--dataset-name", default="MGTAB or compatible public social-account benchmark")
    parser.add_argument("--source-url", default="https://github.com/GraphDetec/MGTAB")
    parser.add_argument("--license", default="CC BY-NC-ND 4.0")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--keep-raw-node-ids", action="store_true")
    args = parser.parse_args()
    try:
        report = prepare_bundle(args.nodes_csv, args.output_dir, node_id_col=args.node_id_col, label_col=args.label_col,
            positive_label=args.positive_label, negative_label=args.negative_label,
            feature_columns=[x.strip() for x in args.feature_columns.split(",") if x.strip()] or None,
            edges_csv=args.edges_csv, edge_source_col=args.edge_source_col, edge_target_col=args.edge_target_col,
            dataset_name=args.dataset_name, source_url=args.source_url, license_name=args.license,
            seed=args.seed, hash_node_ids=not args.keep_raw_node_ids)
    except Exception as exc:
        print(f"SOCIAL BOT BUNDLE PREPARATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr); return 2
    print(f"Normalized social-account bundle: {Path(args.output_dir).resolve()}")
    print(f"Retained accounts: {report['retained_labelled_accounts']} | excluded: {report['excluded_unmapped_or_unlabelled_accounts']} | splits: {report['split_counts']}")
    print("Scope: account/node-level labels only; no timestamps or temporal anomaly labels are created")
    return 0

if __name__ == "__main__": raise SystemExit(main())
