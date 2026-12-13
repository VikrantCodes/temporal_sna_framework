#!/usr/bin/env python3
"""Audit data integrity, isolation, coverage and evidence boundaries for a dual-society run."""
from __future__ import annotations
import argparse, csv, json, sqlite3, sys
from collections import Counter
from pathlib import Path
EXPECTED={"NODE_ACTIVITY_BURST","EDGE_BURST","COORDINATED_GROUP","TEMPORAL_DRIFT","STAR_PATTERN","BRIDGE_NODE","CASCADE_SHAPE","SOCKPUPPET_CLUSTER","COMMUNITY_PERTURBATION","NETWORK_STRUCTURAL_CHANGE"}

def read_csv(path):
    if not path.exists(): return []
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def _is_sampled(value) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes"}


def _annotation_case_alignment_errors(frame_rows, review_rows) -> list[str]:
    """Validate blinded review cases through opaque IDs, not hidden crosswalk fields.

    The annotation sampling frame intentionally retains society/window_id for analysts;
    the reviewer-facing template intentionally omits those fields. ``review_case_id``
    is the shared, blinded join key between the two files.
    """
    errors = []
    selected_rows = [row for row in frame_rows if _is_sampled(row.get("sampled_for_review"))]
    selected_ids = [str(row.get("review_case_id") or "").strip() for row in selected_rows]
    if any(not case_id for case_id in selected_ids):
        errors.append("sampled annotation-frame rows contain blank review_case_id values")
    nonblank_selected_ids = [case_id for case_id in selected_ids if case_id]
    if len(nonblank_selected_ids) != len(set(nonblank_selected_ids)):
        errors.append("sampled annotation-frame rows contain duplicate review_case_id values")

    template_ids = [str(row.get("review_case_id") or "").strip() for row in review_rows]
    if any(not case_id for case_id in template_ids):
        errors.append("review template rows contain blank review_case_id values")
    nonblank_template_ids = [case_id for case_id in template_ids if case_id]
    if len(nonblank_template_ids) != len(set(nonblank_template_ids)):
        errors.append("review template rows contain duplicate review_case_id values")

    if set(nonblank_selected_ids) != set(nonblank_template_ids):
        errors.append("review template review_case_id values do not match sampled annotation-frame case IDs")
    return errors

def audit(run_dir: Path) -> dict:
    run_dir=run_dir.expanduser().resolve(); errors=[]; warnings=[]
    summary_path=run_dir/"run_summary.json"; db_path=run_dir/"dual_society.sqlite3"
    if not summary_path.is_file(): raise FileNotFoundError(summary_path)
    summary=json.loads(summary_path.read_text(encoding="utf-8"))
    if not db_path.is_file(): errors.append("dual_society.sqlite3 missing")
    db_counts={}; fk_violations=[]; cross_edge_violations=0; raw_human_content_count=None
    if db_path.is_file():
        con=sqlite3.connect(db_path)
        try:
            fk_violations=[list(x) for x in con.execute("PRAGMA foreign_key_check")]
            for table in ("nodes","events","window_metrics","comparisons","anomaly_signals","mitigation_counterfactuals"):
                try: db_counts[table]=con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                except sqlite3.Error: db_counts[table]=None; errors.append(f"missing table: {table}")
            try:
                cross_edge_violations=con.execute("""SELECT COUNT(*) FROM events e
                  LEFT JOIN nodes s ON s.society=e.society AND s.node_id=e.source_node
                  LEFT JOIN nodes t ON t.society=e.society AND t.node_id=e.target_node
                  WHERE s.node_id IS NULL OR (e.target_node IS NOT NULL AND t.node_id IS NULL)""").fetchone()[0]
                raw_human_content_count=con.execute("SELECT COUNT(*) FROM events WHERE society='human' AND content IS NOT NULL AND length(content)>0").fetchone()[0]
                bad_names=con.execute("SELECT COUNT(*) FROM nodes WHERE (society='human' AND node_id NOT LIKE 'human_%') OR (society='ai' AND node_id NOT LIKE 'ai_%')").fetchone()[0]
                if bad_names: errors.append(f"{bad_names} node IDs violate society namespace prefixes")
            except sqlite3.Error as exc: errors.append(f"could not audit edge isolation: {exc}")
        finally: con.close()
    if fk_violations: errors.append(f"SQLite foreign-key violations: {len(fk_violations)}")
    if cross_edge_violations: errors.append(f"broken or cross-society edge endpoints: {cross_edge_violations}")
    artifacts=summary.get("artifacts",{})
    required=["human_metrics.csv","ai_metrics.csv","comparison_metrics.csv","controlled_injection_events.csv","mitigation_counterfactuals.csv","counterfactual_dual_accounting_detail.csv","counterfactual_dual_accounting_summary.json","timeline.json","human_anomaly_annotation_template.csv","annotation_sampling_frame.csv","blinded_review_evidence.csv"]
    artifact_status={}
    for name in required:
        p=run_dir/name; artifact_status[name]={"exists":p.is_file(),"bytes":p.stat().st_size if p.exists() else 0}
        if not p.is_file(): errors.append(f"required artifact missing: {name}")
    # Reviewer-facing files must be separated from analyst-only labels and detector outputs.
    review_rows=read_csv(run_dir/"human_anomaly_annotation_template.csv")
    evidence_rows=read_csv(run_dir/"blinded_review_evidence.csv")
    reviewer_forbidden={"internal_signal_flag","cross_society_divergence_flag","controlled_injection_window_label",
                        "injection_family","flagged","score","prediction","anomaly_prediction","controlled_window_label"}
    if review_rows:
        exposed=sorted(reviewer_forbidden.intersection(review_rows[0].keys()))
        if exposed: errors.append("blinded annotation template exposes analyst-only fields: "+", ".join(exposed))
    if evidence_rows:
        exposed=sorted(reviewer_forbidden.intersection(evidence_rows[0].keys()))
        if exposed: errors.append("blinded reviewer evidence exposes analyst-only fields: "+", ".join(exposed))
        evidence_cases={row.get("review_case_id") for row in evidence_rows if row.get("review_case_id")}
        missing_evidence=[row.get("review_case_id") for row in review_rows if row.get("review_case_id") and int(row.get("evidence_record_count") or 0)>0 and row.get("review_case_id") not in evidence_cases]
        if missing_evidence: errors.append(f"review cases reference missing blinded evidence: {len(missing_evidence)}")
    frame_rows=read_csv(run_dir/"annotation_sampling_frame.csv")
    if frame_rows or review_rows:
        errors.extend(_annotation_case_alignment_errors(frame_rows, review_rows))
    human_rows=read_csv(run_dir/"human_metrics.csv"); ai_rows=read_csv(run_dir/"ai_metrics.csv")
    if not human_rows or not ai_rows: errors.append("human/AI metrics CSV has no data rows")
    if len(human_rows)!=len(ai_rows): errors.append("human and AI metric window counts differ")
    inj=read_csv(run_dir/"controlled_injection_events.csv")
    observed={r.get("family") for r in inj if r.get("family")}
    injected_windows=int(summary.get("counts",{}).get("controlled_injected_windows",0) or 0)
    repeats=int(summary.get("configuration",{}).get("injections_per_family",0) or 0)
    missing=sorted(EXPECTED-observed) if repeats>0 else []
    metric_families={r.get("injection_family") for r in ai_rows if r.get("injection_family")}
    missing_metric_families=sorted(EXPECTED-metric_families) if repeats>0 else []
    if repeats>0 and missing:
        errors.append("controlled injection event coverage missing: "+", ".join(missing))
    if repeats>0 and missing_metric_families:
        errors.append("controlled injection scheduled-window coverage missing: "+", ".join(missing_metric_families))
    observed_counts=Counter(r.get("family") for r in inj if r.get("family"))
    expected_windows={fam:repeats for fam in EXPECTED} if repeats>0 else {}
    per_family_window_counts=Counter(r.get("injection_family") for r in ai_rows if r.get("injection_family"))
    if repeats>0:
        under=[f"{fam}: {per_family_window_counts.get(fam,0)}/{repeats}" for fam in sorted(EXPECTED) if per_family_window_counts.get(fam,0)<repeats]
        if under: errors.append("injection-window repetition coverage below requested repeats: "+", ".join(under))
    if repeats==0: warnings.append("controlled synthetic injection was explicitly disabled; detector quality is not evaluated against injection truth")
    controlled=summary.get("controlled_injection_evaluation",{}).get("overall",{})
    if controlled and controlled.get("false_positive_rate") is None: warnings.append("synthetic controlled-injection FPR is undefined for this run")
    if not summary.get("validity_contract",{}).get("human_native_anomaly_labels_available",False): warnings.append("native human anomaly labels unavailable; human truth-dependent precision/recall is blocked")
    if not summary.get("validity_contract",{}).get("observed_mitigation_outcomes_available",False): warnings.append("mitigations are graph-copy counterfactuals; observed outcomes unavailable")
    if raw_human_content_count not in (None,0) and not summary.get("configuration",{}).get("store_human_text",False): errors.append("human raw content exists in DB despite store_human_text=false")
    report={"schema_version":"dual_society_evidence_audit_v1.5","run_id":summary.get("run_id"),"run_dir":str(run_dir),
            "status":"FAILED_INTEGRITY" if errors else "PASS_INTEGRITY_REVIEW_REQUIRED","integrity_pass":not errors,"errors":errors,"warnings":warnings,
            "db_counts":db_counts,"sqlite_foreign_key_violations":fk_violations,"cross_society_endpoint_violations":cross_edge_violations,
            "human_text_rows_stored":raw_human_content_count,"window_counts":{"human":len(human_rows),"ai":len(ai_rows)},
            "controlled_injection":{"requested_repeats_per_family":repeats,"injected_windows":injected_windows,"observed_families":sorted(observed),"missing_families":missing,
                                    "event_row_counts_by_family":dict(observed_counts),"scheduled_window_counts_by_family":dict(per_family_window_counts),"missing_scheduled_window_families":missing_metric_families,
                                    "precision":controlled.get("precision"),"recall":controlled.get("recall"),"fpr":controlled.get("false_positive_rate"),
                                    "label_scope":"controlled synthetic injection windows only"},
            "artifacts":artifact_status,"native_human_ground_truth_available":bool(summary.get("validity_contract",{}).get("human_native_anomaly_labels_available")),
            "confirmatory_holdout_touched":bool(summary.get("validity_contract",{}).get("confirmatory_holdout_touched",False)),
            "scientific_interpretation":"Integrity pass is not a scientific validation pass. Divergence flags are not ground truth; use blinded annotation and independent data for human anomaly validity."}
    out=run_dir/"dual_society_evidence_audit.json"; out.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir',required=True); args=p.parse_args(argv)
    try: result=audit(Path(args.run_dir))
    except Exception as exc:
        print(json.dumps({"status":"AUDIT_ERROR","error":f"{type(exc).__name__}: {exc}"},indent=2)); return 2
    print(json.dumps(result,indent=2,default=str)); return 0 if result["integrity_pass"] else 1
if __name__=='__main__': raise SystemExit(main())
