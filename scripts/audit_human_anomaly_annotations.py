#!/usr/bin/env python3
"""Evaluate independent reviewer agreement and optional adjudicated labels; never creates truth labels."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path
LABELS={"anomaly","not_anomaly","uncertain"}

def read_rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def kappa(a,b):
    n=len(a)
    if not n:return None
    labels=sorted(set(a)|set(b)); agree=sum(x==y for x,y in zip(a,b))/n
    pa=Counter(a);pb=Counter(b); pe=sum((pa[l]/n)*(pb[l]/n) for l in labels)
    return None if abs(1-pe)<1e-12 else (agree-pe)/(1-pe)
def confusion(rows,frame):
    look={r.get("review_case_id"):r for r in frame if r.get("review_case_id")}
    y=[]; pred=[]; weights=[]
    for r in rows:
        lab=(r.get("adjudicated_label") or "").strip().lower()
        if lab not in {"anomaly","not_anomaly"}: continue
        fr=look.get(r.get("review_case_id"),{})
        if fr.get("society")!="human": continue
        y.append(1 if lab=="anomaly" else 0)
        pred.append(1 if str(fr.get("internal_signal_flag","" )).lower() in {"true","1","yes"} else 0)
        try: pi=float(fr.get("inclusion_probability","0"))
        except (TypeError,ValueError): pi=0.0
        weights.append((1.0/pi) if pi>0 and pi<=1 else 0.0)
    tp=sum(yy==1 and pp==1 for yy,pp in zip(y,pred)); fp=sum(yy==0 and pp==1 for yy,pp in zip(y,pred)); tn=sum(yy==0 and pp==0 for yy,pp in zip(y,pred)); fn=sum(yy==1 and pp==0 for yy,pp in zip(y,pred))
    wtp=sum(w for yy,pp,w in zip(y,pred,weights) if yy==1 and pp==1)
    wfp=sum(w for yy,pp,w in zip(y,pred,weights) if yy==0 and pp==1)
    wtn=sum(w for yy,pp,w in zip(y,pred,weights) if yy==0 and pp==0)
    wfn=sum(w for yy,pp,w in zip(y,pred,weights) if yy==1 and pp==0)
    return {"n_adjudicated_human_windows":len(y),"tp":tp,"fp":fp,"tn":tn,"fn":fn,
            "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,"false_positive_rate":fp/(fp+tn) if fp+tn else None,
            "design_weighted_estimates":{"weighted_tp":wtp,"weighted_fp":wfp,"weighted_tn":wtn,"weighted_fn":wfn,
                "precision":wtp/(wtp+wfp) if wtp+wfp else None,"recall":wtp/(wtp+wfn) if wtp+wfn else None,
                "f1":2*wtp/(2*wtp+wfp+wfn) if 2*wtp+wfp+wfn else None,
                "false_positive_rate":wfp/(wfp+wtn) if wfp+wtn else None,
                "weighting":"inverse inclusion probability from analyst-only annotation_sampling_frame; exploratory until sampling assumptions and reviewer labels are audited"},
            "scope":"reviewed human structural labels only; not applicable when reviewers did not adjudicate labels"}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--annotations',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--output',default=None);a=p.parse_args(argv)
    rows=read_rows(a.annotations);frame=read_rows(Path(a.run_dir)/"annotation_sampling_frame.csv")
    paired=[r for r in rows if (r.get("reviewer_1_label") or "").strip().lower() in LABELS and (r.get("reviewer_2_label") or "").strip().lower() in LABELS]
    r1=[r["reviewer_1_label"].strip().lower() for r in paired];r2=[r["reviewer_2_label"].strip().lower() for r in paired]
    adj=[r for r in rows if (r.get("adjudicated_label") or "").strip().lower() in LABELS]
    result={"schema_version":"human_anomaly_annotation_audit_v1","status":"ANNOTATIONS_REVIEW_REQUIRED" if not adj else "ANNOTATIONS_AUDITED",
      "rows_in_template":len(rows),"rows_with_adjudicated_labels":len(adj),"two_reviewer_overlap":len(paired),
      "reviewer_raw_agreement":sum(x==y for x,y in zip(r1,r2))/len(paired) if paired else None,"cohens_kappa":kappa(r1,r2) if paired else None,
      "reviewer_1_label_counts":dict(Counter(r1)),"reviewer_2_label_counts":dict(Counter(r2)),
      "adjudicated_label_counts":dict(Counter((r.get("adjudicated_label") or "").strip().lower() for r in adj)),
      "human_detector_agreement":confusion(adj,frame),
      "truth_contract":"Human ground truth is supplied only by recorded independent annotation/adjudication. Empty fields remain unknown; divergence or detector flags are not labels."}
    out=Path(a.output) if a.output else Path(a.run_dir)/"human_anomaly_annotation_audit.json"
    out.write_text(json.dumps(result,indent=2),encoding="utf-8");print(json.dumps(result,indent=2));print(f"Saved: {out}")
    return 0
if __name__=='__main__': raise SystemExit(main())
