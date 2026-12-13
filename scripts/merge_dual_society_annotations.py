#!/usr/bin/env python3
"""Merge separate, independently completed reviewer packets into the analyst template."""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
LABELS={"", "anomaly", "not_anomaly", "uncertain"}

def read_rows(path):
    with Path(path).open("r",encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))

def write_rows(path, rows, fields):
    with Path(path).open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviewer-1",required=True); p.add_argument("--reviewer-2",required=True); p.add_argument("--run-dir",required=True)
    args=p.parse_args(argv); root=Path(args.run_dir).resolve()
    template_path=root/"human_anomaly_annotation_template.csv"
    if not template_path.is_file(): p.error(f"analyst merge template missing: {template_path}")
    template=read_rows(template_path); r1=read_rows(args.reviewer_1); r2=read_rows(args.reviewer_2)
    def keyed(rows, name):
        out={}
        for row in rows:
            key=str(row.get("review_case_id") or "").strip()
            if not key: raise ValueError(f"{name} contains a blank review_case_id")
            if key in out: raise ValueError(f"{name} contains duplicate case ID {key}")
            label=str(row.get("reviewer_label") or "").strip().lower()
            if label not in LABELS: raise ValueError(f"{name} has invalid label {label!r} for case {key}")
            out[key]=row
        return out
    try:
        d1=keyed(r1,"reviewer 1 packet"); d2=keyed(r2,"reviewer 2 packet")
        tkeys={str(row.get("review_case_id") or "").strip() for row in template}
        if set(d1)!=tkeys or set(d2)!=tkeys:
            raise ValueError(f"Each reviewer must return exactly the same {len(tkeys)} assigned case IDs; template={len(tkeys)}, reviewer1={len(d1)}, reviewer2={len(d2)}")
        for row in template:
            key=row["review_case_id"]
            row["reviewer_1_label"]=str(d1[key].get("reviewer_label") or "").strip().lower()
            row["reviewer_1_confidence"]=str(d1[key].get("reviewer_confidence") or "").strip()
            row["reviewer_1_rationale"]=str(d1[key].get("reviewer_rationale") or "").strip()
            row["reviewer_2_label"]=str(d2[key].get("reviewer_label") or "").strip().lower()
            row["reviewer_2_confidence"]=str(d2[key].get("reviewer_confidence") or "").strip()
            row["reviewer_2_rationale"]=str(d2[key].get("reviewer_rationale") or "").strip()
        fields=list(template[0].keys()) if template else ["review_case_id"]
        write_rows(template_path,template,fields)
        print(f"Merged {len(template)} paired reviewer cases into {template_path}; labels remain unknown where either reviewer left a field blank.")
        return 0
    except Exception as exc:
        print(f"ANNOTATION MERGE ERROR: {type(exc).__name__}: {exc}",file=sys.stderr); return 2
if __name__=="__main__": raise SystemExit(main())
