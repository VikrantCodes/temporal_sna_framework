from __future__ import annotations
import math
from collections import defaultdict
from .metrics import paired_block_bootstrap_ci

COMPARE_METRICS = ["communication_reciprocity", "communication_pagerank_gini", "communication_density", "communication_clustering", "communication_modularity"]

def _finite(x): return x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))

def compute_divergence(human_metrics: list[dict], ai_metrics: list[dict], *, warmup: int=5, threshold: float=2.0) -> tuple[list[dict], list[dict]]:
    by_h={int(x["window_id"]):x for x in human_metrics}; by_a={int(x["window_id"]):x for x in ai_metrics}
    history: dict[str,list[float]]=defaultdict(list); comparisons=[]; anomalies=[]
    for wid in sorted(set(by_h)&set(by_a)):
        h,a=by_h[wid],by_a[wid]
        for metric in COMPARE_METRICS:
            hv=h.get(metric); av=a.get(metric)
            if not (_finite(hv) and _finite(av)):
                comparisons.append({"window_id":wid,"metric":metric,"human_value":hv,"ai_value":av,"difference_ai_minus_human":None,
                                   "prior_mean":None,"prior_sd":None,"z_score":None,"is_divergence_anomaly":False,
                                   "comparison_status":"not_comparable_missing_metric"})
                continue
            d=float(av)-float(hv); prev=history[metric]
            if len(prev)<warmup:
                row={"window_id":wid,"metric":metric,"human_value":hv,"ai_value":av,"difference_ai_minus_human":d,
                     "prior_mean":None,"prior_sd":None,"z_score":None,"is_divergence_anomaly":False,
                     "comparison_status":"warmup_insufficient_history"}
            else:
                m=sum(prev)/len(prev); sd=(sum((x-m)**2 for x in prev)/len(prev))**0.5
                # A floor prevents zero-variance histories from creating division-by-zero or silent z=0.
                floor=0.01 if metric in {"communication_reciprocity","communication_pagerank_gini","communication_density","communication_clustering","communication_modularity"} else 1e-6
                z=(d-m)/max(sd,floor)
                flagged=abs(z)>=threshold
                row={"window_id":wid,"metric":metric,"human_value":hv,"ai_value":av,"difference_ai_minus_human":d,
                     "prior_mean":m,"prior_sd":sd,"z_score":z,"is_divergence_anomaly":flagged,
                     "comparison_status":"flagged_exploratory_divergence" if flagged else "compared_no_flag"}
                if flagged:
                    anomalies.append({"window_id":wid,"society":"cross_society","detector":"rolling_paired_divergence_v1","metric":metric,
                                      "score":z,"threshold":threshold,"human_value":hv,"ai_value":av,"difference":d,
                                      "label_scope":"unsupervised_statistical_signal_not_ground_truth","controlled_injection_truth":None,
                                      "action_required":"review_evidence_before_interpreting"})
            comparisons.append(row)
            # Current difference enters history only after this window's score is computed (no look-ahead).
            history[metric].append(d)
    return comparisons, anomalies

def summarize_paired_metrics(human_metrics: list[dict], ai_metrics: list[dict], *, replicates: int=1000, seed: int=1701) -> dict:
    h={int(x["window_id"]):x for x in human_metrics}; a={int(x["window_id"]):x for x in ai_metrics}
    out={}
    for metric in ["communication_reciprocity","communication_pagerank_gini","communication_density","communication_clustering","communication_modularity","negative_ratio","sentiment_mean"]:
        diffs=[]; n_h=0; n_a=0
        for wid in sorted(set(h)&set(a)):
            hv=h[wid].get(metric); av=a[wid].get(metric)
            n_h += _finite(hv); n_a += _finite(av)
            if _finite(hv) and _finite(av): diffs.append(float(av)-float(hv))
        if metric in {"negative_ratio","sentiment_mean"} and (n_h==0 or n_a==0):
            out[metric]={"status":"blocked_missing_comparable_text","human_finite_windows":n_h,"ai_finite_windows":n_a,"n_pairs":len(diffs)}
        else:
            out[metric]={**paired_block_bootstrap_ci(diffs,replicates=replicates,seed=seed+len(metric)),"metric":metric,
                         "difference_definition":"AI minus human","interpretation":"observational paired difference; not causality"}
    return out
