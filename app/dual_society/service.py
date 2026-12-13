from __future__ import annotations
import csv, hashlib, json, math, os, platform, random, statistics, sys, time, uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import networkx as nx
from .types import SocialEvent, Stimulus
from .ingest import load_human_events, load_stimuli
from .simulator import simulate_ai_society, LocalLMStudioText, INJECTION_FAMILIES
from .metrics import graph_metrics, core_sna_metrics, _graph, paired_block_bootstrap_ci
from .divergence import compute_divergence, summarize_paired_metrics
from .store import ObservatoryStore
from .sentiment import score_text, summarize_sentiment
from .timeline_context import CausalHumanTimeline

RUN_SCHEMA = "comparative_social_observatory_run_v1.5"

def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat()

def _csv_write(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:
        fields=[]
        for row in rows:
            for k in row:
                if k not in fields: fields.append(k)
    if not fields: fields=["status"]
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for row in rows: writer.writerow({k:(json.dumps(v,sort_keys=True,default=str) if isinstance(v,(dict,list,tuple)) else v) for k,v in row.items()})

def _csv_json_value(v):
    try: return json.dumps(v,sort_keys=True,default=str)
    except Exception: return str(v)

def _internal_anomalies(metric_rows: list[dict], society: str, *, warmup=5, threshold=3.0) -> list[dict]:
    metrics=["event_count","communication_density","communication_reciprocity","communication_pagerank_gini","max_out_degree","communication_clustering"]
    history=defaultdict(list); out=[]
    for row in sorted(metric_rows,key=lambda x:x["window_id"]):
        wid=int(row["window_id"])
        for metric in metrics:
            value=row.get(metric)
            if value is None or not isinstance(value,(float,int)) or not math.isfinite(float(value)): continue
            prev=history[metric]
            if len(prev)>=warmup:
                mean=sum(prev)/len(prev); sd=(sum((x-mean)**2 for x in prev)/len(prev))**0.5
                floor=max(0.01,abs(mean)*0.01)
                z=(float(value)-mean)/max(sd,floor)
                out.append({"window_id":wid,"society":society,"detector":"causal_rolling_z_v1","metric":metric,"score":z,
                            "threshold":threshold,"flagged":abs(z)>=threshold,
                            "label_scope":"statistical_signal_not_ground_truth","controlled_window_label":row.get("controlled_window_label"),
                            "explanation":f"Current {metric} compared with previous {len(prev)} windows only; no future windows in baseline."})
            history[metric].append(float(value))
    return out

def _counterfactual_action(events: list[SocialEvent], action: str) -> tuple[list[SocialEvent], str | None, int, int]:
    g=_graph(events,False)
    original_edge_count=g.number_of_edges()
    if original_edge_count == 0: return events[:], None, 0, 0
    out_degrees=dict(g.out_degree())
    target=max(out_degrees,key=lambda n:(out_degrees[n],str(n)))
    modified=g.copy()
    if action=="RATE_LIMIT_TOP_ACTOR":
        nbrs=sorted(modified.successors(target),key=lambda n:(-modified[target][n].get("weight",1),str(n)))
        for v in nbrs[2:]: modified.remove_edge(target,v)
    elif action=="QUARANTINE_TOP_ACTOR":
        modified.remove_edges_from(list(modified.in_edges(target)))
        modified.remove_edges_from(list(modified.out_edges(target)))
    elif action=="CASCADE_TRUNCATE":
        # Copy-only bounded BFS: retain descendants reachable within depth 2 from highest-outdegree seed.
        keep={(target, v) for v in modified.successors(target)}
        seen={target}; frontier={target}
        for depth in range(2):
            nxt=set()
            for u in frontier:
                for v in modified.successors(u):
                    keep.add((u,v))
                    if v not in seen: nxt.add(v); seen.add(v)
            frontier=nxt
        modified.remove_edges_from([(u,v) for u,v in list(modified.edges()) if (u,v) not in keep and u in seen])
    remaining=set(modified.edges())
    filtered=[e for e in events if e.target_node is None or (e.source_node,e.target_node) in remaining]
    return filtered,target,original_edge_count,modified.number_of_edges()

def _distance(a: dict, b: dict, metrics=("communication_reciprocity","communication_pagerank_gini","communication_density","communication_clustering","communication_modularity")) -> float | None:
    ds=[]
    for m in metrics:
        x,y=a.get(m),b.get(m)
        if isinstance(x,(float,int)) and isinstance(y,(float,int)) and math.isfinite(float(x)) and math.isfinite(float(y)):
            ds.append(abs(float(x)-float(y)))
    return sum(ds)/len(ds) if ds else None

def _make_mitigations(windows_to_check: set[tuple[int,str,str]], event_groups: dict[tuple[str,int],list[SocialEvent]], metrics_lookup: dict[tuple[str,int],dict], window_starts: list[float], window_seconds: int) -> list[dict]:
    result=[]; actions=["RATE_LIMIT_TOP_ACTOR","QUARANTINE_TOP_ACTOR","CASCADE_TRUNCATE"]
    seen=set()
    for wid,society,trigger in sorted(windows_to_check):
        key=(wid,society,trigger)
        if key in seen: continue
        seen.add(key)
        events=event_groups.get((society,wid),[])
        partner="human" if society=="ai" else "ai"
        baseline=metrics_lookup.get((society,wid),{})
        ref=metrics_lookup.get((partner,wid),{})
        before=_distance(baseline,ref)
        if not events or before is None: continue
        original_edge_events=sum(e.target_node is not None for e in events)
        original_unique_edges=_graph(events).number_of_edges()
        for action in actions:
            filtered,target,edge_before,edge_after=_counterfactual_action(events,action)
            after_m=graph_metrics(filtered)
            after=_distance(after_m,ref)
            edge_ratio=(edge_after/edge_before) if edge_before else 1.0
            filtered_edge_events=sum(e.target_node is not None for e in filtered)
            event_ratio=(filtered_edge_events/original_edge_events) if original_edge_events else 1.0
            raw=after is not None and after < before - 1e-12
            relative_gain=(before-after)/max(before,0.01) if after is not None else None
            strict=bool(raw and relative_gain is not None and relative_gain>=0.05 and edge_ratio>=0.80 and event_ratio>=0.80)
            result.append({"window_id":wid,"society":society,"trigger":trigger,"action":action,"target_node":target,
                           "before_divergence_score":before,"after_divergence_score":after,"relative_score_reduction":relative_gain,
                           "edge_retention_ratio":edge_ratio,"event_retention_ratio":event_ratio,
                           "raw_accepted":bool(raw),"strict_accepted":strict,"graph_copy_only":True,"executed":False,"observed_outcome":False,
                           "details":{"original_unique_edges":original_unique_edges,"edges_after":edge_after,"original_edge_events":original_edge_events,
                                      "edge_events_after":filtered_edge_events,"graph_copy_only":True,
                                      "interpretation":"counterfactual structural proxy; not observed real-world harm reduction"}})
    return result

def _confusion(labels: list[int], preds: list[int]) -> dict:
    tp=sum(y==1 and p==1 for y,p in zip(labels,preds)); fp=sum(y==0 and p==1 for y,p in zip(labels,preds))
    tn=sum(y==0 and p==0 for y,p in zip(labels,preds)); fn=sum(y==1 and p==0 for y,p in zip(labels,preds))
    return {"tp":tp,"fp":fp,"tn":tn,"fn":fn,"precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "false_positive_rate":fp/(fp+tn) if fp+tn else None,
            "label_scope":"controlled synthetic injection windows only; not native anomaly ground truth"}

def _cascade_summary(events: list[SocialEvent]) -> dict:
    grouped=defaultdict(list)
    for e in events:
        tid=e.metadata.get("thread_id")
        if tid:
            actor=e.metadata.get("actor_node_id") or e.target_node or e.source_node
            grouped[str(tid)].append((float(e.timestamp_epoch),str(actor),e.stimulus_id))
    cascades=[]
    for tid,rows in grouped.items():
        rows.sort(); unique=[]; seen=set()
        for ts,actor,stim in rows:
            if actor not in seen: seen.add(actor); unique.append((ts,actor,stim))
        if len(unique)<2: continue
        first=unique[0][0]; last=unique[-1][0]; half_n=max(1,math.ceil(len(unique)/2)); t_half=unique[half_n-1][0]-first
        stim_ids=[x[2] for x in unique if x[2]]
        cascades.append({"thread_id":tid,"unique_actors":len(unique),"event_count":len(rows),"duration_seconds":max(0,last-first),
                         "time_to_half_unique_actors_seconds":max(0,t_half),"actors_per_minute":len(unique)/max((last-first)/60,1/60),
                         "stimulus_id":Counter(stim_ids).most_common(1)[0][0] if stim_ids else None})
    def med(rows,key):
        vals=sorted(float(r[key]) for r in rows if r.get(key) is not None)
        if not vals:return None
        n=len(vals);return vals[n//2] if n%2 else (vals[n//2-1]+vals[n//2])/2
    by_stim=defaultdict(list)
    for c in cascades:
        if c.get("stimulus_id"): by_stim[c["stimulus_id"]].append(c)
    return {"status":"available" if cascades else "blocked_no_thread_or_cascade_metadata","cascade_count":len(cascades),
            "median_unique_actors":med(cascades,"unique_actors"),"median_duration_seconds":med(cascades,"duration_seconds"),
            "median_time_to_half_unique_actors_seconds":med(cascades,"time_to_half_unique_actors_seconds"),
            "median_actors_per_minute":med(cascades,"actors_per_minute"),"per_cascade":cascades,
            "per_stimulus":{sid:{"cascade_count":len(rows),"median_time_to_half_unique_actors_seconds":med(rows,"time_to_half_unique_actors_seconds"),
                                  "median_actors_per_minute":med(rows,"actors_per_minute")} for sid,rows in by_stim.items()}}


def _compare_cascades(human_summary: dict, ai_summary: dict, stimulus_alignment: str) -> dict:
    human=human_summary.get("per_stimulus",{}); ai=ai_summary.get("per_stimulus",{})
    shared=sorted(set(human)&set(ai))
    if stimulus_alignment!="record_linked_ids_present_same_window" or not shared:
        return {"status":"blocked_not_record_linked_or_no_shared_stimulus_cascades","shared_stimulus_ids":[],
                "claim_scope":"descriptive metrics only; cascade definitions and collection processes may differ"}
    rows=[]
    for sid in shared:
        h=human[sid]; a=ai[sid]
        ht=h.get("median_time_to_half_unique_actors_seconds"); at=a.get("median_time_to_half_unique_actors_seconds")
        rows.append({"stimulus_id":sid,"human_cascade_count":h.get("cascade_count"),"ai_cascade_count":a.get("cascade_count"),
                     "human_median_time_to_half_seconds":ht,"ai_median_time_to_half_seconds":at,
                     "ai_minus_human_time_to_half_seconds":(at-ht) if isinstance(at,(int,float)) and isinstance(ht,(int,float)) else None})
    return {"status":"available_record_linked_descriptive" if any(r["ai_minus_human_time_to_half_seconds"] is not None for r in rows) else "blocked_missing_cascade_times",
            "shared_stimulus_ids":shared,"per_stimulus":rows,
            "claim_scope":"descriptive comparison only; social platform exposure, sampling and cascade definitions must be checked before inference"}


def _topic_divergence_summary(divergence_rows: list[dict], ai_window_labels: dict[int,dict], exact_windows: set[int], stimulus_by_id: dict[str,Stimulus], alignment: str) -> dict:
    if alignment!="record_linked_ids_present_same_window" or not exact_windows:
        return {"status":"blocked_not_record_linked","topics":[],"claim_scope":"divergence scores are not anomaly ground truth"}
    by_topic=defaultdict(list)
    for row in divergence_rows:
        wid=int(row["window_id"])
        if wid not in exact_windows: continue
        sid=ai_window_labels.get(wid,{}).get("stimulus_id")
        stim=stimulus_by_id.get(sid)
        if not stim or not stim.topic: continue
        by_topic[stim.topic].append(row)
    topics=[{"topic":topic,"divergence_signal_count":len(rows),"distinct_windows":len({int(r["window_id"]) for r in rows}),
             "metrics_flagged":dict(Counter(str(r["metric"]) for r in rows)),"interpretation":"exploratory signal counts, not topic-level ground truth or causal explanation"}
            for topic,rows in sorted(by_topic.items())]
    has_topic=any(stimulus_by_id.get(ai_window_labels.get(int(row["window_id"]),{}).get("stimulus_id")) and
                  stimulus_by_id[ai_window_labels[int(row["window_id"])]["stimulus_id"]].topic
                  for row in divergence_rows if int(row["window_id"]) in exact_windows)
    return {"status":("available_record_linked_exploratory" if topics else
                      "available_record_linked_no_signals" if has_topic else "blocked_missing_topic_metadata"),
            "topics":topics,"claim_scope":"Divergence signals are heuristic flags; this table does not establish that a topic caused anomalous behavior."}


def run_observatory(*, human_data: str | Path, output_root: str | Path = "research_runs/comparative_social_observatory",
                    fmt: str="auto", source_col: str="source", target_col: str="target", timestamp_col: str="timestamp",
                    type_col: str | None="interaction_type", text_col: str | None="text", stimulus_col: str | None="stimulus_id",
                    topic_col: str | None="topic", timestamp_unit: str="auto", store_human_text: bool=False,
                    author_col: str="author_id", comment_id_col: str="comment_id", parent_id_col: str="parent_id", thread_id_col: str="thread_id",
                    stimuli_file: str | Path | None=None, stimulus_timestamp_col: str="timestamp", stimulus_headline_col: str="headline",
                    stimulus_id_col: str="stimulus_id", stimulus_topic_col: str="topic", window_minutes: int=360,
                    seed: int=1701, agents: int=80, events_per_window: int | None=None, max_spawned_agents: int=20, spawn_every_windows: int=36,
                    injections_per_family: int=2, divergence_threshold: float=2.0, internal_z_threshold: float=3.0,
                    warmup_windows: int=5, bootstrap_samples: int=1000, annotation_sample_size: int=100, lm_model: str | None=None,
                    lm_base_url: str="http://127.0.0.1:1234", llm_every_n_windows: int=12,
                    conditioning_mode: str="isolated", context_window_hours: float=6.0, pseudonym_salt: bytes | None = None) -> dict:
    start_wall=time.time()
    if window_minutes <= 0: raise ValueError("window_minutes must be positive")
    if conditioning_mode not in {"isolated", "timeline_conditioned"}: raise ValueError("conditioning_mode must be isolated or timeline_conditioned")
    if context_window_hours <= 0: raise ValueError("context_window_hours must be positive")
    human, provenance=load_human_events(human_data,fmt=fmt,source_col=source_col,target_col=target_col,timestamp_col=timestamp_col,
        type_col=type_col,text_col=text_col,stimulus_col=stimulus_col,topic_col=topic_col,timestamp_unit=timestamp_unit,store_text=store_human_text,
        author_col=author_col,comment_id_col=comment_id_col,parent_id_col=parent_id_col,thread_id_col=thread_id_col,
        pseudonym_salt=pseudonym_salt)
    provenance["pseudonymization_scope"] = ("shared_ephemeral_within_paired_comparison" if pseudonym_salt is not None else "per_run_ephemeral")
    provenance["pseudonym_salt_persisted"] = False
    stimuli=load_stimuli(stimuli_file,timestamp_col=stimulus_timestamp_col,headline_col=stimulus_headline_col,id_col=stimulus_id_col,
                         topic_col=stimulus_topic_col,timestamp_unit=timestamp_unit)
    provided_stimuli=list(stimuli)
    width=window_minutes*60
    origin=math.floor(min(e.timestamp_epoch for e in human)/width)*width
    last=max(e.timestamp_epoch for e in human)
    n_windows=int(math.floor((last-origin)/width))+1
    if n_windows < 3: raise ValueError(f"Only {n_windows} temporal windows in human input; need >=3 and preferably >=30. Check timestamp unit/columns.")
    starts=[origin+i*width for i in range(n_windows)]
    human_groups=defaultdict(list); human_nodes={}
    exact_stimulus_rows=0
    for e in human:
        wid=min(n_windows-1,max(0,int((e.timestamp_epoch-origin)//width)))
        if e.stimulus_id: exact_stimulus_rows+=1
        human_metadata={**e.metadata,"source_row":e.source_row,"human_label_scope":"unknown_without_annotation",
                        "text_retained":bool(store_human_text),"source_dataset_row_id_not_exported":True}
        social=SocialEvent("human",e.event_id,e.timestamp_epoch,wid,e.source_node,e.target_node,e.event_type,e.text,e.stimulus_id,e.topic,
                           None,None,None,e.sentiment,human_metadata)
        human_groups[wid].append(social)
        human_nodes[e.source_node]={"node_id":e.source_node,"role":"historical_human_participant","created_window":wid,"spawned":False,"spawner_id":None,"cohort":"historical_human"}
        if e.target_node:
            human_nodes[e.target_node]={"node_id":e.target_node,"role":"historical_human_participant","created_window":wid,"spawned":False,"spawner_id":None,"cohort":"historical_human"}
    # Add any stimulus IDs cited by human event records but absent from the supplied stimulus catalog as unresolved placeholders;
    # their existence is explicitly marked and never interpreted as a verified common headline.
    stimulus_ids={s.stimulus_id for s in provided_stimuli}
    unresolved={e.stimulus_id for evs in human_groups.values() for e in evs if e.stimulus_id and e.stimulus_id not in stimulus_ids}
    for sid in sorted(unresolved): stimuli.append(Stimulus(sid,origin,f"[UNRESOLVED STIMULUS ID: {sid}]",None,"unresolved_human_event_reference"))
    stimuli.sort(key=lambda s:(s.timestamp_epoch,s.stimulus_id))
    llm_client=None; llm_init_error=None
    if lm_model and llm_every_n_windows>0:
        try: llm_client=LocalLMStudioText(lm_base_url,lm_model)
        except Exception as exc: llm_init_error=f"{type(exc).__name__}: {exc}"
    human_timeline = CausalHumanTimeline(human, lookback_seconds=int(context_window_hours * 3600)) if conditioning_mode == "timeline_conditioned" else None
    ai_events, ai_nodes, ai_window_labels=simulate_ai_society(starts,width,provided_stimuli,seed=seed,agent_count=agents,events_per_window=events_per_window,
        max_spawned_agents=max_spawned_agents,spawn_every_windows=spawn_every_windows,injections_per_family=injections_per_family,
        llm_client=llm_client,llm_every_n_windows=llm_every_n_windows,
        conditioning_mode=conditioning_mode,
        human_context_provider=human_timeline if conditioning_mode == "timeline_conditioned" else None,
        warmup_windows=warmup_windows)
    ai_groups=defaultdict(list)
    for e in ai_events: ai_groups[e.window_id].append(e)
    human_metrics=[]; ai_metrics=[]; metric_lookup={}; cum_nodes={"human":set(),"ai":set()};cum_edges={"human":set(),"ai":set()}
    human_raw_stim_ids={e.stimulus_id for evs in human_groups.values() for e in evs if e.stimulus_id}
    stimulus_catalog_ids={s.stimulus_id for s in provided_stimuli}
    human_stimulus_ids_by_window={w:{e.stimulus_id for e in evs if e.stimulus_id} for w,evs in human_groups.items()}
    exact_matched_windows={w for w in range(n_windows)
        if ai_window_labels.get(w,{}).get("stimulus_id")
        and ai_window_labels.get(w,{}).get("stimulus_id") in human_stimulus_ids_by_window.get(w,set())
        and ai_window_labels.get(w,{}).get("stimulus_id") in stimulus_catalog_ids}
    if exact_matched_windows:
        stimulus_alignment="record_linked_ids_present_same_window"
    elif human_raw_stim_ids & stimulus_catalog_ids:
        stimulus_alignment="record_linked_ids_present_but_no_same_window_match"
    elif provided_stimuli:
        stimulus_alignment="temporal_cooccurrence_only_not_proven_reaction"
    else:
        stimulus_alignment="historical_activity_only_no_news_headlines"
    for society,groups,out_rows in [("human",human_groups,human_metrics),("ai",ai_groups,ai_metrics)]:
        for wid,start in enumerate(starts):
            evs=groups.get(wid,[])
            for e in evs:
                cum_nodes[society].add(e.source_node)
                if e.target_node:
                    cum_nodes[society].add(e.target_node); cum_edges[society].add((e.source_node,e.target_node))
            m=graph_metrics(evs,cumulative_nodes=len(cum_nodes[society]),cumulative_edges=len(cum_edges[society]))
            m.update(core_sna_metrics(evs,window_id=wid,start_epoch=start,end_epoch=start+width))
            m.update({"society":society,"window_id":wid,"window_start_epoch":start,"window_end_epoch":start+width,
                      "window_start_utc":_iso(start),"window_end_utc":_iso(start+width),"stimulus_alignment":stimulus_alignment})
            if society=="ai":
                lab=ai_window_labels.get(wid,{"controlled_window_label":0,"injection_family":None})
                m.update(lab)
                m["record_linked_stimulus_match"] = wid in exact_matched_windows
            else:
                ids=sorted({e.stimulus_id for e in evs if e.stimulus_id})
                topics=sorted({e.topic for e in evs if e.topic})
                m.update({"controlled_window_label":None,"injection_family":None,
                          "source_stimulus_ids":ids,"source_topics":topics,
                          "record_linked_stimulus_match":wid in exact_matched_windows})
            out_rows.append(m); metric_lookup[(society,wid)]=m
    comparisons, divergence_anomalies=compute_divergence(human_metrics,ai_metrics,warmup=warmup_windows,threshold=divergence_threshold)
    internal_ai=_internal_anomalies(ai_metrics,"ai",warmup=warmup_windows,threshold=internal_z_threshold)
    internal_human=_internal_anomalies(human_metrics,"human",warmup=warmup_windows,threshold=internal_z_threshold)
    # Make one binary AI internal flag per window for controlled synthetic injection evaluation.
    ai_flags=Counter(x["window_id"] for x in internal_ai if x["flagged"])
    labels=[int(ai_window_labels.get(w,{}).get("controlled_window_label",0)) for w in range(n_windows)]
    preds=[int(ai_flags.get(w,0)>0) for w in range(n_windows)]
    synthetic_eval=_confusion(labels,preds)
    injection_records=[]
    for e in ai_events:
        if e.controlled_injection_label == 1:
            injection_records.append({"event_id":e.event_id,"window_id":e.window_id,"timestamp_utc":e.timestamp_iso,"family":e.injection_family,
                "source_node":e.source_node,"target_node":e.target_node,"simulated_operator_id":e.simulated_operator_id,
                "controlled_injection_label":1,"label_scope":"generator-known synthetic structural pattern only"})
    paired=summarize_paired_metrics(human_metrics,ai_metrics,replicates=bootstrap_samples,seed=seed)
    # Content comparisons are restricted to human/AI events carrying the same supplied stimulus ID
    # in the same replay window. Timestamp coincidence alone is insufficient for sentiment claims.
    matched_sentiment_pairs=[]
    sentiment_human_events=0
    sentiment_ai_events=0
    for wid in sorted(exact_matched_windows):
        sid=ai_window_labels.get(wid,{}).get("stimulus_id")
        hs=[e.sentiment for e in human_groups.get(wid,[]) if e.stimulus_id==sid and e.sentiment is not None]
        ais=[e.sentiment for e in ai_groups.get(wid,[]) if e.stimulus_id==sid and e.sentiment is not None]
        sentiment_human_events += len(hs); sentiment_ai_events += len(ais)
        if hs and ais:
            matched_sentiment_pairs.append({"window_id":wid,"stimulus_id":sid,
                "human_negative_ratio":sum(x<0 for x in hs)/len(hs),"ai_negative_ratio":sum(x<0 for x in ais)/len(ais),
                "human_sentiment_mean":sum(hs)/len(hs),"ai_sentiment_mean":sum(ais)/len(ais),
                "human_sentiment_n":len(hs),"ai_sentiment_n":len(ais)})
    if len(matched_sentiment_pairs)>=10:
        for out_key, hkey, akey in [("negative_ratio","human_negative_ratio","ai_negative_ratio"),
                                    ("sentiment_mean","human_sentiment_mean","ai_sentiment_mean")]:
            differences=[float(row[akey])-float(row[hkey]) for row in matched_sentiment_pairs]
            paired[out_key]={**paired_block_bootstrap_ci(differences,replicates=bootstrap_samples,seed=seed+len(out_key)),
                "metric":out_key,"difference_definition":"AI minus human, exact stimulus-ID match within same replay window",
                "status":"available_record_linked_exploratory","matched_window_stimulus_pairs":len(matched_sentiment_pairs),
                "human_event_n":sentiment_human_events,"ai_event_n":sentiment_ai_events,
                "interpretation":"exploratory lexical sentiment only; upstream stimulus IDs are assumed to have valid provenance"}
    else:
        block_status=("blocked_not_record_linked" if not exact_matched_windows else "blocked_insufficient_matched_text_events")
        for out_key in ("negative_ratio","sentiment_mean"):
            paired[out_key]={"status":block_status,"n":len(matched_sentiment_pairs),"ci95_low":None,"ci95_high":None,
                "matched_window_stimulus_pairs":len(matched_sentiment_pairs),"human_event_n":sentiment_human_events,"ai_event_n":sentiment_ai_events,
                "interpretation":"content comparison requires exact shared stimulus IDs and sufficient scored text in both societies"}
    triggers=set()
    for x in internal_ai:
        if x["flagged"]: triggers.add((x["window_id"],"ai","internal_statistical_anomaly"))
    for x in internal_human:
        if x["flagged"]: triggers.add((x["window_id"],"human","internal_statistical_anomaly"))
    for x in divergence_anomalies: triggers.add((x["window_id"],"ai","cross_society_divergence"))
    event_groups={(s,w):rows for s,gr in [("human",human_groups),("ai",ai_groups)] for w,rows in gr.items()}
    mitigations=_make_mitigations(triggers,event_groups,metric_lookup,starts,width)
    raw_accepted_count=sum(bool(row.get("raw_accepted")) for row in mitigations)
    strict_accepted_count=sum(bool(row.get("strict_accepted")) for row in mitigations)
    counterfactual_accounting={
        "schema_version":"dual_society_counterfactual_accounting_v1",
        "n_decisions":len(mitigations),
        "counterfactual_evaluated_count":sum(row.get("before_divergence_score") is not None and row.get("after_divergence_score") is not None for row in mitigations),
        "raw_accepted_count":raw_accepted_count,
        "accepted_without_strict_verification_count":sum(bool(row.get("raw_accepted")) and not bool(row.get("strict_accepted")) for row in mitigations),
        "strict_verified_accept_count":strict_accepted_count,
        "raw_accept_rate":raw_accepted_count/len(mitigations) if mitigations else None,
        "strict_accept_rate_all_decisions":strict_accepted_count/len(mitigations) if mitigations else None,
        "strict_accept_rate_evaluated_only":strict_accepted_count/max(1,sum(row.get("before_divergence_score") is not None and row.get("after_divergence_score") is not None for row in mitigations)) if mitigations else None,
        "graph_copy_only":True,"executed_actions":0,"observed_outcomes":0,
        "interpretation":"raw and strict counts are different estimands; strict graph-copy acceptance is not observed mitigation effectiveness"}
    human_cascades=_cascade_summary([e for rows in human_groups.values() for e in rows])
    ai_cascades=_cascade_summary(ai_events)
    cascade_comparison=_compare_cascades(human_cascades,ai_cascades,stimulus_alignment)
    stimulus_by_id={s.stimulus_id:s for s in provided_stimuli}
    topic_divergence=_topic_divergence_summary(divergence_anomalies,ai_window_labels,exact_matched_windows,stimulus_by_id,stimulus_alignment)
    # Merge anomaly traces. Divergence signals remain distinct from within-society signals and injection truth.
    anomaly_rows=[]
    for x in internal_ai+internal_human:
        x=dict(x); x["controlled_window_label"]=ai_window_labels.get(x["window_id"],{}).get("controlled_window_label") if x["society"]=="ai" else None
        anomaly_rows.append(x)
    for x in divergence_anomalies:
        anomaly_rows.append({"window_id":x["window_id"],"society":"cross_society","detector":x["detector"],"metric":x["metric"],"score":x["score"],
            "threshold":x["threshold"],"flagged":True,"label_scope":x["label_scope"],"controlled_window_label":ai_window_labels.get(x["window_id"],{}).get("controlled_window_label"),
            "explanation":f"AI-human metric difference {x['difference']:.6g}; historical comparison baseline only."})
    confusion_per_family={}
    for family in INJECTION_FAMILIES:
        idx=[w for w in range(n_windows) if ai_window_labels.get(w,{}).get("injection_family")==family]
        confusion_per_family[family]={"injected_windows":len(idx),"detected_windows":sum(preds[w] for w in idx),"missed_windows":sum(not preds[w] for w in idx),
                                      "scope":"per-family coverage only; detection result does not prove real-world anomaly truth"}
    rid=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:6]
    outroot=Path(output_root).expanduser().resolve(); run_dir=outroot/rid; run_dir.mkdir(parents=True,exist_ok=False)
    # SQLite is a sidecar DB; existing framework database and frozen baseline are untouched.
    db=ObservatoryStore(run_dir/"dual_society.sqlite3")
    try:
        db.add_stimuli(stimuli)
        db.add_nodes("human",human_nodes); db.add_nodes("ai",ai_nodes)
        db.add_events([e for rows in human_groups.values() for e in rows],retain_content=store_human_text)
        db.add_events(ai_events,retain_content=True)
        db.add_metrics("human",human_metrics); db.add_metrics("ai",ai_metrics)
        db.add_comparisons(comparisons); db.add_anomalies(anomaly_rows); db.add_mitigations(mitigations)
        meta={"schema_version":RUN_SCHEMA,"run_id":rid,"created_at_utc":datetime.now(timezone.utc).isoformat(),"source_dataset":provenance,
              "stimulus_provenance":{"path":str(Path(stimuli_file).resolve()) if stimuli_file else None,"stimuli_count":len([s for s in stimuli if s.source!="unresolved_human_event_reference"]),
                                     "unresolved_human_stimulus_ids":sorted(unresolved),"alignment_level":stimulus_alignment,
                                     "same_window_matched_stimulus_windows":sorted(exact_matched_windows),
                                     "id_provenance_assumption":"provided IDs are treated as record links only because they match; upstream correctness is not independently verified"},
              "configuration":{"window_minutes":window_minutes,"seed":seed,"initial_ai_agents":agents,"events_per_window":max(8,min(500,agents)) if events_per_window is None else events_per_window,"max_spawned_agents":max_spawned_agents,
                               "spawn_every_windows":spawn_every_windows,"injections_per_family":injections_per_family,"divergence_threshold":divergence_threshold,
                               "internal_z_threshold":internal_z_threshold,"warmup_windows":warmup_windows,"bootstrap_samples":bootstrap_samples,
                               "annotation_sample_size":int(annotation_sample_size),
                               "conditioning_mode":conditioning_mode,"context_window_hours":float(context_window_hours),
                               "lm_model_requested":lm_model,"lm_base_url":lm_base_url,"llm_every_n_windows":llm_every_n_windows,"store_human_text":store_human_text},
              "lm_studio":{"status":"disabled" if not lm_model or llm_every_n_windows<=0 else ("initialized" if llm_client else "initialization_failed_deterministic_fallback"),
                           "model":lm_model,"initialization_error":llm_init_error,"stats":llm_client.stats if llm_client else None,
                           "privacy_contract":("timeline_conditioned: local LM prompt may include only rolling aggregate human event counts/rates, semantic reply fraction/sentiment aggregates and a topic category computed from events strictly earlier than the generated event timestamp; no identifiers, edge list, raw human text or labels are sent" if conditioning_mode == "timeline_conditioned" else "isolated: prompt includes shared headline/stimulus metadata and AI-society state only; no human event counts or human activity counts, identities, edges, comments or metrics are sent")},
              "integration_contract":{"core_sna_engine":"app.sna.SNAEngine executed per society and window; compact network/community/pagerank aggregates exported under core_* fields",
                                      "historical_human_replay":"offline timestamp-preserving, event-level historical input replayed into common fixed-duration bins",
                                      "ai_society":("separate AI-prefixed identities and graph; event-time causal aggregate conditioning from the human timeline; no human identity, edge, event-row or raw-text sharing" if conditioning_mode == "timeline_conditioned" else "separate AI-prefixed identities, role-conditioned action policies, optional local LM Studio text, cross-window stimulus-linked cascade lineage, deterministic spawn lineage; no human context influences AI policy"),
                                      "time_causality":"every AI event uses only stimuli timestamped at or before that event and, in timeline_conditioned mode, human aggregate context strictly earlier than that event; future events in the same window are not exposed",
                                      "database":"separate dual_society.sqlite3; existing framework DB/schema untouched; composite society/node foreign keys prevent cross-society edges"},
              "counts":{"human_events":len(human),"ai_events":len(ai_events),"human_nodes":len(human_nodes),"initial_ai_agents":agents,
                        "final_ai_agents":len(ai_nodes),"ai_spawned_agents":sum(bool(x.get("spawned")) and x.get("cohort")!="controlled_sockpuppet_pattern" for x in ai_nodes.values()),
                        "controlled_sockpuppet_nodes":sum(x.get("cohort")=="controlled_sockpuppet_pattern" for x in ai_nodes.values()),"windows":n_windows,
                        "controlled_injected_windows":sum(v["controlled_window_label"] for v in ai_window_labels.values()),"controlled_injection_events":len(injection_records),
                        "divergence_signals":len(divergence_anomalies),"internal_ai_signals":sum(x["flagged"] for x in internal_ai),
                        "internal_human_signals":sum(x["flagged"] for x in internal_human),"counterfactual_actions_evaluated":len(mitigations)},
              "paired_statistics":paired,"topic_divergence":topic_divergence,"counterfactual_accounting":counterfactual_accounting,
              "cascade_analysis":{"human":{k:v for k,v in human_cascades.items() if k!="per_cascade"},
                                  "ai":{k:v for k,v in ai_cascades.items() if k!="per_cascade"},"comparison":cascade_comparison},
              "controlled_injection_evaluation":{"overall":synthetic_eval,"per_family":confusion_per_family},
              "validity_contract":{"conditioning_mode":conditioning_mode,"human_timeline_context_uses_past_only":True,"no_human_raw_text_or_ids_sent_to_ai_policy":True,
                                   "human_native_anomaly_labels_available":False,"independent_risk_impact_labels_available":False,
                                   "observed_mitigation_outcomes_available":False,"native_labels_required_for_real_human_anomaly_precision_recall":True,
                                   "synthetic_labels_meaning":"Known labels only for controlled generator-added AI structural patterns; not evidence of real social abuse or harm.",
                                   "divergence_signal_meaning":"Statistical deviation from a historical paired metric baseline; not ground truth.",
                                   "sentiment_method":"transparent_offline_lexicon_v1; exploratory only and not equivalent to a validated model",
                                   "clinical_validity":"not applicable to this social-network research target; evaluate construct, criterion, convergent and external validity instead",
                                   "causal_claim_allowed":False,"confirmatory_holdout_touched":False},
              "limitations":["CollegeMsg-like edge data without content do not support sentiment or exact headline-reaction claims.",
                  "Temporal coincidence is not proof that human events were reactions to a supplied news headline.",
                  "Human anomaly labels remain unknown unless blinded independent annotation is supplied.",
                  "Mitigation evaluations are graph-copy counterfactual proxies; no real action was executed and no observed outcome was measured.",
                  "AI role-policy simulation is not proof that every actor uses an LLM. LLM generation applies only on sampled windows when configured.",
                  "Raw event counts are not directly comparable where population size and interaction semantics differ; interpret normalized graph features and report population size.",
                  "Timeline-conditioned AI is a controlled simulation conditioned on past human aggregate context; it is not an independently isolated society. Run the isolated mode as a control arm."],
              "runtime":{"python":sys.version,"platform":platform.platform(),"elapsed_seconds":round(time.time()-start_wall,3),"networkx_version":nx.__version__}}
        db.add_metadata(meta)
    finally: db.close()
    # Flatten metrics and output artifacts as reviewable files.
    _csv_write(run_dir/"human_metrics.csv",human_metrics)
    _csv_write(run_dir/"ai_metrics.csv",ai_metrics)
    action_counts=defaultdict(Counter); first_seen={}; last_seen={}; thread_counts=defaultdict(set); stimulus_counts=defaultdict(set); llm_text_counts=Counter()
    for ev in ai_events:
        actor=ev.metadata.get("actor_node_id") or ev.source_node
        action_counts[actor][ev.event_type] += 1
        first_seen[actor]=min(first_seen.get(actor,float("inf")),float(ev.timestamp_epoch))
        last_seen[actor]=max(last_seen.get(actor,float("-inf")),float(ev.timestamp_epoch))
        if ev.metadata.get("thread_id"): thread_counts[actor].add(str(ev.metadata["thread_id"]))
        if ev.stimulus_id: stimulus_counts[actor].add(str(ev.stimulus_id))
        if ev.metadata.get("llm_generated"): llm_text_counts[actor] += 1
    ai_agent_profiles=[]
    for nid,node in sorted(ai_nodes.items()):
        counts=action_counts[nid]
        ai_agent_profiles.append({"agent_id":nid,"role":node.get("role"),"cohort":node.get("cohort"),
            "created_window":node.get("created_window"),"spawned":bool(node.get("spawned")),"spawner_id":node.get("spawner_id"),
            "events_emitted":sum(counts.values()),"posts":counts.get("post",0),"replies":counts.get("reply",0),
            "mentions":counts.get("mention",0),"shares":counts.get("share",0),"threads_touched":len(thread_counts[nid]),
            "stimuli_touched":len(stimulus_counts[nid]),"llm_generated_text_events":llm_text_counts[nid],
            "first_event_utc":_iso(first_seen[nid]) if nid in first_seen else None,
            "last_event_utc":_iso(last_seen[nid]) if nid in last_seen else None,
            "behavior_scope":"synthetic role-policy simulation; LLM used only for sampled text when enabled"})
    _csv_write(run_dir/"ai_agent_profiles.csv",ai_agent_profiles)
    _csv_write(run_dir/"comparison_metrics.csv",comparisons)
    _csv_write(run_dir/"divergence_events.csv",divergence_anomalies)
    _csv_write(run_dir/"anomaly_signals.csv",anomaly_rows)
    _csv_write(run_dir/"controlled_injection_events.csv",injection_records,fields=["event_id","window_id","timestamp_utc","family","source_node","target_node","simulated_operator_id","controlled_injection_label","label_scope"])
    _csv_write(run_dir/"mitigation_counterfactuals.csv",mitigations)
    _csv_write(run_dir/"counterfactual_dual_accounting_detail.csv",mitigations)
    (run_dir/"counterfactual_dual_accounting_summary.json").write_text(json.dumps(counterfactual_accounting,indent=2,default=str),encoding="utf-8")
    _csv_write(run_dir/"human_cascades.csv",human_cascades["per_cascade"])
    _csv_write(run_dir/"ai_cascades.csv",ai_cascades["per_cascade"])
    _csv_write(run_dir/"paired_stimulus_sentiment.csv",matched_sentiment_pairs)
    _csv_write(run_dir/"topic_divergence_summary.csv",topic_divergence.get("topics",[]))
    # Reviewer packets are sampled deterministically and contain no detector flags, divergence scores,
    # injection labels/families, predictions, or aggregate metric values. The analyst-only sampling frame
    # preserves strata and inclusion probabilities so sampling can be described transparently.
    if annotation_sample_size < 1:
        raise ValueError("annotation_sample_size must be >= 1")
    sample_n=min(int(annotation_sample_size),n_windows)
    per_window_flags={}
    for w in range(n_windows):
        flag_ai=any(x["window_id"]==w and x["flagged"] for x in internal_ai)
        flag_h=any(x["window_id"]==w and x["flagged"] for x in internal_human)
        div=any(x["window_id"]==w for x in divergence_anomalies)
        injected=bool(ai_window_labels.get(w,{}).get("controlled_window_label"))
        per_window_flags[w]={"internal_signal_human":flag_h,"internal_signal_ai":flag_ai,
                             "cross_society_divergence":div,"controlled_injection_window_label":int(injected)}
    signal_windows=[w for w in range(n_windows) if any(per_window_flags[w].values())]
    control_windows=[w for w in range(n_windows) if not any(per_window_flags[w].values())]
    sampler=random.Random(int(seed) ^ 0x5A17)
    sampler.shuffle(signal_windows); sampler.shuffle(control_windows)
    # Fixed, auditable stratified sample allocation. Inclusion probabilities are design probabilities,
    # not the realized selected fraction produced by a post-hoc mixed fill.
    target_signal=min(len(signal_windows),(sample_n+1)//2)
    target_control=min(len(control_windows),sample_n-target_signal)
    remaining=sample_n-target_signal-target_control
    if remaining>0:
        take_signal=min(remaining,len(signal_windows)-target_signal)
        target_signal+=take_signal; remaining-=take_signal
    if remaining>0:
        take_control=min(remaining,len(control_windows)-target_control)
        target_control+=take_control; remaining-=take_control
    if remaining>0:
        raise RuntimeError("annotation sampler could not fill requested sample without replacement")
    selected=set(signal_windows[:target_signal]+control_windows[:target_control])
    selected=sorted(selected)
    selected_signal=target_signal
    selected_control=target_control
    signal_probability=(target_signal/len(signal_windows)) if signal_windows else 0.0
    control_probability=(target_control/len(control_windows)) if control_windows else 0.0
    event_lookup={"human":human_groups,"ai":ai_groups}
    annotation_rows=[]; reviewer_1_rows=[]; reviewer_2_rows=[]; annotation_frame=[]; blinded_evidence=[]
    stimulus_headline_by_id={s.stimulus_id:s.headline for s in provided_stimuli}
    # Reviewer case IDs are opaque; the society/window crosswalk lives only in the analyst frame.
    blind_salt=hashlib.sha256(f"{rid}|{int(seed)^0x5A17}|review-v1.2".encode()).hexdigest()
    case_id_by_pair={}
    for w in selected:
        for society in ("human","ai"):
            opaque=hashlib.sha256(f"{blind_salt}|{society}|{w}".encode()).hexdigest()[:16]
            case_id_by_pair[(society,w)]=f"CASE_{opaque}"
    stimulus_alias_cache={}
    def blind_stimulus_id(stimulus_id):
        if not stimulus_id: return None
        if stimulus_id not in stimulus_alias_cache:
            stimulus_alias_cache[stimulus_id]="stimulus_"+hashlib.sha256(f"{blind_salt}|stimulus|{stimulus_id}".encode()).hexdigest()[:12]
        return stimulus_alias_cache[stimulus_id]
    for w in range(n_windows):
        flags=per_window_flags[w]
        is_selected=w in selected
        stratum="signal_enriched" if any(flags.values()) else "control"
        stratum_size=len(signal_windows) if stratum=="signal_enriched" else len(control_windows)
        stratum_sample_count=selected_signal if stratum=="signal_enriched" else selected_control
        probability=signal_probability if stratum=="signal_enriched" else control_probability
        for society in ("human","ai"):
            case_id=case_id_by_pair.get((society,w),"") if is_selected else ""
            annotation_frame.append({"review_case_id":case_id,"run_id":rid,"society":society,"window_id":w,
                "internal_signal_flag":flags["internal_signal_human"] if society=="human" else flags["internal_signal_ai"],
                "cross_society_divergence_flag":flags["cross_society_divergence"],
                "controlled_injection_window_label":"NOT_APPLICABLE" if society=="human" else flags["controlled_injection_window_label"],
                "injection_family":None if society=="human" else ai_window_labels.get(w,{}).get("injection_family"),
                "sampled_for_review":is_selected,"sampling_stratum":stratum,"stratum_size":stratum_size,
                "stratum_sample_count":stratum_sample_count,"inclusion_probability":round(probability,8),
                "sampling_seed":int(seed)^0x5A17,"review_blinded":True})
            if not is_selected:
                continue
            evs=event_lookup[society].get(w,[])
            # Reversible crosswalk is intentionally not exported: reviewers see only opaque actor/thread IDs.
            raw_nodes=sorted({x for e in evs for x in (e.source_node,e.target_node) if x})
            node_alias={node:"actor_"+hashlib.sha256(f"{blind_salt}|actor|{society}|{node}".encode()).hexdigest()[:12] for node in raw_nodes}
            for idx,e in enumerate(sorted(evs,key=lambda z:(z.timestamp_epoch,z.event_type,z.source_node,str(z.target_node)))):
                linked_headline=None
                expected_sid=ai_window_labels.get(w,{}).get("stimulus_id")
                if w in exact_matched_windows and e.stimulus_id and e.stimulus_id==expected_sid:
                    linked_headline=stimulus_headline_by_id.get(e.stimulus_id)
                thread_raw=e.metadata.get("thread_id")
                thread_alias=("thread_"+hashlib.sha256(f"{blind_salt}|thread|{thread_raw}".encode()).hexdigest()[:12]) if thread_raw else None
                blinded_evidence.append({"review_case_id":case_id,
                    "evidence_record_index":idx,"time_offset_seconds":round(float(e.timestamp_epoch-starts[w]),3),
                    "event_type":e.event_type,"source_actor":node_alias.get(e.source_node),"target_actor":node_alias.get(e.target_node) if e.target_node else None,
                    "thread_id":thread_alias,"stimulus_alias":blind_stimulus_id(e.stimulus_id) if linked_headline else None,
                    "topic":e.topic if linked_headline else None,"headline_context":linked_headline,
                    "content":(e.text if (society=="ai" or store_human_text) else None)})
            common={"review_case_id":case_id,"window_start_utc":_iso(starts[w]),"window_end_utc":_iso(starts[w]+width),
                "evidence_record_count":len(evs),"evidence_pointer":f"blinded_review_evidence.csv#review_case_id={case_id}",
                "annotation_protocol_version":"human_anomaly_review_v1.2_double_blind"}
            # Separate reviewer files prevent one reviewer from seeing the other's labels.
            reviewer_1_rows.append({**common,"reviewer_label":"","reviewer_confidence":"","reviewer_rationale":""})
            reviewer_2_rows.append({**common,"reviewer_label":"","reviewer_confidence":"","reviewer_rationale":""})
            annotation_rows.append({**common,"reviewer_1_label":"","reviewer_1_confidence":"","reviewer_1_rationale":"",
                "reviewer_2_label":"","reviewer_2_confidence":"","reviewer_2_rationale":"",
                "adjudicated_label":"","adjudicator_rationale":""})
    # The merged analyst template intentionally omits society/window ID. Use the analyst-only frame for crosswalk.
    reviewer_fields=["review_case_id","window_start_utc","window_end_utc","evidence_record_count","evidence_pointer",
                     "annotation_protocol_version","reviewer_label","reviewer_confidence","reviewer_rationale"]
    _csv_write(run_dir/"reviewer_1_packet.csv",reviewer_1_rows,fields=reviewer_fields)
    _csv_write(run_dir/"reviewer_2_packet.csv",reviewer_2_rows,fields=reviewer_fields)
    _csv_write(run_dir/"human_anomaly_annotation_template.csv",annotation_rows,
        fields=["review_case_id","window_start_utc","window_end_utc","evidence_record_count","evidence_pointer","annotation_protocol_version",
                "reviewer_1_label","reviewer_1_confidence","reviewer_1_rationale","reviewer_2_label","reviewer_2_confidence","reviewer_2_rationale",
                "adjudicated_label","adjudicator_rationale"])
    _csv_write(run_dir/"blinded_review_evidence.csv",blinded_evidence,
        fields=["review_case_id","evidence_record_index","time_offset_seconds","event_type","source_actor","target_actor",
                "thread_id","stimulus_alias","topic","headline_context","content"])
    _csv_write(run_dir/"annotation_sampling_frame.csv",annotation_frame)
    annotation_protocol={"protocol_version":"human_anomaly_review_v1.2_double_blind",
        "sampling_unit":"paired replay windows, each represented as one opaque case from each society; society/window crosswalk analyst-only",
        "requested_window_sample_size":int(annotation_sample_size),"selected_window_count":len(selected),"selected_window_ids_analyst_only":selected,
        "reviewer_rows_per_reviewer":len(annotation_rows),"evidence_rows":len(blinded_evidence),"sampling_seed":int(seed)^0x5A17,
        "sampled_signal_enriched_windows":selected_signal,"sampled_control_windows":selected_control,
        "sampling_strata_are_analyst_only":True,"sampling_frame_path":"annotation_sampling_frame.csv",
        "reviewer_1_packet_path":"reviewer_1_packet.csv","reviewer_2_packet_path":"reviewer_2_packet.csv",
        "merged_analyst_template_path":"human_anomaly_annotation_template.csv","reviewer_packet_path":"blinded_review_evidence.csv",
        "raw_human_text_exported_to_review_packet":bool(store_human_text),
        "blind_fields_excluded":["society labels","window IDs","detector flags","divergence scores","predictions","controlled injection labels","injection family","aggregate graph metric values","raw node IDs","raw thread IDs","raw stimulus IDs"],
        "independent_review_rule":"Give reviewer 1 only reviewer_1_packet.csv plus blinded_review_evidence.csv and reviewer 2 only reviewer_2_packet.csv plus blinded_review_evidence.csv. Never distribute annotation_sampling_frame.csv or the merged template to reviewers.",
        "merge_command":"python scripts/merge_dual_society_annotations.py --reviewer-1 <filled-reviewer-1.csv> --reviewer-2 <filled-reviewer-2.csv> --run-dir <this-run-dir>",
        "warning":"The same opaque case IDs are deliberately assigned to both reviewers for agreement estimation. Use the analyst-only inclusion probabilities when estimating population rates; labels remain unknown until independent review/adjudication."}
    # Save compact timeline JSON for UI (IDs remain pseudonymous on human side).
    timeline=[]
    for w in range(n_windows):
        h=human_metrics[w]; a=ai_metrics[w]
        timeline.append({"window_id":w,"window_start_utc":_iso(starts[w]),"window_end_utc":_iso(starts[w]+width),
                         "human":{k:(h.get(k) if k not in {"negative_ratio","sentiment_mean"} or w in exact_matched_windows else None) for k in ["event_count","active_nodes","active_edges","communication_density","communication_reciprocity","communication_pagerank_gini","communication_clustering","communication_modularity","negative_ratio","sentiment_mean"]},
                         "ai":{k:(a.get(k) if k not in {"negative_ratio","sentiment_mean"} or w in exact_matched_windows else None) for k in ["event_count","active_nodes","active_edges","communication_density","communication_reciprocity","communication_pagerank_gini","communication_clustering","communication_modularity","negative_ratio","sentiment_mean"]},
                         "controlled_window_label":ai_window_labels.get(w,{}).get("controlled_window_label",0),
                         "injection_family":ai_window_labels.get(w,{}).get("injection_family"),
                         "stimulus_id":ai_window_labels.get(w,{}).get("stimulus_id"),
                         "topic":ai_window_labels.get(w,{}).get("topic"),
                         "record_linked_stimulus_match":w in exact_matched_windows,
                         "divergence_flag":any(x["window_id"]==w for x in divergence_anomalies)})
    (run_dir/"timeline.json").write_text(json.dumps(timeline,indent=2,default=str),encoding="utf-8")
    _csv_write(run_dir/"stimulus_alignment_audit.csv",[{"alignment_level":stimulus_alignment,"human_rows_with_stimulus_id":exact_stimulus_rows,
        "matched_human_stimulus_rows":sum(1 for evs in human_groups.values() for e in evs if e.stimulus_id in stimulus_catalog_ids),
        "same_window_ai_human_stimulus_windows":sorted(exact_matched_windows),
        "unresolved_stimulus_ids":sorted(unresolved),
        "provenance_caveat":"ID equality is only as reliable as upstream dataset provenance; the software does not independently verify that each human row responded to the headline.",
        "claim":"Do not call an event a response to a headline unless the source data provide a defensible record-level stimulus link."}])
    summary={**meta,"status":"COMPLETED_REVIEW_REQUIRED","run_dir":str(run_dir),"database":str(run_dir/"dual_society.sqlite3"),
             "artifacts":{"human_metrics":"human_metrics.csv","ai_metrics":"ai_metrics.csv","comparison_metrics":"comparison_metrics.csv",
                          "divergence_events":"divergence_events.csv","anomaly_signals":"anomaly_signals.csv","controlled_injection_events":"controlled_injection_events.csv",
                          "mitigation_counterfactuals":"mitigation_counterfactuals.csv","counterfactual_dual_accounting_detail":"counterfactual_dual_accounting_detail.csv",
                          "ai_agent_profiles":"ai_agent_profiles.csv",
                          "counterfactual_dual_accounting_summary":"counterfactual_dual_accounting_summary.json","human_anomaly_annotation_template":"human_anomaly_annotation_template.csv",
                          "annotation_sampling_frame":"annotation_sampling_frame.csv","reviewer_1_packet":"reviewer_1_packet.csv","reviewer_2_packet":"reviewer_2_packet.csv",
                          "human_cascades":"human_cascades.csv","ai_cascades":"ai_cascades.csv",
                          "paired_stimulus_sentiment":"paired_stimulus_sentiment.csv","topic_divergence_summary":"topic_divergence_summary.csv",
                          "stimulus_alignment_audit":"stimulus_alignment_audit.csv","blinded_review_evidence":"blinded_review_evidence.csv","timeline":"timeline.json"},
             "annotation_protocol":annotation_protocol,
             "status_summary":{"paired_structure_metrics":"available_with_semantic_comparability_caveats",
                               "sentiment_comparison":paired.get("negative_ratio",{}).get("status","blocked_not_record_linked"),
                               "topic_comparison":topic_divergence.get("status","blocked_not_record_linked"),
                               "cascade_speed":cascade_comparison.get("status","blocked_no_cascade_evidence"),
                               "human_anomaly_ground_truth":"not_available_without_independent_annotation",
                               "controlled_injection_scoring":"available_for_synthetic_AI_injection_windows_only",
                               "mitigation":"graph_copy_counterfactual_only_observed_outcomes_not_available"}}
    (run_dir/"run_summary.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    # The latest pointer is written atomically after the run files close.
    outroot.mkdir(parents=True,exist_ok=True)
    temp=outroot/"latest.json.tmp"; temp.write_text(json.dumps({"run_id":rid,"run_dir":str(run_dir),"updated_at_utc":datetime.now(timezone.utc).isoformat()},indent=2),encoding="utf-8"); temp.replace(outroot/"latest.json")
    return summary
