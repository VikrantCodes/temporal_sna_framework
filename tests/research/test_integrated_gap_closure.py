from datetime import datetime, timedelta, timezone
import networkx as nx
import numpy as np

from app.sna.advanced_metrics import compute_advanced_metrics, node_reciprocity
from app.sna.extended_metrics import compute_network_metrics_extended
from app.mitigation.extended_action_registry import apply_extended_action
from app.sna.incremental_metrics import IncrementalSNAState
from app.mitigation.advanced_actions import quarantine_nodes, community_rate_limit, truncate_cascade, graduated_response
from app.research.performance_metrics import ReplayPerformance
from app.agent.agent_roles import InvestigatorAgent, PolicyAgent, AuditorAgent
from app.models.ml.midas_stream import MIDASEdgeStreamReference
from app.models.gnn.tgat_reference import TGATTemporalReference
from app.models.gnn.dominant_reference import DominantFeatureReconstructionReference
from app.models.registry import list_models
from experiments.realistic_injector import RealisticTemporalInjector
from experiments.injector import InjectionSpec
from app.core.schema import CanonicalEvent


def test_advanced_metrics_reciprocity_and_triangles():
    g=nx.DiGraph([(1,2),(2,1),(2,3),(3,1)])
    m=compute_advanced_metrics(g)
    assert m["reciprocity"] == 0.5
    assert m["triangle_count"] == 1
    assert m["exact_structure_metrics_available"] is True
    assert node_reciprocity(g)["1"] == 0.5
    merged=compute_network_metrics_extended(g)
    assert merged["advanced_structure_metrics"]["triangle_count"] == 1


def test_incremental_state_updates_each_event_and_latency():
    s=IncrementalSNAState(); t=datetime(2026,1,1,tzinfo=timezone.utc)
    a=s.update("a","b",t,received_at=t+timedelta(milliseconds=12))
    b=s.update("b","a",t+timedelta(seconds=1),received_at=t+timedelta(seconds=1,milliseconds=5))
    assert b["events_seen"] == 2 and b["unique_nodes"] == 2
    assert b["reciprocal_edge_fraction"] == 1.0
    assert a["latest_processing_lag_ms"] == 12.0


def test_advanced_actions_are_graph_copy_and_report_simulation_only():
    g=nx.DiGraph([(1,2),(1,3),(3,4),(4,5)])
    from app.agent.action_schema import ActionDecision
    q, qr=quarantine_nodes(g,[3],mode="soft")
    q2, q2r=apply_extended_action(g,ActionDecision(window_id=1,action="NODE_QUARANTINE_SOFT",targets=[3],parameters={}))
    assert q2.nodes[3]["quarantined"] is True and q2r["action"] == "NODE_QUARANTINE"
    assert g.nodes[3].get("quarantined") is None and q.nodes[3]["quarantined"] is True
    limited, lr=community_rate_limit(g,[1],max_out_edges=1)
    assert g.number_of_edges()==4 and lr["edges_removed"]==1
    cut, cr=truncate_cascade(g,[1],max_depth=1,max_children=1)
    assert cr["simulation_only"] is True
    assert graduated_response("critical",.95)["requires_human_approval"] is True


def test_reference_models_score_orientation_and_registry():
    X=np.array([[0,1,1],[0,1,2],[0,2,3],[9,8,4]],dtype=float)
    m=MIDASEdgeStreamReference().fit(X[:3]); assert np.isfinite(m.score_stream(X[3:])).all()
    tab=np.array([[0.,0.],[.1,.2],[.2,.1],[8.,9.],[.3,.2]])
    t=TGATTemporalReference({"window":3}).fit(tab); assert np.isfinite(t.score_samples(tab)).all()
    d=DominantFeatureReconstructionReference().fit(tab); assert d.score_samples(tab)[3] > d.score_samples(tab)[0]
    assert m.metadata()["paper_exact_midas"] is False
    assert t.metadata()["paper_exact_tgat"] is False
    assert d.metadata()["paper_exact_dominant"] is False


def test_structural_family_handlers_exist_and_validate():
    from experiments.severity import get_severity_params
    inj=RealisticTemporalInjector(window_minutes=60,warmup_windows=1,seed=3)
    for family in ("STAR_PATTERN","BRIDGE_NODE","CASCADE_SHAPE","SOCKPUPPET_CLUSTER"):
        spec=InjectionSpec(family,target_window=3,severity="low",seed=3)
        spec.validate()
        assert get_severity_params(family,"low")["n_events"] > 0
        assert inj._get_handler(family) is not None
    base=datetime(2026,1,1,tzinfo=timezone.utc)
    events=[CanonicalEvent(event_id=f"e{i}",timestamp=base+timedelta(minutes=i),source_node=f"n{i%20}",target_node=f"n{(i+1)%20}",interaction_type="mention",weight=1.0,metadata={}) for i in range(360)]
    for family in ("STAR_PATTERN","BRIDGE_NODE","CASCADE_SHAPE","SOCKPUPPET_CLUSTER"):
        out, records=RealisticTemporalInjector(window_minutes=60,warmup_windows=1,seed=4).inject(events,[InjectionSpec(family,target_window=3,severity="low",seed=4)])
        assert records and records[0].anomaly_type==family and len(out)>=len(events)
    base=datetime(2026,1,1,tzinfo=timezone.utc)
    events=[CanonicalEvent(event_id=f"e{i}",timestamp=base+timedelta(minutes=i),source_node=f"n{i%20}",target_node=f"n{(i+1)%20}",interaction_type="mention",weight=1.0,metadata={}) for i in range(360)]
    for family in ("STAR_PATTERN","BRIDGE_NODE","CASCADE_SHAPE","SOCKPUPPET_CLUSTER"):
        out, records=RealisticTemporalInjector(window_minutes=60,warmup_windows=1,seed=4).inject(events,[InjectionSpec(family,target_window=3,severity="low",seed=4)])
        assert records and records[0].anomaly_type==family and len(out)>=len(events)


def test_performance_and_agent_roles_are_explicitly_advisory():
    perf=ReplayPerformance(); perf.record_event(2.5); report=perf.summary()
    assert report["events_processed"]==1 and report["latency_mean_ms"]==2.5
    investigation=InvestigatorAgent().investigate(3,{"reciprocity":.1,"degree":12},["node-a"])
    assert investigation.target_candidates==["node-a"]
    decision=PolicyAgent().decide("high",.9)
    assert decision["executed"] is False and decision["requires_human_approval"] is True
    audit=AuditorAgent().compare({"harm_score":10},{"harm_score":6,"false_positives":1},false_positive_cost=2)
    assert audit["reward_proxy"]==2 and audit["causal_claim_allowed"] is False
