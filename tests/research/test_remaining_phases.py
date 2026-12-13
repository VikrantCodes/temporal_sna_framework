import numpy as np
import pandas as pd

from app.research.generalization import GeneralizationAudit
from app.research.mitigation_policy import OfflineMitigationEvaluator
from app.research.twin_surrogate import TemporalTwinSurrogate


def test_generalization_schema(tmp_path):
    p = tmp_path / "edges.csv"
    pd.DataFrame({"timestamp": [1], "source": ["a"], "target": ["b"]}).to_csv(p, index=False)
    r = GeneralizationAudit.validate_table(p)
    assert r["schema_valid"] is True


def test_twin_disabled():
    twin = TemporalTwinSurrogate({"enabled": False})
    r = twin.run(pd.DataFrame(), np.array([0]), np.array([0]), np.array([0]), artifact_manager=None)
    assert r["status"] == "disabled"


def test_mitigation_policy_defaults_are_fixed_and_auditable():
    p = OfflineMitigationEvaluator({})
    names = [x.name for x in p.policies]
    assert names[0] == "no_action"
    assert "prune_50" in names
    assert all(x.action in {
        "NO_ACTION", "EDGE_PRUNING", "EDGE_DOWNWEIGHTING",
        "NODE_ACTIVITY_THROTTLING", "SUBGRAPH_ISOLATION_SIMULATION"
    } for x in p.policies)
