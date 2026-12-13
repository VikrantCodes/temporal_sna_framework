"""Adapters from model score arrays to the common detector-evidence contract."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from app.research.evidence import DetectorEvidence
from app.research.score_normalizer import TrainingPercentileNormalizer


def evidence_for_scores(
    *,
    window_ids: Sequence[int],
    scores,
    model_name: str,
    family: str,
    normalizer: TrainingPercentileNormalizer,
    threshold: float | None = None,
    decisions=None,
    confidence=None,
    supporting_features: Sequence[dict[str, Any] | None] | None = None,
) -> list[DetectorEvidence]:
    """Create one evidence record per score.

    ``normalizer`` must already be fitted only on an appropriate training
    reference (preferably known-clean training windows). Decisions are optional
    and should come from the detector's separately selected threshold, not from
    validation/test labels.
    """
    ids = np.asarray(window_ids, dtype=int).reshape(-1)
    raw = np.asarray(scores, dtype=float).reshape(-1)
    if len(ids) != len(raw):
        raise ValueError("window_ids and scores must have equal length")
    if decisions is None:
        pred = [None] * len(ids)
    else:
        pred_array = np.asarray(decisions).reshape(-1)
        if len(pred_array) != len(ids):
            raise ValueError("decisions and scores must have equal length")
        pred = [None if x is None else bool(x) for x in pred_array.tolist()]
    if confidence is None:
        conf = [None] * len(ids)
    else:
        conf_array = np.asarray(confidence, dtype=float).reshape(-1)
        if len(conf_array) != len(ids):
            raise ValueError("confidence and scores must have equal length")
        conf = [float(x) if np.isfinite(x) else None for x in conf_array]
    if supporting_features is None:
        features = [{} for _ in ids]
    else:
        if len(supporting_features) != len(ids):
            raise ValueError("supporting_features and scores must have equal length")
        features = list(supporting_features)

    normalized = normalizer.transform(raw)
    is_comparable = normalizer.is_fitted
    calibration_status = "training_reference_percentile" if is_comparable else "uncalibrated"
    normalizer_metadata = normalizer.metadata()
    out = []
    for i, window_id in enumerate(ids):
        score = float(raw[i]) if np.isfinite(raw[i]) else None
        norm = float(normalized[i]) if np.isfinite(normalized[i]) else None
        available = score is not None
        out.append(DetectorEvidence(
            window_id=int(window_id),
            model_name=model_name,
            family=family,
            raw_score=score,
            normalized_score=norm,
            decision=pred[i] if available else None,
            threshold=threshold,
            confidence=conf[i],
            calibration_status=calibration_status,
            score_comparable=bool(is_comparable and norm is not None),
            supporting_features=features[i] or {},
            available=available,
            reason=None if available else "non_finite_score",
            metadata={"score_normalizer": normalizer_metadata},
        ))
    return out
