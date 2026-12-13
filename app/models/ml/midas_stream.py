"""Streaming edge-count anomaly reference inspired by MIDAS (not paper-exact MIDAS).

Input rows are [source_id, target_id, timestamp_seconds]. IDs must be stable
numeric encodings. Uses online pair-count surprise and never fits on future rows.
"""
from __future__ import annotations
import numpy as np
import os
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register

class MIDASEdgeStreamReference(ResearchModel):
    name = "ml.midas_edge_stream_reference"; family = "ml"
    def __init__(self, config=None):
        self.config = config or {}; self.smoothing = float(self.config.get("smoothing", 1.0)); self.reset()
        if self.smoothing <= 0: raise ValueError("smoothing must be > 0")
    def reset(self): self.pair = {}; self.source = {}; self.target = {}; self.n = 0
    @staticmethod
    def _matrix(X):
        a=np.asarray(X,dtype=float)
        if a.ndim != 2 or a.shape[1] < 3 or not np.isfinite(a[:,:3]).all(): raise ValueError("expected finite [source_id,target_id,timestamp] rows")
        return a
    def fit(self, X, y=None, **kwargs): self.reset(); self.score_samples(X, update=True); return self
    def score_samples(self, X, update=False, **kwargs):
        a=self._matrix(X); out=[]
        for src_f,dst_f,ts in a[:,:3]:
            src,dst=int(src_f),int(dst_f); key=(src,dst)
            pair=self.pair.get(key,0); sc=self.source.get(src,0); tc=self.target.get(dst,0)
            # Higher means more surprising relative to source/target marginals.
            score=float(np.log1p((sc+self.smoothing)*(tc+self.smoothing)/(pair+self.smoothing)))
            out.append(score)
            if update:
                self.pair[key]=pair+1; self.source[src]=sc+1; self.target[dst]=tc+1; self.n+=1
        return np.asarray(out,dtype=float)
    def score_stream(self, X): return self.score_samples(X, update=True)
    def metadata(self): return {**super().metadata(),"algorithm":"online_pair_count_surprise_reference","paper_exact_midas":False,"fit_is_chronological":True}
if os.environ.get("TEMPORAL_SNA_ENABLE_EXPERIMENTAL_MODELS") == "1":
    register(ModelSpec(MIDASEdgeStreamReference.name,MIDASEdgeStreamReference.family,MIDASEdgeStreamReference,backends=("cpu",)))
