"""Small temporal-neighbour attention reference model (TGAT-inspired, not paper-exact).

Rows are chronological feature vectors; causal attention only attends to preceding
rows in a bounded window. This is a tabular temporal baseline, not a graph TGAT.
"""
from __future__ import annotations
import numpy as np
import os
from sklearn.neighbors import NearestNeighbors
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register

class TGATTemporalReference(ResearchModel):
    name="gnn.tgat_temporal_reference"; family="gnn"
    def __init__(self,config=None):
        self.config=config or {}; self.window=int(self.config.get("window",8)); self.temperature=float(self.config.get("temperature",1.0)); self.center=None; self.scale=None; self.train_residual=None
        if self.window < 2 or self.temperature <= 0: raise ValueError("window >= 2 and temperature > 0 required")
    @staticmethod
    def _x(X):
        a=np.asarray(X,dtype=float)
        if a.ndim!=2 or len(a)<2 or not np.isfinite(a).all(): raise ValueError("expected finite chronological 2-D features")
        return a
    def _causal_residual(self,X):
        X=(X-self.center)/self.scale; scores=np.zeros(len(X),dtype=float)
        for i in range(len(X)):
            lo=max(0,i-self.window); hist=X[lo:i]
            if not len(hist): scores[i]=0.; continue
            # Similarity attention over past rows; no future row is accessible.
            dist=np.mean((hist-X[i])**2,axis=1); logits=-dist/self.temperature; logits-=logits.max()
            w=np.exp(logits); w/=w.sum(); pred=(w[:,None]*hist).sum(axis=0)
            scores[i]=float(np.mean((X[i]-pred)**2))
        return scores
    def fit(self,X,y=None,**kwargs):
        a=self._x(X); self.center=a.mean(0); self.scale=a.std(0); self.scale[self.scale<1e-8]=1.
        self.train_residual=self._causal_residual(a); return self
    def score_samples(self,X,**kwargs):
        if self.center is None: raise RuntimeError("fit must precede scoring")
        a=self._x(X)
        if a.shape[1]!=len(self.center): raise ValueError("feature count differs from fit")
        return self._causal_residual(a)
    def metadata(self): return {**super().metadata(),"algorithm":"causal_temporal_attention_reference","paper_exact_tgat":False,"future_leakage":"blocked by causal history window"}
if os.environ.get("TEMPORAL_SNA_ENABLE_EXPERIMENTAL_MODELS") == "1":
    register(ModelSpec(TGATTemporalReference.name,TGATTemporalReference.family,TGATTemporalReference,backends=("cpu",)))
