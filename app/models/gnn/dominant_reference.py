"""DOMINANT-inspired structural-feature reconstruction reference (not paper-exact).

Works on the existing core feature-matrix model interface. It reconstructs each
row from a robust training centroid and scores standardized reconstruction error;
it does not reconstruct adjacency and must not be called the original DOMINANT.
"""
from __future__ import annotations
import numpy as np
import os
from app.models.base import ResearchModel
from app.models.registry import ModelSpec, register

class DominantFeatureReconstructionReference(ResearchModel):
    name="gnn.dominant_feature_reconstruction_reference"; family="gnn"
    def __init__(self,config=None): self.config=config or {}; self.center=None; self.scale=None; self.train_scores=None
    def fit(self,X,y=None,**kwargs):
        a=self._x(X); self.center=np.median(a,axis=0); self.scale=np.median(np.abs(a-self.center),axis=0)*1.4826; self.scale[self.scale<1e-8]=1.; self.train_scores=self.score_samples(a); return self
    @staticmethod
    def _x(X):
        a=np.asarray(X,dtype=float)
        if a.ndim!=2 or len(a)<2 or not np.isfinite(a).all(): raise ValueError("expected finite 2-D feature matrix")
        return a
    def score_samples(self,X,**kwargs):
        if self.center is None: raise RuntimeError("fit must precede score_samples")
        a=self._x(X)
        if a.shape[1]!=len(self.center): raise ValueError("feature count differs from fit")
        return np.mean(((a-self.center)/self.scale)**2,axis=1)
    def metadata(self): return {**super().metadata(),"algorithm":"robust_feature_reconstruction_reference","paper_exact_dominant":False,"adjacency_reconstruction":False}
if os.environ.get("TEMPORAL_SNA_ENABLE_EXPERIMENTAL_MODELS") == "1":
    register(ModelSpec(DominantFeatureReconstructionReference.name,DominantFeatureReconstructionReference.family,DominantFeatureReconstructionReference,backends=("cpu",)))
