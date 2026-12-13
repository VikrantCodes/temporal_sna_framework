"""Replay throughput and latency instrumentation with explicit clock semantics."""
from __future__ import annotations
from dataclasses import dataclass, field
import time

@dataclass
class StageTimer:
    name: str
    started: float = field(default_factory=time.perf_counter)
    finished: float | None = None
    def stop(self):
        if self.finished is None: self.finished=time.perf_counter()
        return self.elapsed_ms
    @property
    def elapsed_ms(self): return max(0.0,((self.finished or time.perf_counter())-self.started)*1000.0)

class ReplayPerformance:
    def __init__(self): self.count=0; self.started=time.perf_counter(); self.latencies_ms=[]; self.stage_ms={}
    def record_event(self, latency_ms: float, stage: str="end_to_end"):
        value=float(latency_ms)
        if value<0: raise ValueError("latency_ms must be non-negative")
        self.count+=1; self.latencies_ms.append(value); self.stage_ms.setdefault(stage,[]).append(value)
    def summary(self):
        elapsed=max(time.perf_counter()-self.started,1e-12); vals=sorted(self.latencies_ms)
        def q(p): return vals[min(len(vals)-1,int(round((len(vals)-1)*p)))] if vals else None
        return {"events_processed":self.count,"elapsed_wall_seconds":elapsed,"throughput_events_per_second":self.count/elapsed,
                "latency_mean_ms":sum(vals)/len(vals) if vals else None,"latency_p50_ms":q(.5),"latency_p95_ms":q(.95),"latency_p99_ms":q(.99),
                "stage_latency_mean_ms":{k:sum(v)/len(v) for k,v in self.stage_ms.items() if v},
                "measurement_scope":"instrumented process only; replay throughput is not production streaming capacity"}
