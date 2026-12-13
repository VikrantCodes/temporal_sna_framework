from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

@dataclass(frozen=True)
class HumanEvent:
    event_id: str
    timestamp_epoch: float
    source_node: str
    target_node: str | None
    event_type: str = "interaction"
    text: Optional[str] = None
    stimulus_id: Optional[str] = None
    topic: Optional[str] = None
    sentiment: Optional[float] = None
    source_row: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class Stimulus:
    stimulus_id: str
    timestamp_epoch: float
    headline: str
    topic: Optional[str] = None
    source: str = "user_supplied_local_file"

@dataclass(frozen=True)
class SocialEvent:
    society: str
    event_id: str
    timestamp_epoch: float
    window_id: int
    source_node: str
    target_node: Optional[str]
    event_type: str
    text: Optional[str] = None
    stimulus_id: Optional[str] = None
    topic: Optional[str] = None
    controlled_injection_label: Optional[int] = None
    injection_family: Optional[str] = None
    simulated_operator_id: Optional[str] = None
    sentiment: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def timestamp_iso(self) -> str:
        return datetime.fromtimestamp(self.timestamp_epoch, tz=timezone.utc).isoformat()
