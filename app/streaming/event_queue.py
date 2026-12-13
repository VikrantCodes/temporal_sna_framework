"""
Event Queue
===========
A priority queue that keeps events ordered by timestamp.
Used to feed the replay engine in strict chronological order.
"""

from __future__ import annotations

import heapq
from itertools import count
from typing import Iterator, Optional

from app.core.schema import CanonicalEvent


class EventQueue:
    """
    Min-heap ordered by (timestamp, insertion_counter).
    The counter prevents comparison errors when two events share a timestamp.
    """

    def __init__(self):
        self._heap: list[tuple] = []
        self._counter = count()
        self._size = 0

    def push(self, event: CanonicalEvent) -> None:
        tie_breaker = next(self._counter)
        heapq.heappush(
            self._heap,
            (event.timestamp, tie_breaker, event),
        )
        self._size += 1

    def push_many(self, events: Iterator[CanonicalEvent]) -> None:
        for event in events:
            self.push(event)

    def pop(self) -> Optional[CanonicalEvent]:
        if not self._heap:
            return None
        _, _, event = heapq.heappop(self._heap)
        self._size -= 1
        return event

    def peek(self) -> Optional[CanonicalEvent]:
        if not self._heap:
            return None
        return self._heap[0][2]

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def is_empty(self) -> bool:
        return self._size == 0