"""
Base Dataset Adapter
====================
Abstract interface that every dataset adapter must implement.

The rest of the framework never imports `higgs_adapter` directly.
It only calls methods defined here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from app.core.schema import CanonicalEvent


class DatasetAdapter(ABC):
    """
    Abstract base class for all dataset adapters.

    To add a new dataset:
        1. Create a new file (e.g., reddit_adapter.py)
        2. Inherit from DatasetAdapter
        3. Implement load(), normalize(), iter_events()
        4. Register it in the adapter factory
    """

    def __init__(self, config: dict):
        """
        config: dataset-specific configuration loaded from settings.yaml
        """
        self.config = config
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """
        Load the raw dataset from disk or API.
        Must be idempotent (safe to call multiple times).
        """
        raise NotImplementedError

    @abstractmethod
    def normalize(self, raw_record: dict) -> CanonicalEvent:
        """
        Convert a single raw record into a CanonicalEvent.

        Must:
            - Parse timestamps into datetime objects
            - Normalize node IDs to strings
            - Map interaction types to standard names
            - Never return None (raise on invalid records)
        """
        raise NotImplementedError

    @abstractmethod
    def iter_events(self) -> Iterator[CanonicalEvent]:
        """
        Yield CanonicalEvent objects in chronological order.

        Must:
            - Call load() if not already loaded
            - Sort events by timestamp before yielding
            - Skip invalid records (with a warning log)
        """
        raise NotImplementedError

    def validate(self, event: CanonicalEvent) -> bool:
        """
        Optional validation hook. Override for dataset-specific rules.
        Default: return True.
        """
        return True

    def __iter__(self) -> Iterator[CanonicalEvent]:
        return self.iter_events()