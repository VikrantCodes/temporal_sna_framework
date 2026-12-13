"""Causally bounded aggregate context from historical human events.

Only aggregate counts/rates and already-computed sentiment/topic summaries leave this
module. Human node IDs, raw text, individual event records and edges are never returned.
"""
from __future__ import annotations
from bisect import bisect_left
from collections import Counter
from typing import Any, Iterable


class CausalHumanTimeline:
    """O(log n) timestamp lookup for trailing aggregate human context.

    Context is strictly past-only: events whose timestamp is equal to the AI event's
    timestamp are excluded to avoid same-timestamp ordering leakage.
    """
    def __init__(self, events: Iterable[Any], *, lookback_seconds: int = 6 * 3600):
        if lookback_seconds <= 0:
            raise ValueError("lookback_seconds must be positive")
        self.lookback_seconds = int(lookback_seconds)
        self.events = sorted(list(events), key=lambda e: (float(e.timestamp_epoch), str(e.event_id)))
        self.times = [float(e.timestamp_epoch) for e in self.events]
        self.prefix_count = [0]
        self.prefix_sentiment_sum = [0.0]
        self.prefix_sentiment_n = [0]
        self.prefix_negative_n = [0]
        self.prefix_reply_n = [0]
        self.prefix_interaction_n = [0]
        self._topic_times: list[float] = []
        self._topic_values: list[str] = []
        self.reply_semantics_available = any(
            str(getattr(e, "event_type", "") or "").strip().lower() in {"reply", "comment_reply", "response"}
            or str((getattr(e, "metadata", {}) or {}).get("event_semantics", "")).strip().lower() in {
                "parent_author_to_replier", "reply_edge", "explicit_reply"
            }
            for e in self.events
        )
        for e in self.events:
            self.prefix_count.append(self.prefix_count[-1] + 1)
            score = getattr(e, "sentiment", None)
            if score is not None:
                self.prefix_sentiment_sum.append(self.prefix_sentiment_sum[-1] + float(score))
                self.prefix_sentiment_n.append(self.prefix_sentiment_n[-1] + 1)
                self.prefix_negative_n.append(self.prefix_negative_n[-1] + int(float(score) < 0))
            else:
                self.prefix_sentiment_sum.append(self.prefix_sentiment_sum[-1])
                self.prefix_sentiment_n.append(self.prefix_sentiment_n[-1])
                self.prefix_negative_n.append(self.prefix_negative_n[-1])
            typ = str(getattr(e, "event_type", "") or "").strip().lower()
            self.prefix_reply_n.append(self.prefix_reply_n[-1] + int(typ in {"reply", "comment_reply", "response"}))
            self.prefix_interaction_n.append(self.prefix_interaction_n[-1] + int(typ in {"reply", "comment_reply", "response", "interaction", "message", "retweet", "share", "mention", "like"}))
            topic = getattr(e, "topic", None)
            if topic:
                # Only category labels are indexed; the source text and identity never leave this module.
                self._topic_times.append(float(e.timestamp_epoch))
                self._topic_values.append(str(topic).strip()[:100])

    def context_at(self, timestamp_epoch: float) -> dict[str, Any]:
        t = float(timestamp_epoch)
        # bisect_left excludes events exactly at t, therefore no same-time or future leakage.
        right = bisect_left(self.times, t)
        left = bisect_left(self.times, t - self.lookback_seconds, 0, right)
        previous_left = bisect_left(self.times, t - 2 * self.lookback_seconds, 0, left)
        recent_n = right - left
        prior_n = left - previous_left
        sentiment_n = self.prefix_sentiment_n[right] - self.prefix_sentiment_n[left]
        sentiment_sum = self.prefix_sentiment_sum[right] - self.prefix_sentiment_sum[left]
        negative_n = self.prefix_negative_n[right] - self.prefix_negative_n[left]
        reply_n = self.prefix_reply_n[right] - self.prefix_reply_n[left]
        interaction_n = self.prefix_interaction_n[right] - self.prefix_interaction_n[left]
        # Zero is a valid measured reply share only if the source actually encodes reply semantics.
        reply_fraction = (reply_n / interaction_n) if self.reply_semantics_available and interaction_n else None
        current_rate = recent_n / (self.lookback_seconds / 3600.0)
        prior_rate = prior_n / (self.lookback_seconds / 3600.0)
        trend = (current_rate / max(prior_rate, 1.0 / (self.lookback_seconds / 3600.0))) if right else None
        last_event_epoch = self.times[right - 1] if right else None
        topic_right = bisect_left(self._topic_times, t)
        topic_left = bisect_left(self._topic_times, t - self.lookback_seconds, 0, topic_right)
        last_topic = self._topic_values[topic_right - 1] if topic_right > topic_left else None
        return {
            "context_schema": "human_timeline_aggregate_v1",
            "as_of_timestamp_epoch": t,
            "lookback_seconds": self.lookback_seconds,
            "human_events_seen_before_timestamp": right,
            "human_events_last_lookback": recent_n,
            "human_activity_rate_per_hour": current_rate,
            "human_activity_trend_ratio": trend,
            "human_reply_fraction": reply_fraction,
            "reply_semantics_available": self.reply_semantics_available,
            "human_sentiment_n": sentiment_n,
            "human_sentiment_mean": (sentiment_sum / sentiment_n) if sentiment_n else None,
            "human_negative_ratio": (negative_n / sentiment_n) if sentiment_n else None,
            "human_topic_last_observed": last_topic,
            "last_human_event_timestamp_epoch": last_event_epoch,
            "raw_human_text_included": False,
            "human_node_ids_included": False,
            "human_edges_included": False,
            "human_event_rows_included": False,
        }

    def audit_timestamp(self, timestamp_epoch: float) -> dict[str, Any]:
        ctx = self.context_at(timestamp_epoch)
        last = ctx.get("last_human_event_timestamp_epoch")
        return {"as_of_timestamp_epoch": float(timestamp_epoch), "last_context_event_epoch": last,
                "strictly_past_only": last is None or float(last) < float(timestamp_epoch)}
