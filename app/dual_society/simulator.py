"""Isolated, timestamp-aligned AI social population for comparative replay.

The population is simulated locally. A configured local LM Studio endpoint may generate
sampled text, but no human identities, graph edges, or raw human comments are sent to it.
Controlled injection families represent known synthetic structural patterns only.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Any
from urllib.parse import urlparse

from .sentiment import score_text
from .types import SocialEvent, Stimulus

INJECTION_FAMILIES = (
    "NODE_ACTIVITY_BURST",
    "EDGE_BURST",
    "COORDINATED_GROUP",
    "TEMPORAL_DRIFT",
    "STAR_PATTERN",
    "BRIDGE_NODE",
    "CASCADE_SHAPE",
    "SOCKPUPPET_CLUSTER",
    "COMMUNITY_PERTURBATION",
    "NETWORK_STRUCTURAL_CHANGE",
)

class LocalLMStudioText:
    """Strict local-only OpenAI-compatible chat client with observable fallback stats."""
    def __init__(self, base_url: str, model: str, timeout: float = 45.0):
        self.base_url = base_url.rstrip("/")
        parsed = urlparse(self.base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("LM Studio endpoint must be local (localhost/127.0.0.1) for the privacy contract")
        if not model or "embedding" in model.lower():
            raise ValueError("A non-empty chat model ID is required; embedding models are not valid generators")
        self.model = model
        self.timeout = float(timeout)
        self.stats: dict[str, Any] = {
            "model": model, "base_url": self.base_url, "calls": 0, "success": 0,
            "fallback": 0, "latency_ms": [], "errors": [], "request_scope": "verified stimulus plus AI state; optional past-only aggregate human context in timeline_conditioned mode; never human IDs, edges or raw text",
        }
        # Validate that the requested model is advertised before the first generation request.
        req = urllib.request.Request(self.base_url + "/v1/models", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=min(self.timeout, 8.0)) as response:
            models = json.loads(response.read().decode("utf-8"))
        ids = {str(x.get("id")) for x in models.get("data", []) if isinstance(x, dict)}
        if model not in ids:
            raise ValueError(f"Configured LM Studio model {model!r} is not advertised by /v1/models")

    def generate(self, headline: str | None, stimulus_id: str | None, topic: str | None, society_state: dict[str, Any], *,
                 human_public_context: dict[str, Any] | None = None, conditioning_mode: str = "isolated", max_tokens: int = 96) -> str:
        import time
        self.stats["calls"] += 1
        start = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": ("Generate one short, fictional social-network post. If a verified headline is supplied, react to it; otherwise use only the provided topic and aggregate context. Do not claim to be a real person, invent a headline, or copy a human comment. Return only the post text.") },
                {"role": "user", "content": json.dumps({
                    "verified_shared_headline": str(headline)[:1200] if headline else None,
                    "shared_stimulus_id": str(stimulus_id)[:256] if stimulus_id else None,
                    "topic_category": str(topic)[:256] if topic else None,
                    "ai_society_aggregate_state": {k: society_state.get(k) for k in ("agents", "events_so_far", "window_index")},
                    "conditioning_mode": conditioning_mode,
                    "human_public_context": human_public_context if conditioning_mode == "timeline_conditioned" else None,
                    "privacy_contract": ("Timeline-conditioned mode: aggregate time-bounded counts/ratios and topic category only, strictly before this event timestamp; no human IDs, edges, event rows, raw comments, or labels." if conditioning_mode == "timeline_conditioned" else "Isolated mode: only verified common stimulus and AI-society state; no human activity aggregates, identities, edges, comments, metrics or labels."),
                }, ensure_ascii=False)},
            ],
            "temperature": 0.7,
            "max_tokens": max(16, min(int(max_tokens), 256)),
            "stream": False,
        }
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise ValueError("empty choices array")
            choice = choices[0]
            message = choice.get("message") or {}
            text = str(message.get("content") or "").strip()
            finish = choice.get("finish_reason")
            if not text or finish == "length":
                raise ValueError(f"empty/truncated assistant text (finish_reason={finish!r})")
            self.stats["success"] += 1
            return text[:2000]
        except Exception as exc:
            self.stats["fallback"] += 1
            if len(self.stats["errors"]) < 30:
                self.stats["errors"].append(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.stats["latency_ms"].append(round((time.perf_counter() - start) * 1000.0, 3))


def _latest_stimulus(stimuli: list[Stimulus], epoch: float, *, ttl_seconds: float = 72 * 3600) -> Stimulus | None:
    eligible = [s for s in stimuli if s.source != "unresolved_human_event_reference"
                and 0 <= epoch - float(s.timestamp_epoch) <= ttl_seconds]
    return max(eligible, key=lambda s: (s.timestamp_epoch, s.stimulus_id)) if eligible else None


def _event_id(seed: int, wid: int, seq: int, family: str | None = None) -> str:
    raw = f"dual-society-v1|{seed}|{wid}|{seq}|{family or ''}".encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _text_for(role: str, headline: str | None, rng: random.Random) -> str:
    topic = (headline or "the current topic").strip().rstrip(".")
    templates = {
        "connector": [f"What are others noticing about {topic}?", f"I would like to hear another perspective on {topic}."],
        "broadcaster": [f"A point to consider about {topic}: context matters.", f"Sharing a summary prompt for discussion: {topic}."],
        "skeptic": [f"What evidence would change our view of {topic}?", f"We should check the sources before drawing a conclusion about {topic}."],
        "curator": [f"Here is a neutral discussion starter about {topic}.", f"Let's separate confirmed details from speculation about {topic}."],
    }
    return rng.choice(templates.get(role, templates["connector"]))


def simulate_ai_society(window_starts: list[float], window_seconds: int, stimuli: list[Stimulus], *,
                        seed: int = 1701, agent_count: int = 80, events_per_window: int | None = None,
                        max_spawned_agents: int = 20, spawn_every_windows: int = 36,
                        injections_per_family: int = 2, llm_client: LocalLMStudioText | None = None,
                        llm_every_n_windows: int = 12, cascade_ttl_seconds: int = 72 * 3600,
                        conditioning_mode: str = "isolated", human_context_provider=None, warmup_windows: int = 5) -> tuple[list[SocialEvent], dict[str, dict], dict[int, dict]]:
    """Simulate an independent AI society across the human timestamps.

    This is an explicit rule-based population with optional sampled LM-generated text,
    not 80 independent LLMs. Structural injected patterns have generator-known labels.
    """
    if conditioning_mode not in {"isolated", "timeline_conditioned"}:
        raise ValueError("conditioning_mode must be isolated or timeline_conditioned")
    if conditioning_mode == "timeline_conditioned" and human_context_provider is None:
        raise ValueError("timeline_conditioned mode requires a CausalHumanTimeline provider")
    if warmup_windows < 0: raise ValueError("warmup_windows cannot be negative")
    if agent_count < 2: raise ValueError("agent_count must be >= 2")
    if max_spawned_agents < 0: raise ValueError("max_spawned_agents cannot be negative")
    if injections_per_family < 0: raise ValueError("injections_per_family cannot be negative")
    if events_per_window is None: events_per_window = max(8, min(500, agent_count))
    if events_per_window < 1 or events_per_window > 5000: raise ValueError("events_per_window must be between 1 and 5000")
    if cascade_ttl_seconds <= 0: raise ValueError("cascade_ttl_seconds must be positive")
    n_windows = len(window_starts)
    if n_windows < 3: raise ValueError("at least three aligned windows are required")
    if injections_per_family and (n_windows - min(int(warmup_windows), n_windows)) < len(INJECTION_FAMILIES) * injections_per_family:
        raise ValueError(f"Need at least {len(INJECTION_FAMILIES) * injections_per_family} non-warmup windows after warmup_windows={warmup_windows}; got {n_windows - min(int(warmup_windows), n_windows)}")
    rng = random.Random(int(seed))
    stimuli = sorted(stimuli, key=lambda x: (x.timestamp_epoch, x.stimulus_id))
    roles = ("connector", "broadcaster", "skeptic", "curator")
    nodes: dict[str, dict] = {}
    for i in range(agent_count):
        nid = f"ai_agent_{i:04d}"
        nodes[nid] = {"node_id": nid, "role": roles[i % len(roles)], "created_window": 0,
                      "spawned": False, "spawner_id": None, "cohort": f"initial_{roles[i % len(roles)]}",
                      "metadata": {"identity_scope": "synthetic_ai_agent", "role_policy": roles[i % len(roles)]}}
    active = list(nodes)
    events: list[SocialEvent] = []
    window_labels: dict[int, dict] = {w: {"controlled_window_label": 0, "injection_family": None, "stimulus_id": None, "topic": None,
                                                  "llm_text_requested": False, "llm_text_success": False}
                                     for w in range(n_windows)}
    # Spread families without depending on seed modulo family count (avoids collision across 1701,1801,...).
    schedule: dict[int, str] = {}
    if injections_per_family:
        target_windows = list(range(min(int(warmup_windows), n_windows), n_windows))
        required = len(INJECTION_FAMILIES) * int(injections_per_family)
        if len(target_windows) < required:
            raise ValueError(f"Need at least {required} non-warmup windows after warmup_windows={warmup_windows}; got {len(target_windows)}")
        rng.shuffle(target_windows)
        schedule_pos = 0
        for repeat in range(injections_per_family):
            for fam in INJECTION_FAMILIES:
                schedule[target_windows[schedule_pos]] = fam
                schedule_pos += 1
    cumulative_out = Counter()
    # Stimulus-linked thread pools persist across bins for up to the declared TTL,
    # so a cascade can genuinely cross several replay windows. No human graph data enters these pools.
    posts_by_stimulus: dict[str, list[dict]] = defaultdict(list)
    event_seq = 0
    for wid, start in enumerate(window_starts):
        end = start + window_seconds
        mid = start + min(window_seconds - 1, window_seconds * 0.5)
        stimulus = _latest_stimulus(stimuli, mid)
        headline = stimulus.headline if stimulus else None
        label = window_labels[wid]
        if stimulus:
            label.update({"stimulus_id": stimulus.stimulus_id, "topic": stimulus.topic, "stimulus_age_seconds": max(0.0, mid-stimulus.timestamp_epoch)})
        else:
            label["stimulus_id"] = None
        if wid > 0 and spawn_every_windows > 0 and wid % spawn_every_windows == 0 and max_spawned_agents > 0:
            spawned_now = sum(bool(v.get("spawned")) for v in nodes.values())
            if spawned_now < max_spawned_agents:
                parent = rng.choice(active)
                spawn_index = spawned_now + 1
                nid = f"ai_spawned_{spawn_index:03d}"
                role = roles[(spawn_index + wid) % len(roles)]
                nodes[nid] = {"node_id": nid, "role": role, "created_window": wid, "spawned": True,
                              "spawner_id": parent, "cohort": f"spawned_{role}",
                              "metadata": {"identity_scope": "synthetic_ai_agent", "spawn_lineage": parent, "spawn_reason": "scheduled_population_growth"}}
                active.append(nid)
        # The AI activity budget is an independent experimental parameter. It does not
        # depend on human event counts, graph structure, identities, sentiment or labels.
        budget = int(events_per_window)
        family = schedule.get(wid)
        if family:
            label.update({"controlled_window_label": 1, "injection_family": family, "injection_schedule_status": "scheduled"})
        else:
            label["injection_schedule_status"] = "none"
        label["population_size_at_window_start"] = len(active)
        label["ai_events_budgeted_for_window"] = budget
        label["conditioning_mode"] = conditioning_mode
        label["human_activity_used_by_ai_policy"] = conditioning_mode == "timeline_conditioned"
        label["raw_human_identity_or_edge_data_used_by_ai_policy"] = False
        label["human_aggregate_context_available"] = bool(conditioning_mode == "timeline_conditioned" and human_context_provider is not None)
        label["window_start_epoch"] = float(start)
        label["window_end_epoch"] = float(end)
        window_events: list[SocialEvent] = []
        # Each event is conditioned only on context available strictly before its own event time.
        # This prevents a headline/event later in the same six-hour window from leaking backwards.
        context_seen: list[dict[str, Any]] = []
        for j in range(budget):
            event_seq += 1
            frac = (j + 1) / (budget + 1)
            ts = float(start + min(window_seconds - 1, max(0, frac * window_seconds)))
            event_stimulus = _latest_stimulus(stimuli, ts)
            event_headline = event_stimulus.headline if event_stimulus else None
            event_topic = event_stimulus.topic if event_stimulus else None
            human_context = (human_context_provider.context_at(ts)
                             if conditioning_mode == "timeline_conditioned" and human_context_provider is not None else None)
            if human_context:
                context_seen.append(human_context)
                if event_topic is None:
                    event_topic = human_context.get("human_topic_last_observed")
            stimulus_key = event_stimulus.stimulus_id if event_stimulus else "__no_shared_stimulus__"
            active_posts = posts_by_stimulus[stimulus_key]
            cutoff = ts - float(cascade_ttl_seconds)
            if active_posts:
                posts_by_stimulus[stimulus_key] = [post for post in active_posts if float(post["ts"]) >= cutoff]
                active_posts = posts_by_stimulus[stimulus_key]
            role_pool = [n for n in active if nodes[n]["role"] in roles]
            # Negative historical periods modestly increase the chance of selecting a skeptic/curator.
            if human_context and human_context.get("human_negative_ratio") is not None:
                neg = max(0.0, min(1.0, float(human_context["human_negative_ratio"])))
                role_weights = [1.0 + (0.35 * neg if nodes[n]["role"] == "skeptic" else 0.10 * neg if nodes[n]["role"] == "curator" else 0.0) for n in role_pool]
                actor = rng.choices(role_pool, weights=role_weights, k=1)[0]
            else:
                actor = rng.choice(role_pool)
            partner_weights = [1.0 + 0.35 * cumulative_out[n] for n in active]
            partner = rng.choices(active, weights=partner_weights, k=1)[0]
            if partner == actor:
                partner = rng.choice([n for n in active if n != actor])
            role = nodes[actor]["role"]
            action_probs = {
                "connector": (0.18, 0.62, 0.12, 0.08),
                "broadcaster": (0.52, 0.16, 0.06, 0.26),
                "skeptic": (0.22, 0.48, 0.22, 0.08),
                "curator": (0.40, 0.20, 0.08, 0.32),
            }.get(role, (0.30, 0.42, 0.16, 0.12))
            p_post, p_reply, p_mention, p_share = action_probs
            if human_context:
                reply_fraction = human_context.get("human_reply_fraction")
                if reply_fraction is not None:
                    old_reply = p_reply
                    p_reply = 0.75 * p_reply + 0.25 * max(0.0, min(0.95, float(reply_fraction)))
                    p_post = max(0.0, p_post + old_reply - p_reply)
                trend = human_context.get("human_activity_trend_ratio")
                if trend is not None:
                    scale = max(0.75, min(1.25, 0.90 + 0.10 * float(trend)))
                    p_share *= scale
                total_p = p_post + p_reply + p_mention + p_share
                if total_p <= 0:
                    p_post, p_reply, p_mention, p_share = 1.0, 0.0, 0.0, 0.0
                else:
                    p_post, p_reply, p_mention, p_share = (p_post/total_p,p_reply/total_p,p_mention/total_p,p_share/total_p)
            kind_pick = rng.random()
            # Excluding the current actor from parent candidates prevents self-loop reply/share edges.
            parent_candidates = [post for post in active_posts if str(post["actor"]) != str(actor)]
            parent_event = None
            if kind_pick < p_post or (kind_pick < p_post + p_reply and not parent_candidates):
                event_type, target, edge_source, edge_target = "post", None, actor, None
            elif kind_pick < p_post + p_reply and parent_candidates:
                parent_event = rng.choice(parent_candidates)
                event_type, edge_source, edge_target = "reply", parent_event["actor"], actor
                target = edge_target
            elif kind_pick < p_post + p_reply + p_mention:
                event_type, target, edge_source, edge_target = "mention", partner, actor, partner
            elif parent_candidates:
                parent_event = rng.choice(parent_candidates)
                event_type, edge_source, edge_target = "share", parent_event["actor"], actor
                target = edge_target
            else:
                event_type, target, edge_source, edge_target = "post", None, actor, None
            content = _text_for(role, event_headline or event_topic or "the current historical discussion", rng)
            llm_attempted = False
            llm_succeeded = False
            if llm_client is not None and (event_headline or event_topic) and llm_every_n_windows > 0 and wid % llm_every_n_windows == 0 and j == 0:
                llm_attempted = True
                label["llm_text_requested"] = True
                try:
                    content = llm_client.generate(event_headline or f"Current discussion category: {event_topic}",
                        event_stimulus.stimulus_id if event_stimulus else None, event_topic,
                        {"agents": len(active), "events_so_far": len(events), "window_index": wid},
                        human_public_context=human_context, conditioning_mode=conditioning_mode)
                    llm_succeeded = True; label["llm_text_success"] = True
                except Exception:
                    label["llm_text_success"] = False
            eid = _event_id(seed, wid, event_seq)
            meta = {"actor_node_id": actor, "agent_role": role,
                    "source": "rule_based_simulation", "llm_generated": bool(llm_succeeded),
                    "conditioning_mode": conditioning_mode,
                    "human_identity_or_edge_shared": False, "human_raw_text_shared": False,
                    "event_semantics": "synthetic_agent_action",
                    "stimulus_available_at_event_time": bool(event_stimulus),
                    "stimulus_timestamp_epoch": event_stimulus.timestamp_epoch if event_stimulus else None,
                    "human_context_as_of_timestamp_epoch": human_context.get("as_of_timestamp_epoch") if human_context else None,
                    "human_context_last_event_epoch": human_context.get("last_human_event_timestamp_epoch") if human_context else None,
                    "human_context_raw_rows_included": False,
                    "human_context_node_ids_included": False,
                    "human_context_edges_included": False}
            if event_type == "post":
                thread_id = f"ai_thread_{seed}_{wid}_{event_seq:06d}"
                meta.update({"thread_id": thread_id, "root_event_id": eid, "cascade_depth": 0, "thread_kind": "root_post"})
                active_posts.append({"actor": actor, "event_id": eid, "ts": ts, "stimulus_id": event_stimulus.stimulus_id if event_stimulus else None,
                                     "thread_id": thread_id, "root_event_id": eid, "depth": 0})
            elif parent_event is not None and event_type in {"reply", "share"}:
                meta.update({"thread_id": parent_event["thread_id"], "root_event_id": parent_event["root_event_id"],
                             "parent_event_id": parent_event["event_id"], "cascade_depth": int(parent_event["depth"]) + 1,
                             "thread_kind": "simulated_diffusion", "replying_actor": actor})
                active_posts.append({"actor": actor, "event_id": eid, "ts": ts, "stimulus_id": event_stimulus.stimulus_id if event_stimulus else None,
                                     "thread_id": parent_event["thread_id"], "root_event_id": parent_event["root_event_id"],
                                     "depth": int(parent_event["depth"]) + 1})
            ev = SocialEvent("ai", eid, ts, wid, edge_source, edge_target, event_type, content,
                             event_stimulus.stimulus_id if event_stimulus else None,
                             event_topic, None, None, None, score_text(content), meta)
            events.append(ev); window_events.append(ev)
            if edge_target:
                cumulative_out[edge_source] += 1
        label["human_context_min_events_seen"] = min((int(x.get("human_events_seen_before_timestamp",0)) for x in context_seen), default=None)
        label["human_context_max_events_seen"] = max((int(x.get("human_events_seen_before_timestamp",0)) for x in context_seen), default=None)
        label["human_context_raw_data_shared"] = False
        label["ai_self_loop_event_count"] = sum(1 for e in window_events if e.target_node is not None and e.source_node == e.target_node and not e.metadata.get("controlled_injection"))

        if family:
            # Overlay a known structural pattern in the same graph window. These labels are synthetic truth only.
            group = sorted(active)
            hub = rng.choice(group)
            community_a = group[:max(2, len(group)//3)]
            community_b = group[max(2, len(group)//3):max(4, 2*len(group)//3)] or group[-2:]
            operator = f"synthetic_operator_{seed}_{wid}_{family.lower()}"
            def add_injected(src: str, dst: str | None, typ: str, ix: int, meta_extra: dict | None = None):
                nonlocal event_seq
                event_seq += 1
                ts = float(start + min(window_seconds - 1, (ix + 1) * window_seconds / 18.0))
                metadata = {"actor_node_id": src, "controlled_injection": True, "injection_family": family,
                            "event_semantics": "synthetic_structural_injection",
                            "injection_design": family, "not_native_social_ground_truth": True,
                            "conditioning_mode": conditioning_mode, "human_identity_or_edge_shared": False,
                            "human_raw_text_shared": False, "human_context_raw_rows_included": False,
                            "human_context_node_ids_included": False, "human_context_edges_included": False}
                if meta_extra: metadata.update(meta_extra)
                injection_stimulus = _latest_stimulus(stimuli, ts)
                injection_context = (human_context_provider.context_at(ts) if conditioning_mode == "timeline_conditioned" and human_context_provider is not None else None)
                metadata.update({"stimulus_available_at_event_time": bool(injection_stimulus),
                    "stimulus_timestamp_epoch": injection_stimulus.timestamp_epoch if injection_stimulus else None,
                    "human_context_as_of_timestamp_epoch": injection_context.get("as_of_timestamp_epoch") if injection_context else None,
                    "human_context_last_event_epoch": injection_context.get("last_human_event_timestamp_epoch") if injection_context else None})
                injection_topic = injection_stimulus.topic if injection_stimulus else (injection_context.get("human_topic_last_observed") if injection_context else None)
                text = _text_for(nodes.get(src, {}).get("role", "curator"), injection_stimulus.headline if injection_stimulus else injection_topic, rng)
                ev = SocialEvent("ai", _event_id(seed, wid, event_seq, family), ts, wid, src, dst, typ, text,
                                 injection_stimulus.stimulus_id if injection_stimulus else None, injection_topic,
                                 1, family, operator if family == "SOCKPUPPET_CLUSTER" else None, score_text(text), metadata)
                events.append(ev); window_events.append(ev)
                if dst: cumulative_out[src] += 1
            if family == "NODE_ACTIVITY_BURST":
                for k in range(10): add_injected(hub, rng.choice([n for n in group if n != hub]), "reply", k, {"burst_actor": hub})
            elif family == "EDGE_BURST":
                for k, node in enumerate([n for n in group if n != hub][:12]): add_injected(hub, node, "mention", k)
            elif family == "COORDINATED_GROUP":
                actors = rng.sample(group, k=min(5, len(group)))
                for k, src in enumerate(actors): add_injected(src, hub if src != hub else rng.choice([n for n in group if n != hub]), "reply", k, {"coordination_group": f"coord_{seed}_{wid}"})
            elif family == "TEMPORAL_DRIFT":
                for k in range(8):
                    src=rng.choice(group); dst=rng.choice([n for n in group if n != src])
                    add_injected(src, dst, "reply", k, {"temporal_drift": "synchronized_late_window_activity"})
            elif family == "STAR_PATTERN":
                for k, node in enumerate([n for n in group if n != hub][:14]): add_injected(hub, node, "reply", k, {"star_center": hub})
            elif family == "BRIDGE_NODE":
                if not community_a or not community_b: community_a, community_b = group[:1], group[1:]
                bridge = hub
                for k in range(min(6, len(community_a), len(community_b))):
                    a = community_a[k]; b = community_b[k]
                    add_injected(a, bridge if a != bridge else b, "reply", k, {"bridge_candidate": bridge})
                    add_injected(bridge, b if b != bridge else a, "reply", k+6, {"bridge_candidate": bridge})
            elif family == "CASCADE_SHAPE":
                cascade_pool=group[:]
                rng.shuffle(cascade_pool)
                cascade=cascade_pool[:min(10,max(5,len(group)//2))]
                for k in range(1, len(cascade)):
                    add_injected(cascade[k-1], cascade[k], "reply", k,
                                 {"thread_id": f"ai_cascade_{seed}_{wid}_{family}", "cascade_depth": k,
                                  "root_event_id": f"synthetic_root_{seed}_{wid}_{family}",
                                  "parent_event_id": f"synthetic_cascade_parent_{k-1}"})
            elif family == "SOCKPUPPET_CLUSTER":
                aliases = []
                for k in range(4):
                    nid = f"ai_sockpuppet_{seed}_{wid}_{k}"
                    if nid not in nodes:
                        nodes[nid] = {"node_id": nid, "role": "coordinated_synthetic_actor", "created_window": wid,
                                      "spawned": True, "spawner_id": hub, "cohort": "controlled_sockpuppet_pattern",
                                      "metadata": {"identity_scope": "synthetic_controlled_alias", "simulated_operator_id": operator,
                                                   "not_real_identity_inference": True}}
                        active.append(nid); aliases.append(nid)
                for k, src in enumerate(aliases): add_injected(src, hub, "reply", k, {"simulated_operator_id": operator, "controlled_alias": True})
                for k in range(len(aliases)-1): add_injected(aliases[k], aliases[k+1], "mention", k+5, {"simulated_operator_id": operator, "controlled_alias": True})
            elif family == "COMMUNITY_PERTURBATION":
                for k in range(min(8, len(community_a), len(community_b))):
                    add_injected(community_a[k], community_b[k], "reply", k, {"community_perturbation": True})
                    if k % 2 == 0: add_injected(community_b[k], community_a[k], "reply", k+8, {"community_perturbation": True})
            elif family == "NETWORK_STRUCTURAL_CHANGE":
                for k in range(min(12, len(group)-1)):
                    add_injected(group[k], group[(k+3) % len(group)], "reply", k, {"structural_change": "cross-community_rewire"})
            label["injection_event_count"] = sum(e.controlled_injection_label == 1 for e in window_events)
            label["injection_schedule_status"] = "executed"
        # Add active agent self-nodes through events even when no edge occurred.
    # Record simulation state and model metadata in labels without exposing human IDs.
    for wid in range(n_windows):
        label = window_labels[wid]
        label["ai_event_count"] = sum(e.window_id == wid for e in events)
        label["ai_population_size_at_window_end"] = sum(int(v.get("created_window", 0)) <= wid for v in nodes.values())
        label["llm_status"] = ("disabled" if llm_client is None else
                                ("runtime_used_in_window" if label.get("llm_text_success") else
                                 "configured_fallback_or_not_scheduled"))
    return events, nodes, window_labels
