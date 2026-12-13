from __future__ import annotations
import csv, gzip, hashlib, json, math, secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from .types import HumanEvent, Stimulus
from .sentiment import score_text

class IngestionError(ValueError):
    pass

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace", newline="") if path.suffix.lower() == ".gz" else path.open("r", encoding="utf-8-sig", errors="replace", newline="")

def parse_timestamp(value: Any, unit: str = "auto") -> float:
    if isinstance(value, (int, float)):
        v = float(value)
        if not math.isfinite(v): raise ValueError("non-finite timestamp")
        u = unit
        if u == "auto": u = "ms" if abs(v) >= 1e12 else "s"
        if u == "iso": raise ValueError("numeric timestamp cannot use unit=iso")
        return v / 1000.0 if u == "ms" else v
    s = str(value or "").strip()
    if not s: raise ValueError("empty timestamp")
    try:
        v = float(s)
        return parse_timestamp(v, unit)
    except ValueError:
        if unit not in ("auto", "iso"): raise
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()

def _norm_id(raw: Any, prefix: str, salt: bytes) -> str:
    s = str(raw or "").strip()
    if not s: raise ValueError("empty node identifier")
    return f"{prefix}_{hashlib.sha256(salt + s.encode('utf-8', 'replace')).hexdigest()[:18]}"

def _rows(path: Path, fmt: str):
    if fmt == "comments":
        low=path.name.lower()
        fmt="tsv" if low.endswith((".tsv", ".tsv.gz")) else ("jsonl" if low.endswith((".jsonl", ".jsonl.gz")) else "csv")
    if fmt == "auto":
        suf = path.name.lower()
        if suf.endswith(".csv") or suf.endswith(".csv.gz"): fmt = "csv"
        elif suf.endswith(".tsv") or suf.endswith(".tsv.gz"): fmt = "tsv"
        elif suf.endswith(".jsonl") or suf.endswith(".jsonl.gz"): fmt = "jsonl"
        else: fmt = "snap"
    with _open_text(path) as f:
        if fmt in ("csv", "tsv"):
            yield from csv.DictReader(f, delimiter="\t" if fmt == "tsv" else ",")
        elif fmt in ("jsonl", "ndjson"):
            for line in f:
                line = line.strip()
                if line: yield json.loads(line)
        elif fmt in ("snap", "whitespace", "edge_list"):
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "%")): continue
                parts = stripped.split()
                if len(parts) < 3: raise IngestionError("SNAP edge-list needs source target timestamp per row")
                rec = {"source": parts[0], "target": parts[1], "timestamp": parts[2]}
                if len(parts) > 3: rec["interaction_type"] = parts[3]
                if len(parts) > 4: rec["text"] = " ".join(parts[4:])
                yield rec
        else: raise IngestionError(f"Unsupported format: {fmt}")

def load_human_events(path: str | Path, *, fmt: str = "auto", source_col: str = "source", target_col: str = "target",
                      timestamp_col: str = "timestamp", type_col: str | None = "interaction_type",
                      text_col: str | None = "text", stimulus_col: str | None = "stimulus_id", topic_col: str | None = "topic",
                      timestamp_unit: str = "auto", store_text: bool = False, pseudonym_salt: bytes | None = None,
                      author_col: str = "author_id", comment_id_col: str = "comment_id", parent_id_col: str = "parent_id",
                      thread_id_col: str = "thread_id") -> tuple[list[HumanEvent], dict]:
    p = Path(path).expanduser().resolve()
    if not p.is_file(): raise FileNotFoundError(p)
    salt = pseudonym_salt or secrets.token_bytes(32)
    ids: dict[str, str] = {}
    def pid(raw):
        raw = str(raw or "").strip()
        if not raw: raise ValueError("empty node identifier")
        if raw not in ids: ids[raw] = _norm_id(raw, "human", salt)
        return ids[raw]
    events, skipped, issues, raw_text_count, unresolved_parent_count = [], 0, [], 0, 0
    comment_mode = fmt == "comments"
    source_format = fmt
    if comment_mode:
        low=p.name.lower()
        source_format="tsv" if low.endswith((".tsv", ".tsv.gz")) else ("jsonl" if low.endswith((".jsonl", ".jsonl.gz")) else "csv")
        rows=list(_rows(p,source_format))
        # Resolve parent comment IDs to pseudonymous authors in a second pass; no original IDs leave this process.
        id_to_author={}
        row_by_comment_id={}
        for row in rows:
            cid=str(row.get(comment_id_col) or "").strip(); author=str(row.get(author_col) or "").strip()
            if cid and author:
                id_to_author[cid]=author
                row_by_comment_id[cid]=row
        root_cache={}
        def thread_root(row):
            current=str(row.get(comment_id_col) or "").strip()
            origin=current
            seen=[]; seen_set=set()
            while current and current not in seen_set:
                if current in root_cache:
                    current=root_cache[current]
                    break
                seen.append(current); seen_set.add(current)
                parent=str((row_by_comment_id.get(current) or {}).get(parent_id_col) or "").strip()
                if not parent or parent not in id_to_author:
                    break
                current=parent
            root=current or origin or "thread_unknown"
            for item in seen:
                root_cache[item]=root
            return root
        for row_no,row in enumerate(rows,start=1):
            try:
                author=str(row.get(author_col) or "").strip(); cid=str(row.get(comment_id_col) or "").strip()
                if not author or not cid: raise ValueError(f"comments format requires {author_col} and {comment_id_col}")
                epoch=parse_timestamp(row.get(timestamp_col),timestamp_unit)
                parent=str(row.get(parent_id_col) or "").strip()
                parent_author=id_to_author.get(parent) if parent else None
                actor_pid=pid(author)
                if parent and parent_author and parent_author != author:
                    src,dst=pid(parent_author),actor_pid; typ="reply"
                else:
                    src,dst=actor_pid,None; typ="post"
                    if parent and not parent_author: unresolved_parent_count += 1
                text=str(row.get(text_col) or "").strip() if text_col else ""
                text=text or None
                if text: raw_text_count += 1
                sent=score_text(text)
                stim=str(row.get(stimulus_col) or "").strip() or None if stimulus_col else None
                topic=str(row.get(topic_col) or "").strip() or None if topic_col else None
                explicit_thread=str(row.get(thread_id_col) or "").strip() if thread_id_col else ""
                root_id=("explicit:"+explicit_thread) if explicit_thread else ("root:"+thread_root(row))
                thread_hash="human_thread_"+hashlib.sha256(salt+root_id.encode("utf-8","replace")).hexdigest()[:14]
                comment_hash=hashlib.sha256(salt+cid.encode("utf-8","replace")).hexdigest()[:18]
                parent_hash=hashlib.sha256(salt+parent.encode("utf-8","replace")).hexdigest()[:18] if parent else None
                eid=hashlib.sha256(salt+f"comment|{row_no}|{cid}|{epoch:.6f}".encode()).hexdigest()[:24]
                meta={"actor_node_id":actor_pid,"thread_id":thread_hash,"comment_id_hash":comment_hash,"parent_comment_hash":parent_hash,
                      "parent_author_resolved":bool(parent_author),"cascade_metadata_available":bool(parent or explicit_thread),
                      "event_semantics":"parent_author_to_replier" if typ=="reply" else "root_post_activity"}
                events.append(HumanEvent(eid,epoch,src,dst,typ,text if store_text else None,stim,topic,sent,row_no,meta))
            except Exception as exc:
                skipped+=1
                if len(issues)<20: issues.append({"row":row_no,"error":str(exc)})
    else:
        for row_no,row in enumerate(_rows(p, fmt), start=1):
            try:
                if source_col not in row or target_col not in row or timestamp_col not in row:
                    raise ValueError(f"missing required columns ({source_col}, {target_col}, {timestamp_col})")
                src=pid(row[source_col]); target_raw=str(row.get(target_col) or "").strip(); dst=pid(target_raw) if target_raw else None
                epoch=parse_timestamp(row[timestamp_col], timestamp_unit)
                text = str(row.get(text_col) or "").strip() if text_col else ""
                text = text or None
                sent = score_text(text)
                if text: raw_text_count += 1
                typ = str(row.get(type_col) or "interaction").strip().lower() if type_col else "interaction"
                stim = str(row.get(stimulus_col) or "").strip() or None if stimulus_col else None
                topic = str(row.get(topic_col) or "").strip() or None if topic_col else None
                eid_src = f"{row_no}|{epoch:.6f}|{src}|{dst or ''}|{typ}"
                eid = hashlib.sha256(salt+eid_src.encode()).hexdigest()[:24]
                metadata={"actor_node_id":src,"event_semantics":"source_to_target_interaction","cascade_metadata_available":False}
                explicit_thread=str(row.get(thread_id_col) or "").strip() if thread_id_col else ""
                if explicit_thread:
                    metadata["thread_id"]="human_thread_"+hashlib.sha256(salt+explicit_thread.encode()).hexdigest()[:14]
                    metadata["cascade_metadata_available"]=True
                if row.get(parent_id_col) is not None: metadata["parent_reference_present"]=bool(str(row[parent_id_col]).strip())
                events.append(HumanEvent(eid, epoch, src, dst, typ, text if store_text else None, stim, topic, sent, row_no, metadata))
            except Exception as exc:
                skipped += 1
                if len(issues) < 20: issues.append({"row": row_no, "error": str(exc)})
    events.sort(key=lambda e: (e.timestamp_epoch, e.event_id))
    if not events: raise IngestionError(f"No valid human events parsed; skipped={skipped}; sample_issues={issues[:3]}")
    meta = {"path": str(p), "file_sha256": sha256_file(p), "format": fmt, "valid_events": len(events), "skipped_rows": skipped,
            "unique_pseudonymous_nodes": len(ids), "source_identifier_pseudonymized": True,
            "pseudonym_salt_persisted": False, "raw_text_rows_seen": raw_text_count, "raw_human_text_stored": bool(store_text),
            "sentiment_available_rows": sum(e.sentiment is not None for e in events), "sample_parse_issues": issues,
            "unresolved_parent_reference_rows": unresolved_parent_count,"cascade_metadata_available":bool(comment_mode or any(e.metadata.get("cascade_metadata_available") for e in events)),
            "event_edge_semantics":"parent_author_to_replier for comment exports; source_to_target for edge-list exports",
            "timestamp_min_utc": datetime.fromtimestamp(events[0].timestamp_epoch, timezone.utc).isoformat(),
            "timestamp_max_utc": datetime.fromtimestamp(events[-1].timestamp_epoch, timezone.utc).isoformat()}
    return events, meta

def load_stimuli(path: str | Path | None, *, timestamp_col="timestamp", headline_col="headline", id_col="stimulus_id", topic_col="topic", timestamp_unit="auto") -> list[Stimulus]:
    if not path: return []
    p = Path(path).expanduser().resolve()
    if not p.is_file(): raise FileNotFoundError(p)
    items=[]
    with _open_text(p) as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames: raise IngestionError("Stimuli file must be a CSV with a header row")
        for i,row in enumerate(reader, start=1):
            headline=str(row.get(headline_col) or "").strip()
            if not headline: continue
            sid=str(row.get(id_col) or f"stim_{i:06d}").strip()
            epoch=parse_timestamp(row.get(timestamp_col), timestamp_unit)
            topic=str(row.get(topic_col) or "").strip() or None
            items.append(Stimulus(sid, epoch, headline[:2000], topic))
    items.sort(key=lambda s: (s.timestamp_epoch, s.stimulus_id))
    return items
