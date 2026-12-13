"""Source adapters for finite, paginated live JSON feeds.

The adapter captures normalized provider records into a temporary JSONL spool, then the
same timestamp-faithful observatory pipeline replays them. This is bounded polling + replay,
not a claimed low-latency Kafka/WebSocket streaming service.
"""
from __future__ import annotations
import hashlib, json, os, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

class LiveSourceError(RuntimeError):
    pass

def _nested_get(data: Any, dotted_path: str):
    if not dotted_path:
        return data
    cur = data
    for part in dotted_path.split("."):
        if isinstance(cur, dict): cur = cur.get(part)
        else: return None
    return cur

def _safe_endpoint(url: str) -> str:
    parsed=urlparse(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ValueError("live endpoint must be an absolute HTTP(S) URL")
    local=parsed.hostname.lower() in {"localhost","127.0.0.1","::1"}
    if parsed.scheme != "https" and not local:
        raise ValueError("remote live endpoints must use HTTPS; plain HTTP is allowed only for localhost")
    return url

def capture_live_json_endpoint(endpoint: str, output_path: str | Path, *, duration_seconds: float,
                               poll_interval_seconds: float = 5.0, max_events: int = 10000,
                               timeout_seconds: float = 15.0, events_path: str = "events",
                               id_field: str = "id", timestamp_field: str = "timestamp",
                               cursor_field: str = "next_cursor", cursor_param: str = "",
                               since_param: str = "since", token_env: str | None = "OBSERVATORY_API_TOKEN",
                               initial_since: str | None = None, max_consecutive_errors: int = 5) -> dict:
    """Poll a cursor/since-style JSON endpoint for a bounded interval and spool JSONL.

    Responses may be a list, {events:[...]}, {data:[...]}, or any list at ``events_path``.
    The event records must already match the field names chosen for the CLI's column mapping.
    Auth tokens are read from the environment and are never written to the manifest.
    """
    url=_safe_endpoint(str(endpoint))
    if duration_seconds <= 0 or poll_interval_seconds <= 0 or max_events < 1 or timeout_seconds <= 0:
        raise ValueError("duration, poll interval, timeout and max_events must be positive")
    token=os.environ.get(token_env, "") if token_env else ""
    if token_env and not token:
        # Optional authentication: an unset environment variable does not make a public endpoint fail.
        token=None
    out=Path(output_path); out.parent.mkdir(parents=True, exist_ok=True)
    start=time.monotonic(); end=start+float(duration_seconds)
    started_utc=datetime.now(timezone.utc).isoformat()
    seen=set(); rows_written=0; duplicates_skipped=0; polls=0; errors=[]; cursor=None; latest_since=initial_since
    latest_epoch=None
    mode="w"
    with out.open(mode, encoding="utf-8", newline="\n") as handle:
        consecutive_errors=0
        while time.monotonic() < end and rows_written < max_events:
            polls += 1
            parsed=urlparse(url); query=urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
            if cursor and cursor_param: query[cursor_param]=[cursor]
            elif latest_since and since_param: query[since_param]=[str(latest_since)]
            query_string=urllib.parse.urlencode(query, doseq=True)
            req_url=parsed._replace(query=query_string).geturl()
            headers={"Accept":"application/json", "User-Agent":"TemporalSNA-ComparativeObservatory/1.5.1"}
            if token: headers["Authorization"]="Bearer "+token
            request=urllib.request.Request(req_url,headers=headers,method="GET")
            try:
                with urllib.request.urlopen(request, timeout=float(timeout_seconds)) as response:
                    payload=json.loads(response.read().decode("utf-8"))
                if isinstance(payload,list): records=payload
                else:
                    records=_nested_get(payload,events_path)
                    if records is None and isinstance(payload,dict):
                        records=payload.get("data")
                        if isinstance(records,dict): records=records.get("items") or records.get("events")
                    if records is None and isinstance(payload,dict) and any(k in payload for k in ("source","author_id","comment_id")):
                        records=[payload]
                if not isinstance(records,list):
                    raise LiveSourceError(f"response did not contain a list at events_path={events_path!r}")
                consecutive_errors=0
                for record in records:
                    if not isinstance(record,dict): continue
                    ident=record.get(id_field)
                    if ident is None:
                        ident=hashlib.sha256(json.dumps(record,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
                    ident=str(ident)
                    if ident in seen:
                        duplicates_skipped += 1
                        continue
                    seen.add(ident)
                    handle.write(json.dumps(record,ensure_ascii=False,sort_keys=True,default=str)+"\n")
                    rows_written += 1
                    raw_ts=record.get(timestamp_field)
                    if raw_ts is not None:
                        latest_since=str(raw_ts)
                        try:
                            val=float(raw_ts)
                            epoch=val/1000 if abs(val)>=1e12 else val
                            latest_epoch=max(latest_epoch or epoch,epoch)
                        except (ValueError,TypeError): pass
                    if rows_written >= max_events: break
                handle.flush()
                if isinstance(payload,dict):
                    next_cursor=_nested_get(payload,cursor_field)
                    if next_cursor is not None and str(next_cursor)!=str(cursor): cursor=str(next_cursor)
                    elif not records: cursor=None
            except Exception as exc:
                consecutive_errors += 1
                if len(errors)<20: errors.append(f"{type(exc).__name__}: {exc}")
                if consecutive_errors >= max_consecutive_errors and rows_written == 0:
                    raise LiveSourceError(f"live endpoint failed {consecutive_errors} consecutive times; sample={errors[-1]}") from exc
            if time.monotonic() < end and rows_written < max_events:
                time.sleep(min(float(poll_interval_seconds),max(0.0,end-time.monotonic())))
    if rows_written == 0:
        raise LiveSourceError("live source capture completed with zero unique events; see errors in caller logs")
    ended_utc=datetime.now(timezone.utc).isoformat()
    return {"schema_version":"dual_society_live_capture_v1","source_type":"bounded_http_json_poll_capture_then_timestamp_replay",
            "endpoint_redacted":urlparse(url)._replace(query="",fragment="").geturl(),"started_at_utc":started_utc,"ended_at_utc":ended_utc,
            "capture_duration_seconds":round(time.monotonic()-start,3),"polls":polls,"unique_events_written":rows_written,
            "duplicate_records_skipped":duplicates_skipped,"latest_event_timestamp_epoch":latest_epoch,
            "spool_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"spool_path":str(out),"spool_retained":True,
            "token_env_name":token_env if token else None,"errors":errors,
            "execution_semantics":"capture is bounded; after capture, observatory replays events in event-time order. This is not a continuous live dashboard/streaming engine."}
