"""Persistence for engineer review data (app-created data only; never the source dataset).

- audit_log.csv: one append-only row per decision / edit (shared by every save path)
- reviews.json : bridge-level review fields (decision, notes, follow-up owner, due date),
                 written atomically and read back from disk before the UI calls it saved
- data_version : file timestamps the Bridge Brief cache is keyed on, so any saved change
                 (or refreshed findings) rebuilds the preview and download together
Source ratings and report findings are never edited here; the app has no source-correction
feature, so originals stay exactly as provided.
"""
import csv
import json
import os
from datetime import datetime

from config import DATA, OUT

AUDIT = OUT / "audit_log.csv"
REVIEWS = OUT / "reviews.json"
AUDIT_HEADER = ["timestamp", "finding_id", "bridge", "kind", "title", "decision",
                "engineer", "note", "evidence", "ai_model"]
REVIEW_FIELDS = {"decision": "Decision", "notes": "Notes", "followup_owner": "Follow-up owner",
                 "due_date": "Due date"}
DECISIONS = ["Not reviewed", "Approved for follow-up", "Needs field check", "No action needed"]


def now():
    return datetime.now().isoformat(timespec="seconds")


def append_audit(row: dict):
    new = not AUDIT.exists()
    with AUDIT.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(AUDIT_HEADER)
        w.writerow([row.get(k, "") for k in AUDIT_HEADER])


def load_reviews() -> dict:
    return json.loads(REVIEWS.read_text(encoding="utf-8")) if REVIEWS.exists() else {}


def get_review(sn: str) -> dict:
    return load_reviews().get(sn, {})


def save_review_field(sn: str, bridge: str, field: str, value, who: str) -> dict:
    """Persist one field, append an audit row, and return the record READ BACK from disk.
    Raises if the value on disk doesn't match what was saved."""
    if field not in REVIEW_FIELDS:
        raise ValueError(f"unknown review field {field}")
    value = "" if value is None else str(value)
    all_reviews = load_reviews()
    rec = dict(all_reviews.get(sn, {}))
    old = rec.get(field, "")
    if old == value:
        return rec
    ts = now()
    rec[field] = value
    rec["updated_by"], rec["updated_at"] = who, ts
    all_reviews[sn] = rec
    tmp = REVIEWS.with_suffix(".tmp")
    tmp.write_text(json.dumps(all_reviews, indent=1), encoding="utf-8")
    os.replace(tmp, REVIEWS)                       # atomic on the same volume
    append_audit({"timestamp": ts, "finding_id": "BRIDGE", "bridge": bridge, "kind": "REVIEW",
                  "title": REVIEW_FIELDS[field], "decision": f"{REVIEW_FIELDS[field]} changed",
                  "engineer": who, "note": f"{old or '(empty)'} -> {value or '(empty)'}",
                  "evidence": "", "ai_model": "none (engineer input)"})
    back = get_review(sn)
    if back.get(field) != value:
        raise IOError(f"{field} did not persist (disk has {back.get(field)!r})")
    return back


def _mtime(p):
    try:
        return p.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def data_version() -> tuple:
    """Changes whenever app-created data the brief reads is saved or refreshed."""
    return tuple(_mtime(OUT / n) for n in ("findings.json", "reports.json", "decisions.json",
                                           "audit_log.csv", "reviews.json", "bridgewatch.sqlite",
                                           "corrections.sqlite"))


def dataset_as_of() -> str:
    """The provided dataset is static files on disk (no live connection): report when they
    were last modified on this machine."""
    files = list(DATA.glob("*.csv")) + list(DATA.glob("*.sqlite"))
    ts = max((f.stat().st_mtime for f in files), default=None)
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "unknown"


def app_data_as_of() -> str:
    ts = max(data_version())
    return datetime.fromtimestamp(ts / 1e9).strftime("%Y-%m-%d %H:%M:%S") if ts else "unknown"
