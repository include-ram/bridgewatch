"""Single loader for the dataset tables + an auditable corrections layer.

The provided dataset files are never modified. A user can change any value in the
tables below; each change is stored as a correction in out/corrections.sqlite with the
ORIGINAL source value, the previous value, the new value, who, when and a required
reason, and an audit-log row. Every reader in the app goes through table(), so a saved
correction is visible everywhere immediately (queue/flags are recomputed, Bridge detail,
Bridge Brief, chatbot tools). Corrections can be reverted; nothing is deleted.

Report PDFs and the values printed in them are evidence documents and are not editable.
"""
import json
import re
import sqlite3
from datetime import datetime
from functools import lru_cache

import pandas as pd

from config import DATA, OUT

TABLES = {
    "bridges": {"file": "DERIVED_bridges.csv", "key": ["STRUCTURE_NUMBER_008"], "label": "DERIVED (NBI)",
                "title": "Bridges (NBI 2025)", "add_rows": False},
    "rating_history": {"file": "DERIVED_rating_history.csv", "key": ["CURRENT_STRUCTURE_NUMBER_008", "NBI_YEAR"],
                       "label": "DERIVED (NBI history)", "title": "Rating history (NBI 1992-2025)", "add_rows": False},
    "work_orders": {"file": "SIMULATED_work_orders.csv", "key": ["WORK_ORDER_ID"], "label": "SIMULATED",
                    "title": "Work orders", "add_rows": True},
    "crews": {"file": "SIMULATED_crews_calendar.csv", "key": ["CREW"], "label": "SIMULATED",
              "title": "Crew calendar", "add_rows": False},
    "unit_costs": {"file": "DERIVED_unit_costs.csv", "key": ["source_pdf", "item_no"], "label": "DERIVED",
                   "title": "Unit costs (bid prices)", "add_rows": False},
    "projects": {"file": "DERIVED_projects.csv", "key": ["project_id", "description"], "label": "DERIVED",
                 "title": "Design-build projects", "add_rows": False},
    "elements": {"file": "DERIVED_elements.csv", "key": ["STRUCTURE_NUMBER_008", "ELEMENT_NO", "PARENT_ELEMENT_NO"],
                 "label": "DERIVED", "title": "Element conditions", "add_rows": False},
    "storms": {"file": "PUBLIC_storm_events.csv", "key": ["EVENT_ID"], "label": "PUBLIC",
               "title": "NOAA storm events", "add_rows": False},
}
DB = OUT / "corrections.sqlite"

# light validation for fields whose format the app relies on
RATING_COLS = {"DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CHANNEL_COND_061",
               "CULVERT_COND_062"}
DATE_COLS = {"DATE_OPENED", "DATE_CLOSED", "BOOKED_THROUGH"}
INT_COLS = {"ADT_029", "YEAR_BUILT_027", "DETOUR_KILOS_019", "HOURS_PER_WEEK_AVAILABLE", "CREW_SIZE"}
MMYY_COLS = {"DATE_OF_INSPECT_090"}
WO_STATUS = {"Open", "Scheduled", "Closed", "Deferred - winter"}


def validate(col: str, value: str) -> str | None:
    v = (value or "").strip()
    if col in RATING_COLS and not re.fullmatch(r"[0-9N]", v):
        return f"{col} must be a single digit 0-9 or N"
    if col in DATE_COLS and v and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return f"{col} must be a date YYYY-MM-DD"
    if col in INT_COLS and v and not v.isdigit():
        return f"{col} must be a whole number"
    if col in MMYY_COLS and not re.fullmatch(r"\d{3,4}", v):
        return f"{col} is NBI MMYY (e.g. 0924)"
    if col == "STATUS" and v not in WO_STATUS:
        return f"STATUS must be one of {sorted(WO_STATUS)}"
    return None


def _con():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS corrections(
        id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, who TEXT, reason TEXT, tbl TEXT, row_key TEXT,
        col TEXT, source_value TEXT, previous_value TEXT, new_value TEXT, kind TEXT,
        active INTEGER DEFAULT 1, reverted_at TEXT, reverted_by TEXT, revert_reason TEXT)""")
    return con


def version() -> tuple:
    if not DB.exists():
        return (0, 0)
    con = _con()
    return con.execute("SELECT COALESCE(MAX(id),0), COALESCE(SUM(active),0) FROM corrections").fetchone()


@lru_cache(maxsize=16)
def base(name: str) -> pd.DataFrame:
    """The dataset file exactly as provided (read-only)."""
    d = pd.read_csv(DATA / TABLES[name]["file"], dtype=str, low_memory=False, keep_default_na=False)
    return d


def _key_of(row, keys):
    return json.dumps([str(row[k]) for k in keys])


@lru_cache(maxsize=32)
def _applied(name: str, ver: tuple) -> pd.DataFrame:
    d = base(name).copy()
    if not ver[0]:
        return d
    keys = TABLES[name]["key"]
    rows = _con().execute("SELECT row_key, col, new_value, kind FROM corrections WHERE tbl=? AND active=1 "
                          "ORDER BY id", (name,)).fetchall()
    if not rows:
        return d
    idx = {_key_of(r, keys): i for i, r in d.iterrows()}
    adds = []
    for row_key, col, new, kind in rows:
        if kind == "add":
            adds.append(json.loads(new))
        elif row_key in idx:
            d.at[idx[row_key], col] = new
        else:  # edit to a row that was itself added
            for a in adds:
                if _key_of(a, keys) == row_key:
                    a[col] = new
    if adds:
        d = pd.concat([d, pd.DataFrame(adds, dtype=str)], ignore_index=True).fillna("")
    return d


def table(name: str) -> pd.DataFrame:
    """Current data = provided file + active corrections. Use this everywhere."""
    return _applied(name, version())


def edits_for(name: str, key_values: list) -> dict:
    """{col: latest active correction} for one record, for 'edited' markers."""
    if not DB.exists():
        return {}
    rk = json.dumps([str(v) for v in key_values])
    out = {}
    for r in _con().execute("SELECT id, at, who, reason, col, source_value, previous_value, new_value, kind "
                            "FROM corrections WHERE tbl=? AND row_key=? AND active=1 ORDER BY id", (name, rk)):
        out[r[4]] = {"id": r[0], "at": r[1], "who": r[2], "reason": r[3], "source_value": r[5],
                     "previous_value": r[6], "new_value": r[7], "kind": r[8]}
    return out


def history(name: str = None, active_only: bool = False) -> pd.DataFrame:
    q = "SELECT * FROM corrections" + (" WHERE tbl=?" if name else "") + \
        (" AND active=1" if (name and active_only) else (" WHERE active=1" if active_only else "")) + " ORDER BY id DESC"
    if not DB.exists():
        return pd.DataFrame()
    return pd.read_sql(q, _con(), params=(name,) if name else ())


def corrections_for_bridge(sn: str) -> list[dict]:
    """Active corrections touching one bridge: its NBI row, its rating-history rows, its
    elements, and work orders on it (edited or added)."""
    h = history(active_only=True)
    if h.empty:
        return []
    wo_ids = set(table("work_orders").query("STRUCTURE_NUMBER_008 == @sn").WORK_ORDER_ID)
    out = []
    for r in h.to_dict("records"):
        key = json.loads(r["row_key"])
        if (r["tbl"] in ("bridges", "rating_history", "elements") and key[0] == sn) or \
           (r["tbl"] == "work_orders" and (key[0] in wo_ids or sn in (r["new_value"] or ""))):
            out.append(r)
    return out


def _audit(row):
    import review_store as RS
    RS.append_audit(row)


def _recompute():
    """Flags depend on bridges / work orders / crews / costs / projects - recompute them now."""
    import checks
    checks.run()


def save(name: str, changes: list[dict], who: str, reason: str) -> list[int]:
    """changes: [{"key": [..], "col": c, "new": v}] or [{"add": {col: v, ...}}].
    All-or-nothing: validates everything first, then writes in one transaction."""
    if not (reason or "").strip():
        raise ValueError("A reason is required for every change")
    if not (who or "").strip():
        raise ValueError("Signed-in name is required")
    spec = TABLES[name]
    keys = spec["key"]
    cur = table(name)
    src = base(name)
    cur_idx = {_key_of(r, keys): r for _, r in cur.iterrows()}
    src_idx = {_key_of(r, keys): r for _, r in src.iterrows()}
    rows, errors = [], []
    for ch in changes:
        if "add" in ch:
            if not spec["add_rows"]:
                errors.append(f"{spec['title']}: adding rows is not supported")
                continue
            new = {c: str(ch["add"].get(c, "") or "") for c in src.columns}
            if not all(new[k] for k in keys):
                errors.append(f"new row needs {keys}")
                continue
            rk = _key_of(new, keys)
            if rk in cur_idx:
                errors.append(f"{rk} already exists")
                continue
            errors += [e for c, v in new.items() if (e := validate(c, v))]
            rows.append((rk, "*", None, None, json.dumps(new), "add"))
            continue
        rk = json.dumps([str(v) for v in ch["key"]])
        col, new = ch["col"], "" if ch["new"] is None else str(ch["new"]).strip()
        if col in keys:
            errors.append(f"{col} is a record key and cannot be changed")
            continue
        if rk not in cur_idx:
            errors.append(f"record {rk} not found")
            continue
        prev = str(cur_idx[rk][col])
        if prev == new:
            continue
        if (e := validate(col, new)):
            errors.append(e)
            continue
        srcv = str(src_idx[rk][col]) if rk in src_idx else None
        rows.append((rk, col, srcv, prev, new, "edit"))
    if errors:
        raise ValueError("; ".join(errors))
    if not rows:
        return []
    at = datetime.now().isoformat(timespec="seconds")
    con = _con()
    ids = []
    with con:
        for rk, col, srcv, prev, new, kind in rows:
            c = con.execute("INSERT INTO corrections(at, who, reason, tbl, row_key, col, source_value, previous_value,"
                            " new_value, kind) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (at, who, reason.strip(), name, rk, col, srcv, prev, new, kind))
            ids.append(c.lastrowid)
    for (rk, col, srcv, prev, new, kind), cid in zip(rows, ids):
        _audit({"timestamp": at, "finding_id": f"C{cid}", "bridge": rk, "kind": "CORRECTION",
                "title": f"{spec['title']}: {col}" if kind == "edit" else f"{spec['title']}: new row",
                "decision": "Data corrected" if kind == "edit" else "Row added", "engineer": who,
                "note": f"{prev!r} -> {new!r} (source value {srcv!r}); reason: {reason.strip()}"
                if kind == "edit" else f"added {new}; reason: {reason.strip()}",
                "evidence": f"corrections.sqlite id {cid}", "ai_model": "none (engineer input)"})
    _recompute()
    return ids


def revert(cid: int, who: str, reason: str):
    if not (reason or "").strip():
        raise ValueError("A reason is required to revert a change")
    con = _con()
    r = con.execute("SELECT tbl, row_key, col, previous_value, new_value, active FROM corrections WHERE id=?",
                    (cid,)).fetchone()
    if not r or not r[5]:
        raise ValueError(f"correction {cid} not found or already reverted")
    at = datetime.now().isoformat(timespec="seconds")
    with con:
        con.execute("UPDATE corrections SET active=0, reverted_at=?, reverted_by=?, revert_reason=? WHERE id=?",
                    (at, who, reason.strip(), cid))
    _audit({"timestamp": at, "finding_id": f"C{cid}", "bridge": r[1], "kind": "CORRECTION",
            "title": f"{TABLES[r[0]]['title']}: {r[2]}", "decision": "Correction reverted", "engineer": who,
            "note": f"reverted {r[4]!r}; reason: {reason.strip()}", "evidence": f"corrections.sqlite id {cid}",
            "ai_model": "none (engineer input)"})
    _recompute()
