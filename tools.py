"""The agent's five tools. Plain Python; the model only chooses which to call.

Every row carries an id and a source label (PUBLIC / DERIVED / SIMULATED).
Unknown ids return [] instead of guessing.
"""
import json
import sqlite3
from functools import lru_cache

import pandas as pd

from config import AS_OF, DATA, OUT

LABEL = {"bridges": "DERIVED (NBI 2025)", "history": "DERIVED (NBI 1992-2025)",
         "work_orders": "SIMULATED", "crews": "SIMULATED", "sim_report": "SIMULATED report",
         "public_report": "PUBLIC report"}


@lru_cache(maxsize=1)
def _bridges():
    b = pd.read_csv(DATA / "DERIVED_bridges.csv", dtype=str, low_memory=False)
    b["REGION"] = b.HIGHWAY_DISTRICT_002.map(lambda d: "Western Mass" if d == "01" else "Greater Boston")
    b["BDEPT"] = b.STRUCTURE_NUMBER_008.str[0] + "-" + b.STRUCTURE_NUMBER_008.str[1:3] + "-" + b.STRUCTURE_NUMBER_008.str[3:6]
    return b


@lru_cache(maxsize=1)
def _history():
    return pd.read_csv(DATA / "DERIVED_rating_history.csv", dtype=str, low_memory=False)


@lru_cache(maxsize=1)
def _wo():
    return pd.read_csv(DATA / "SIMULATED_work_orders.csv", dtype=str)


def _findings():
    return json.loads((OUT / "findings.json").read_text(encoding="utf-8"))


def resolve(bridge_id: str) -> str | None:
    """Accept a structure number, 'B-16-061', 'B-16-061 4RM' or 'B160614RM'."""
    if not bridge_id:
        return None
    b = _bridges()
    s = bridge_id.strip().upper().replace(" ", "")
    if s in set(b.STRUCTURE_NUMBER_008):
        return s
    key = s.replace("-", "")
    hits = b[b.STRUCTURE_NUMBER_008.str.startswith(key[:9])] if len(key) >= 9 else \
        b[b.STRUCTURE_NUMBER_008.str.startswith(key[:6])]
    return hits.STRUCTURE_NUMBER_008.iloc[0] if len(hits) == 1 else None


# ------------------------------------------------------------------ tools
def find_bridges(town: str = None, query: str = None, region: str = None, poor_only: bool = False,
                 limit: int = 15) -> list[dict]:
    b = _bridges()
    if town:
        b = b[b.TOWN.str.contains(town, case=False, na=False)]
    if region:
        b = b[b.REGION.str.contains(region.split()[0], case=False)]
    if query:
        q = query.upper()
        b = b[b.FACILITY_CARRIED_007.str.upper().str.contains(q, na=False, regex=False)
              | b.FEATURES_DESC_006A.str.upper().str.contains(q, na=False, regex=False)
              | b.STRUCTURE_NUMBER_008.str.contains(q.replace("-", ""), na=False, regex=False)]
    if poor_only:
        b = b[b.BRIDGE_CONDITION == "P"]
    return [{"bridge_id": r.STRUCTURE_NUMBER_008, "bdept": r.BDEPT, "town": r.TOWN,
             "region": r.REGION, "carries": r.FACILITY_CARRIED_007.strip(),
             "crosses": r.FEATURES_DESC_006A.strip(), "deck": r.DECK_COND_058,
             "super": r.SUPERSTRUCTURE_COND_059, "sub": r.SUBSTRUCTURE_COND_060,
             "condition": {"G": "Good", "F": "Fair", "P": "Poor"}.get(r.BRIDGE_CONDITION),
             "adt": r.ADT_029, "label": LABEL["bridges"]} for r in b.head(limit).itertuples()]


def get_bridge_history(bridge_id: str) -> list[dict]:
    sn = resolve(bridge_id)
    if not sn:
        return []
    h = _history()
    h = h[h.CURRENT_STRUCTURE_NUMBER_008 == sn].sort_values("NBI_YEAR")
    return [{"bridge_id": sn, "year": r.NBI_YEAR, "deck": r.DECK_COND_058,
             "super": r.SUPERSTRUCTURE_COND_059, "sub": r.SUBSTRUCTURE_COND_060,
             "channel": r.CHANNEL_COND_061, "culvert": r.CULVERT_COND_062,
             "label": LABEL["history"]} for r in h.itertuples()]


def get_report_findings(bridge_id: str = None, component: str = None, kind: str = None,
                        region: str = None, limit: int = 20) -> list[dict]:
    """Flags from the checks engine plus LLM-extracted findings from real reports."""
    out = []
    sn = resolve(bridge_id) if bridge_id else None
    if bridge_id and not sn:
        return []
    west = set(_bridges()[_bridges().REGION == "Western Mass"].STRUCTURE_NUMBER_008)
    for f in _findings():
        if sn and f["structure_number"] != sn:
            continue
        if kind and f["kind"] != kind.upper():
            continue
        if region and ((f["structure_number"] in west) != region.lower().startswith("west")):
            continue
        el = ((f.get("action") or {}).get("element") or "").lower()
        if component and component.lower()[:4] not in (el + " " + f["title"].lower()):
            continue
        ev = next((e for e in f["evidence"] if "file" in e), {})
        out.append({"finding_id": f["id"], "bridge_id": f["structure_number"], "bdept": f["bdept"],
                    "town": f["town"], "kind": f["kind"], "tier": f["tier"], "title": f["title"],
                    "detail": f["detail"][:240], "report": ev.get("file"), "page": ev.get("page"),
                    "work_order_match": "No matching work order found in this dataset"
                    if f["kind"] == "UNADDRESSED" else None,
                    "label": LABEL["sim_report"]})
    db = OUT / "bridgewatch.sqlite"
    if db.exists():
        con = sqlite3.connect(db)
        for rep, page, idx, data, verified in con.execute(
                "SELECT report, page, idx, data, verified FROM llm_findings WHERE verified=1"):
            d = json.loads(data)
            if component and component.lower()[:4] not in (d["component"] or ""):
                continue
            if sn and sn[:6] not in rep.upper().replace("-", ""):
                continue
            out.append({"finding_id": f"P:{rep}:{page}:{idx}", "report": rep, "page": page,
                        "component": d["component"], "title": d["observed_condition"],
                        "quote": d["evidence_quote"], "label": LABEL["public_report"]})
    return out[:limit]


def get_work_orders(bridge_id: str, since: str = None, limit: int = 25) -> list[dict]:
    sn = resolve(bridge_id)
    if not sn:
        return []
    w = _wo()
    w = w[w.STRUCTURE_NUMBER_008 == sn]
    if since:
        w = w[w.DATE_OPENED >= since]
    w = w.sort_values("DATE_OPENED", ascending=False)
    return [{"work_order_id": r.WORK_ORDER_ID, "bridge_id": sn, "date": r.DATE_OPENED,
             "work_type": r.WORK_TYPE, "category": r.CATEGORY, "crew": r.CREW,
             "status": r.STATUS, "label": LABEL["work_orders"]} for r in w.head(limit).itertuples()]


TASK_KEYWORDS = {
    "joint_repair": ["joint"], "deck_patching": ["pothole", "wearing surface", "deck patch", "spall"],
    "crack_sealing": ["crack", "seal"], "drain_cleaning": ["drain", "scupper"],
    "railing_repair": ["railing", "guardrail"], "signs": ["sign", "posting", "object marker"],
    "bearing_cleaning": ["bearing clean", "lubricate"],
    "structural_steel": ["section loss", "beam", "girder", "flange", "diaphragm", "steel repair"],
    "bearing_replacement": ["bearing replace", "frozen", "tipped"],
    "scour_countermeasure": ["scour", "undermin", "riprap"],
    "emergency_shoring": ["shoring", "temporary support", "load path"],
}
CANDO_WORDS = {"joint_repair": "Joints", "deck_patching": "deck patching", "crack_sealing": "deck patching",
               "drain_cleaning": "drains", "railing_repair": "railing", "signs": "signs",
               "bearing_cleaning": "bearings cleaning", "structural_steel": "structural repairs",
               "bearing_replacement": "structural repairs", "scour_countermeasure": "scour countermeasures",
               "emergency_shoring": "emergency shoring"}
CANNOT_WORDS = {"structural_steel": "Structural steel repair", "bearing_replacement": "bearing replacement",
                "scour_countermeasure": "scour countermeasures"}
WINTER_TASKS = {"joint_repair", "deck_patching", "crack_sealing"}


def task_type_for(text: str) -> str | None:
    t = (text or "").lower()
    for task, kws in TASK_KEYWORDS.items():
        if any(k in t for k in kws):
            return task
    return None


def check_crew_fit(task_type: str, region: str = None) -> list[dict]:
    """Deterministic crew fit. Returns one row per crew with the fields that decided it."""
    crews = pd.read_csv(DATA / "SIMULATED_crews_calendar.csv", dtype=str)
    if task_type not in TASK_KEYWORDS:
        return [{"result": "Needs staff to choose task type", "why": f"unknown task type '{task_type}'",
                 "valid_task_types": list(TASK_KEYWORDS), "label": LABEL["crews"]}]
    if region:
        d = "District 1" if region.lower().startswith("west") else "District 6"
        crews = crews[crews.DISTRICT.str.startswith(d)]
    winter = AS_OF.month in (12, 1, 2, 3)
    rows = []
    for c in crews.itertuples():
        cannot = str(c.CANNOT_DO) if isinstance(c.CANNOT_DO, str) else ""
        can = str(c.CAN_DO)
        if task_type in CANNOT_WORDS and CANNOT_WORDS[task_type].lower() in cannot.lower():
            rows.append({"crew": c.CREW, "result": "Excluded",
                         "why": f"CANNOT_DO includes '{CANNOT_WORDS[task_type]}'", "label": LABEL["crews"]})
            continue
        if CANDO_WORDS[task_type].lower() not in can.lower():
            rows.append({"crew": c.CREW, "result": "Not listed",
                         "why": f"CAN_DO does not mention '{CANDO_WORDS[task_type]}'", "label": LABEL["crews"]})
            continue
        why = f"CAN_DO includes '{CANDO_WORDS[task_type]}'; BOOKED_THROUGH {c.BOOKED_THROUGH} (earliest availability in the data)"
        if winter and task_type in WINTER_TASKS and "No deck concrete or joint work" in str(c.WINTER_RESTRICTION):
            why += f"; winter restriction applies: {c.WINTER_RESTRICTION}"
        rows.append({"crew": c.CREW, "result": "Possible fit", "why": why, "label": LABEL["crews"]})
    if not any(r["result"] == "Possible fit" for r in rows):
        rows.insert(0, {"result": "Possible contractor review", "why": "no crew lists this task",
                        "label": LABEL["crews"]})
    return rows


TOOLS = {"find_bridges": find_bridges, "get_bridge_history": get_bridge_history,
         "get_report_findings": get_report_findings, "get_work_orders": get_work_orders,
         "check_crew_fit": check_crew_fit}

TOOL_SPECS = [
    {"type": "function", "function": {"name": "find_bridges",
     "description": "Search the 200 bridges. Returns id, town, region, ratings, traffic.",
     "parameters": {"type": "object", "properties": {
         "town": {"type": "string"}, "query": {"type": "string", "description": "road, river or bridge number"},
         "region": {"type": "string", "enum": ["Greater Boston", "Western Mass"]},
         "poor_only": {"type": "boolean"}}}}},
    {"type": "function", "function": {"name": "get_bridge_history",
     "description": "Condition ratings by year 1992-2025 for one bridge.",
     "parameters": {"type": "object", "properties": {"bridge_id": {"type": "string"}},
                    "required": ["bridge_id"]}}},
    {"type": "function", "function": {"name": "get_report_findings",
     "description": "Findings and flags from inspection reports, each with report file and page. "
                    "kind: UNADDRESSED (no matching work order), NBI_MISMATCH, RAPID_DECLINE, POSTING, QA_URGENCY, TEXT_VS_RATING.",
     "parameters": {"type": "object", "properties": {
         "bridge_id": {"type": "string"}, "component": {"type": "string"},
         "kind": {"type": "string"}, "region": {"type": "string", "enum": ["Greater Boston", "Western Mass"]}}}}},
    {"type": "function", "function": {"name": "get_work_orders",
     "description": "Maintenance work orders for one bridge, newest first.",
     "parameters": {"type": "object", "properties": {"bridge_id": {"type": "string"},
                    "since": {"type": "string", "description": "YYYY-MM-DD"}}, "required": ["bridge_id"]}}},
    {"type": "function", "function": {"name": "check_crew_fit",
     "description": "Rule-based crew fit for a task type; shows the fields that decided it.",
     "parameters": {"type": "object", "properties": {
         "task_type": {"type": "string", "enum": list(TASK_KEYWORDS)},
         "region": {"type": "string", "enum": ["Greater Boston", "Western Mass"]}},
         "required": ["task_type"]}}},
]
