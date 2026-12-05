"""The agent's five tools. Plain Python; the model only chooses which to call.

Every row carries an id and a source label (PUBLIC / DERIVED / SIMULATED).
Unknown ids return [] instead of guessing.
"""
import json
import re
import sqlite3
from functools import lru_cache

import pandas as pd

from config import AS_OF, DATA, OUT

LABEL = {"bridges": "DERIVED (NBI 2025)", "history": "DERIVED (NBI 1992-2025)",
         "work_orders": "SIMULATED work-order records (synthetic, not real jobs)", "crews": "SIMULATED crew calendar", "sim_report": "SIMULATED report",
         "public_report": "PUBLIC report"}


def _bridges():
    # current data = provided file + active user corrections (data_store); recomputed on change
    import data_store as DS
    return _bridges_v(DS.version())


@lru_cache(maxsize=8)
def _bridges_v(_ver):
    import data_store as DS
    b = DS.table("bridges").copy()
    b["REGION"] = b.HIGHWAY_DISTRICT_002.map(lambda d: "Western Mass" if d == "01" else "Greater Boston")
    b["BDEPT"] = b.STRUCTURE_NUMBER_008.str[0] + "-" + b.STRUCTURE_NUMBER_008.str[1:3] + "-" + b.STRUCTURE_NUMBER_008.str[3:6]
    return b


def _history():
    import data_store as DS
    return DS.table("rating_history")


def _wo():
    import data_store as DS
    return DS.table("work_orders")


def _edited(table, key_values):
    """Fields of this record changed by a user correction: {col: {source_value, new_value, who, at, reason}}."""
    import data_store as DS
    e = DS.edits_for(table, key_values)
    return {c: {k: v[k] for k in ("source_value", "new_value", "who", "at", "reason")} for c, v in e.items()} or None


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
def _item90(v):
    """NBI Item 90 is MMYY (CSV drops the leading zero): month/year only, never a day."""
    from checks import nbi_month_text
    s = str(v or "").strip()
    return {"raw": s, "mmyy": s.zfill(4), "month_year": nbi_month_text(s)} if s.isdigit() else None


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
             "adt": r.ADT_029, "nbi_last_inspection_item90": _item90(r.DATE_OF_INSPECT_090),
             "edited_fields": _edited("bridges", [r.STRUCTURE_NUMBER_008]),
             "label": LABEL["bridges"]} for r in b.head(limit).itertuples()]


def get_bridge_history(bridge_id: str) -> list[dict]:
    sn = resolve(bridge_id)
    if not sn:
        return []
    h = _history()
    h = h[h.CURRENT_STRUCTURE_NUMBER_008 == sn].sort_values("NBI_YEAR")
    return [{"bridge_id": sn, "year": r.NBI_YEAR, "deck": r.DECK_COND_058,
             "super": r.SUPERSTRUCTURE_COND_059, "sub": r.SUBSTRUCTURE_COND_060,
             "channel": r.CHANNEL_COND_061, "culvert": r.CULVERT_COND_062,
             "nbi_last_inspection_item90": _item90(r.DATE_OF_INSPECT_090),
             "edited_fields": _edited("rating_history", [r.CURRENT_STRUCTURE_NUMBER_008, r.NBI_YEAR]),
             "source": "NBI inventory record - NOT an inspection report",
             "label": LABEL["history"]} for r in h.itertuples()]


def get_report_evidence(bridge_id: str = None, report: str = None, page: int = None) -> dict:
    """What an inspection report itself says: the reports on file for a bridge, the
    Items 58-62 ratings exactly as printed (with 1-based page), and optionally a page's text.
    Deterministic (no model). Never falls back to NBI: if nothing is found it says so."""
    import report_index as R
    sn = resolve(bridge_id) if bridge_id else None
    # a `report` argument is a file only if it names one (exact, or a .pdf name fragment);
    # anything else ("2025 routine inspection") is a hint. Files must belong to the named bridge.
    looks_like_file = bool(report) and (report.lower().endswith(".pdf") or "_" in report)
    by_file = [r for r in R.index() if looks_like_file and
               (r["file"] == report or report.lower().removesuffix(".pdf") in r["file"].lower())]
    if sn and by_file:
        mine = {x["file"] for x in R.reports_for(sn)}
        by_file = [r for r in by_file if r["file"] in mine]
    hint_note = None
    if by_file:
        reps = by_file
    elif sn:
        reps = R.reports_for(sn)
        if report:  # free-text hint such as "2025 routine inspection": narrow by year/type, never to empty
            h = report.lower()
            yrs = re.findall(r"(19|20)\d{2}", h) and re.findall(r"(?:19|20)\d{2}", h)
            narrowed = [r for r in reps
                        if (not yrs or (r["date"] or "")[:4] in yrs)
                        and (not any(t in h for t in ("routine", "special", "flood"))
                             or (r["report_type"] or "") in h or any(t in (r["report_type"] or "") for t in h.split()))]
            hint_note = (f"'{report}' is a report of a different bridge; ignored it" if looks_like_file and
                         any(report.lower().removesuffix(".pdf") in r["file"].lower() for r in R.index())
                         else f"'{report}' is not a file name; used it as a filter hint")
            if narrowed:
                reps = narrowed
            else:
                hint_note += " (no report matched the hint, so all reports for this bridge are listed)"
    else:
        reps = []
    base = {"source": "inspection report PDF", "bridge_id": sn,
            "separate_source_note": "NBI history (get_bridge_history) is a separate DERIVED source; "
                                    "never present it as what a report says."}
    if not reps:
        return base | {"status": "not_found",
                       "message": f"No inspection report on file for {bridge_id or report}.",
                       "searched": {"bridge_id": bridge_id, "normalized": sn, "report": report,
                                    "folders": sorted({r['folder'] for r in R.index()})}}
    out = []
    for r in reps:
        ratings = R.read_ratings(r["file"]) if r["has_text"] else {}
        row = {k: r[k] for k in ("file", "label", "report_type", "date", "pages", "structure_number")}
        # `label` stays the short key (PUBLIC / SIMULATED) the app, brief and evidence code use;
        # `source_label` is the descriptive text the agent should repeat next to the claim.
        row["source_label"] = ("PUBLIC report (real, published inspection report)" if r["label"] == "PUBLIC"
                               else "SIMULATED report (synthetic; not a real inspection)")
        row["ratings"] = list(ratings.values())
        st41 = R.read_status(r["file"]) if r["has_text"] and r["label"] == "PUBLIC" else None
        if st41:
            row["status_as_printed"] = st41
        if not r["has_text"]:
            row["ratings_status"] = "scanned image, no text layer - not read"
        elif not ratings:
            row["ratings_status"] = "no Items 58-62 rating table found in this report"
        if page and (report or len(reps) == 1):
            row["page_text"] = R.page_text(r["file"], int(page))
        out.append(row)
    return base | {"status": "found", "reports": out} | ({"note": hint_note} if hint_note else {})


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
        if f["id"] in {o["finding_id"] for o in out}:
            continue                                   # one row per finding id
        out.append({"finding_id": f["id"], "bridge_id": f["structure_number"], "bdept": f["bdept"],
                    "town": f["town"], "kind": f["kind"], "tier": f["tier"], "title": f["title"],
                    "detail": f["detail"][:400], "report": ev.get("file"), "page": ev.get("page"),
                    # each claim keeps its own source label and page
                    "evidence": [{k: e[k] for k in ("file", "page", "dataset", "rule", "role", "note", "label")
                                  if k in e} for e in f["evidence"]],
                    "related_work_orders": f.get("related_work_orders"),
                    "matching_work_orders": f.get("matching_work_orders"),
                    "label": f.get("label", LABEL["sim_report"])})
    db = OUT / "bridgewatch.sqlite"
    public = []
    if db.exists():
        import report_index as R
        # match reports to bridges by the structure number printed in the PDF (report index),
        # not by file-name substring (files like ashfield_apple_valley_... have no BR. DEPT. NO.)
        files_for = {r["file"] for r in R.reports_for(sn)} if sn else None
        con = sqlite3.connect(db)
        for rep, page, idx, data, verified in con.execute(
                "SELECT report, page, idx, data, verified FROM llm_findings WHERE verified=1"):
            d = json.loads(data)
            if component and component.lower()[:4] not in (d["component"] or ""):
                continue
            if files_for is not None and rep not in files_for:
                continue
            public.append({"finding_id": f"P:{rep}:{page}:{idx}", "report": rep, "page": page,
                           "component": d["component"], "title": d["observed_condition"],
                           "quote": d["evidence_quote"], "label": LABEL["public_report"]})
    # public (real) report findings first when a bridge is named, so they aren't cut by the limit
    return (public + out)[:limit] if sn else (out + public)[:limit]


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
             "status": r.STATUS, "edited_fields": _edited("work_orders", [r.WORK_ORDER_ID]),
             "label": LABEL["work_orders"]} for r in w.head(limit).itertuples()]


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


def winter_blocked(on: "date", restriction: str, task_type: str) -> bool:
    """'No deck concrete or joint work Dec 1 - Mar 31' blocks deck/joint tasks on dates in that window."""
    return (task_type in WINTER_TASKS and "No deck concrete or joint work" in str(restriction)
            and (on.month == 12 or on.month <= 3))


def check_crew_fit(task_type: str, region: str = None, on_date: str = None) -> list[dict]:
    """Deterministic crew fit for a requested date (default: today in the app, AS_OF).
    Returns one row per crew with the fields that decided it. BOOKED_THROUGH is reported
    as 'booked through', never as an availability slot."""
    from datetime import date as _date
    import data_store as DS
    crews = DS.table("crews")
    if task_type not in TASK_KEYWORDS:
        return [{"result": "Needs staff to choose task type", "why": f"unknown task type '{task_type}'",
                 "valid_task_types": list(TASK_KEYWORDS), "label": LABEL["crews"]}]
    try:
        on = _date.fromisoformat(on_date) if on_date else AS_OF
    except ValueError:
        return [{"result": "Needs staff input", "why": f"bad date '{on_date}' (use YYYY-MM-DD)",
                 "label": LABEL["crews"]}]
    if region:
        d = "District 1" if region.lower().startswith("west") else "District 6"
        crews = crews[crews.DISTRICT.str.startswith(d)]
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
        why = (f"CAN_DO includes '{CANDO_WORDS[task_type]}'; BOOKED_THROUGH {c.BOOKED_THROUGH} "
               "(booked through that date - not a confirmed availability slot)")
        if winter_blocked(on, c.WINTER_RESTRICTION, task_type):
            rows.append({"crew": c.CREW, "requested_date": on.isoformat(),
                         "result": f"Blocked on {on.isoformat()} by winter restriction",
                         "why": f"WINTER_RESTRICTION: '{c.WINTER_RESTRICTION}'; " + why, "label": LABEL["crews"]})
            continue
        rows.append({"crew": c.CREW, "requested_date": on.isoformat(), "result": "Possible fit",
                     "why": why, "label": LABEL["crews"]})
    blocked = [r for r in rows if r["result"].startswith("Blocked")]
    if not any(r["result"] == "Possible fit" for r in rows):
        if blocked:
            rows.insert(0, {"result": f"Blocked on {on.isoformat()}: winter restriction",
                            "why": f"{len(blocked)} crew(s) list this task but the winter restriction blocks it "
                                   f"on {on.isoformat()}; staff to choose a date outside Dec 1 - Mar 31 or a "
                                   "contract crew", "label": LABEL["crews"]})
        else:
            rows.insert(0, {"result": "Possible contractor review", "why": "no crew lists this task",
                            "label": LABEL["crews"]})
    return rows


TOOLS = {"find_bridges": find_bridges, "get_bridge_history": get_bridge_history,
         "get_report_evidence": get_report_evidence,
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
     "description": "NBI inventory condition ratings by year 1992-2025 (DERIVED). This is NOT what an "
                    "inspection report says; for report contents use get_report_evidence.",
     "parameters": {"type": "object", "properties": {"bridge_id": {"type": "string"}},
                    "required": ["bridge_id"]}}},
    {"type": "function", "function": {"name": "get_report_evidence",
     "description": "What an inspection REPORT itself says: reports on file for a bridge, Items 58-62 "
                    "ratings exactly as printed with 1-based page numbers, and optionally one page's text. "
                    "Use this (not get_bridge_history) for any question about a report's ratings or pages.",
     "parameters": {"type": "object", "properties": {
         "bridge_id": {"type": "string", "description": "e.g. A-13-025, A-13-025 0FJ, A13025-0FJ-MUN-NBI"},
         "report": {"type": "string", "description": "PDF file name, if known"},
         "page": {"type": "integer", "description": "1-based page to return text for"}}}}},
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
     "description": "Rule-based crew fit for a task type on a date (SIMULATED crew calendar); shows the "
                    "fields that decided it. BOOKED_THROUGH is 'booked through', not an availability slot.",
     "parameters": {"type": "object", "properties": {
         "task_type": {"type": "string", "enum": list(TASK_KEYWORDS)},
         "region": {"type": "string", "enum": ["Greater Boston", "Western Mass"]},
         "on_date": {"type": "string", "description": "requested work date YYYY-MM-DD (default today)"}},
         "required": ["task_type"]}}},
]
