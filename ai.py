"""Drafting layer on top of llm.py. Drafts only - never decisions.

Forms follow MassDOT Bridge Inspection Handbook 4.7:
  - MassDOT-owned  -> Critical Deficiency Activity Log / Verification Form (Att. 4-13), to the DBE
  - Municipal      -> same form + cover letter signed by the District Highway Director (Att. 4-14)
  - Still open after 30 days -> Follow-Up Critical Deficiency memo (Att. 4-15/4-16; 4-17/4-18 municipal)
Every draft works offline as a filled template; with a model it is rewritten in plain language.
"""
import json
from datetime import date

from pydantic import BaseModel

import agent
import llm
from config import AS_OF, CRITICAL_FOLLOWUP_DAYS

FOOTER = "DRAFT for human review. Not an engineering determination."

SYSTEM = ("You draft documents for a MassDOT District Bridge Inspection Engineer. Use only facts in the "
          "provided JSON. Cite the report file and page. Never say a bridge is safe or unsafe, never assign "
          "a rating or severity. Say 'no matching work order found in this dataset', not 'ignored'. "
          "Plain English, short.")


def available() -> bool:
    return llm.available()


def status() -> str:
    return llm.status()


def _cites(f):
    """One line per piece of evidence, each with its own source label (never blended)."""
    out = []
    for e in f["evidence"]:
        lab = f"[{e['label']}] " if e.get("label") else ""
        if "file" in e:
            out.append(f"{lab}{e['file']} p.{e['page']}" + (f" — {e['role']}" if e.get("role") else ""))
        else:
            out.append(f"{lab}{e.get('dataset') or e.get('rule')}: {e.get('note', '')}")
    return out


# ------------------------------------------------------------------ briefing
def brief(f: dict) -> str:
    tmpl = (f"{f['title']}. {f['detail']} Evidence: {'; '.join(_cites(f))}. "
            f"Proposed next step for review: {(f.get('action') or {}).get('type', '-')}.")
    if not llm.available():
        return "[template] " + tmpl
    out = llm.chat([{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Write a 3-sentence briefing: what the report says, what the "
                     "data shows since, and the proposed next step for human review.\n"
                     + json.dumps(f, default=str)}], max_tokens=600)
    return out["text"] or "[template] " + tmpl


# ------------------------------------------------------------------ forms
class CDForm(BaseModel):
    description_of_deficiency: str
    action_requested: str
    traffic_measures_to_consider: str


def critical_deficiency_log(f: dict, engineer: str = "") -> dict:
    a = f.get("action") or {}
    municipal = f.get("owner") == "Municipal"
    form = {
        "form": "Critical Deficiency Activity Log / Verification Form (BIH Attachment 4-13)",
        "routing": ("DBIE -> Municipal Officials in Charge, cover letter signed by District Highway "
                    "Director (BIH 4.7.2, Att. 4-14); copies to DBE and Bridge Inspection Engineer -> FHWA")
                   if municipal else
                   "DBIE -> District Bridge Engineer (email); copy to Bridge Inspection Engineer -> FHWA (BIH 4.7.1)",
        "owner": f.get("owner"),
        "structure_number": f["structure_number"], "br_dept_no": f["bdept"], "bin": f["bin"],
        "town": f["town"], "date_identified": f["report_date"],
        "identified_in": f"{f['report']} ({f['itype']} inspection)",
        "component": a.get("element"),
        "description_of_deficiency": f["detail"],
        "action_requested": a.get("type"),
        "traffic_measures_to_consider": "To be determined by the District Bridge Engineer",
        "possible_crew": (a.get("crew") or {}).get("crew"),
        "follow_up_due": str(date.fromisoformat(f["report_date"]).toordinal() and
                             date.fromordinal(date.fromisoformat(f["report_date"]).toordinal()
                                              + CRITICAL_FOLLOWUP_DAYS)),
        "verification": "Return this form with documentation of the action taken (BIH 4.7.1)",
        "prepared_for": engineer or "District Bridge Inspection Engineer",
        "source_citations": _cites(f),
        "status": FOOTER,
    }
    if llm.available():
        out = llm.chat([{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": "Rewrite three fields of this MassDOT Critical Deficiency form "
                         "clearly and briefly, using only the facts given. Return JSON with keys "
                         "description_of_deficiency, action_requested, traffic_measures_to_consider "
                         "(phrase measures as options for the engineer to consider).\n"
                         + json.dumps({"form": form, "finding": f}, default=str)}], CDForm, max_tokens=800)
        if out["data"]:
            form.update(out["data"].model_dump())
            form["_drafted_by"] = llm.MODEL
    form.setdefault("_drafted_by", "template")
    return form


def followup_memo(f: dict, engineer: str = "") -> str:
    """BIH 4.7.3.1: deficiency not yet addressed -> notify, ask DBE for a repair schedule."""
    days = (AS_OF - date.fromisoformat(f["report_date"])).days
    municipal = f.get("owner") == "Municipal"
    to = "Municipal Officials in Charge, Town of " + f["town"] if municipal else "District Bridge Engineer"
    att = "4-17/4-18" if municipal else "4-15/4-16"
    element = (f.get("action") or {}).get("element", "finding").lower()
    related = "; ".join(f"{w['work_order_id']} {w['work_type']} ({w['status']}, SIMULATED)"
                        for w in f.get("related_work_orders") or [])
    related_line = (f"\nRelated work orders on this structure that do NOT match this finding: {related}."
                    if related else "")
    tmpl = f"""FOLLOW-UP CRITICAL DEFICIENCY NOTIFICATION (BIH Attachment {att}) - DRAFT

To: {to}
From: {engineer or 'District Bridge Inspection Engineer'}
Re: {f['bdept']} (BIN {f['bin']}), {f['town']} - structure {f['structure_number']}

The {f['itype']} inspection report dated {f['report_date']} ({f['report']}) identified:
  {f['detail']}

As of {AS_OF:%B %d, %Y} ({days} days after the report), no work order matching this {element}
finding was found in the work-order records available to this tool. (In this hackathon build those
records are SIMULATED, so this is not proof that no work was done.){related_line}
MassDOT Bridge Inspection Handbook 4.7.3 calls for follow-up no later than one month after the
report of a Critical Deficiency.

Requested: please provide the status of this deficiency and the schedule for corrective action.

Evidence:
""" + "\n".join(f"  - {c}" for c in _cites(f)) + f"\n\n{FOOTER}"
    if not llm.available():
        return tmpl
    out = llm.chat([{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Polish this memo's wording. Keep every fact, date, id, citation "
                     "and the header lines exactly. Do not add facts. Return only the memo.\n\n" + tmpl}],
                   max_tokens=1200)
    return out["text"] if out["text"] and f["bdept"] in out["text"] else tmpl


# ------------------------------------------------------------------ Q&A
def ask(question: str, on_step=None) -> dict:
    return agent.ask(question, on_step=on_step)


# ------------------------------------------------------------------ scanned reports (vision)
class ScanDeficiency(BaseModel):
    n: int | None = None
    component: str | None = None
    element: str | None = None
    description: str | None = None
    qty: str | None = None
    severity: str | None = None
    urgency: str | None = None


class ScanResult(BaseModel):
    bdept: str | None = None
    bin: str | None = None
    inspection_date: str | None = None
    ratings: dict[str, str | None] = {}
    deficiencies: list[ScanDeficiency] = []
    unreadable: list[str] = []


SCAN_PROMPT = """This is page 1 of a scanned MassDOT bridge inspection field report (noisy scan).
Read it and return JSON only:
{"bdept": "A-13-014", "bin": "0FN", "inspection_date": "YYYY-MM-DD",
 "ratings": {"58": "0-9 or N", "59": "...", "60": "...", "61": "...", "62": "..."},
 "deficiencies": [{"n": 1, "component": "DECK", "element": "Joints", "description": "...",
   "qty": "554 LF", "severity": "Minor|Moderate|Severe|Critical",
   "urgency": "Immediate|ASAP|Prioritize|Schedule"}],
 "unreadable": ["anything you could not read with confidence"]}
Copy values exactly as printed. Use null for anything unreadable; do not guess."""


def read_scanned(pdf_path) -> dict:
    import fitz
    if not llm.available():
        return {"error": "offline - scanned reports need a vision-capable model"}
    png = fitz.open(pdf_path)[0].get_pixmap(dpi=130).tobytes("png")
    out = llm.chat([{"role": "user", "content": [{"type": "text", "text": SCAN_PROMPT}, llm.image_part(png)]}],
                   ScanResult, max_tokens=3000)
    if out["data"] is None:
        return {"error": out["error"]}
    d = out["data"].model_dump()
    d["_read_by"] = llm.MODEL
    return d
