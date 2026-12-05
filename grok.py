"""Grok layer: reads what rules can't (scanned PDFs, narrative) and drafts
documents for the engineer. It never sets a flag or approves an action.

Env:  XAI_API_KEY   (required for live calls)
      GROK_MODEL    (optional text model override)
      GROK_VISION_MODEL (optional vision model override)
Without a key every function returns a deterministic template so the demo
still runs, and says so.
"""
import base64
import json
import os
import re
from functools import lru_cache

import fitz

import config  # noqa: F401  (loads .env)

BASE_URL = "https://api.x.ai/v1"


def available() -> bool:
    return bool(os.environ.get("XAI_API_KEY"))


@lru_cache(maxsize=1)
def _client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ["XAI_API_KEY"], base_url=BASE_URL, timeout=120)


@lru_cache(maxsize=1)
def models() -> list[str]:
    try:
        return sorted(m.id for m in _client().models.list().data)
    except Exception as e:  # noqa: BLE001
        return [f"ERROR: {e}"]


def _pick(prefer: list[str], env: str) -> str:
    if os.environ.get(env):
        return os.environ[env]
    ids = [m for m in models() if not m.startswith("ERROR")]
    for p in prefer:
        hits = [m for m in ids if p in m]
        if hits:
            return sorted(hits)[-1]
    return ids[0] if ids else "grok-4"


def text_model() -> str:
    return _pick(["grok-4-fast", "grok-4", "grok-3"], "GROK_MODEL")


def vision_model() -> str:
    return _pick(["grok-4-fast", "grok-4", "vision"], "GROK_VISION_MODEL")


def _chat(messages, model=None, json_mode=False, temperature=0.1) -> str:
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = _client().chat.completions.create(
        model=model or text_model(), messages=messages, temperature=temperature, **kw)
    return r.choices[0].message.content


SYSTEM = (
    "You are an assistant to a MassDOT District Bridge Engineer. You summarize evidence; "
    "you never decide. Use only facts in the provided JSON. Cite every fact as "
    "(file p.N) or (dataset). If something is unknown, say so. Plain language, no hype. "
    "Data labelled SIMULATED is synthetic; say 'simulated report' where relevant."
)


# ------------------------------------------------------------------ briefing
def brief(finding: dict) -> str:
    if not available():
        ev = "; ".join(e.get("note") or f"{e['file']} p.{e['page']}" for e in finding["evidence"])
        return (f"[template - no XAI_API_KEY] {finding['title']}. {finding['detail']} "
                f"Evidence: {ev}. Recommended: {finding.get('action', {}).get('type', '-')}.")
    return _chat([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            "Write a 3-4 sentence briefing for the engineer: what was found, why it matters "
            "(traffic/detour if given), what evidence shows it was not acted on, and the "
            "proposed action. Finding JSON:\n" + json.dumps(finding, default=str)},
    ])


# ------------------------------------------------------------------ CD log
CD_FIELDS = ["structure_number", "br_dept_no", "bin", "town", "date_identified",
             "identified_by", "component", "description_of_deficiency",
             "immediate_action_recommended", "traffic_restriction_recommended",
             "notified", "responsible_crew", "target_completion", "verification_required",
             "source_citations"]


def critical_deficiency_log(finding: dict, engineer: str = "") -> dict:
    """Draft of the MassDOT BIH 4.7.1 Critical Deficiency Activity Log /
    Verification Form. Draft only - engineer edits and signs."""
    a = finding.get("action") or {}
    base = {
        "structure_number": finding["structure_number"], "br_dept_no": finding["bdept"],
        "bin": finding["bin"], "town": finding["town"],
        "date_identified": finding["report_date"],
        "identified_by": f"Inspection report {finding['report']}",
        "component": a.get("element"), "description_of_deficiency": finding["detail"],
        "immediate_action_recommended": a.get("type"),
        "traffic_restriction_recommended": "Engineer to determine",
        "notified": "District Bridge Engineer" + (f" ({engineer})" if engineer else ""),
        "responsible_crew": (a.get("crew") or {}).get("crew"),
        "target_completion": (a.get("crew") or {}).get("earliest_start"),
        "verification_required": "Return form with photos/documentation of completed action",
        "source_citations": [e.get("note") or f"{e['file']} p.{e['page']}" for e in finding["evidence"]],
    }
    if not available():
        base["_draft_by"] = "template (no XAI_API_KEY)"
        return base
    out = _chat([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            "Fill the MassDOT Critical Deficiency Activity Log fields below as JSON with exactly "
            f"these keys: {CD_FIELDS}. Start from the prefilled values; improve only "
            "description_of_deficiency, immediate_action_recommended and "
            "traffic_restriction_recommended using the finding. Never invent dates or names.\n"
            f"Prefilled: {json.dumps(base, default=str)}\nFinding: {json.dumps(finding, default=str)}"},
    ], json_mode=True)
    try:
        d = json.loads(out)
        d["_draft_by"] = text_model()
        return d
    except json.JSONDecodeError:
        base["_draft_by"] = "template (Grok returned invalid JSON)"
        return base


# ------------------------------------------------------------------ scanned PDFs
SCAN_PROMPT = """This is a scanned MassDOT bridge inspection field report (may be noisy).
Return JSON only:
{"bdept": "A-13-014", "bin": "0FN", "structure_number": "...", "inspection_date": "YYYY-MM-DD",
 "ratings": {"58": "0-9 or N", "59": "...", "60": "...", "61": "...", "62": "..."},
 "deficiencies": [{"n": 1, "component": "DECK", "element": "Joints", "description": "...",
   "qty": "554 LF", "severity": "Minor|Moderate|Severe|Critical",
   "urgency": "Immediate|ASAP|Prioritize|Schedule", "page": 1}],
 "recommendations": [{"urgency": "...", "element": "...", "text": "...", "page": 2}],
 "inspection_freq_months": 24,
 "unreadable": ["list anything you could not read with confidence"]}
Copy values exactly as printed. Use null for anything unreadable; do not guess."""


def page_images(pdf_path, dpi=110, max_pages=2):
    doc = fitz.open(pdf_path)
    for i, pg in enumerate(doc):
        if i >= max_pages:
            break
        yield base64.b64encode(pg.get_pixmap(dpi=dpi).tobytes("png")).decode()


def read_scanned(pdf_path) -> dict:
    if not available():
        return {"error": "XAI_API_KEY not set - scanned reports need Grok vision"}
    content = [{"type": "text", "text": SCAN_PROMPT}]
    for i, b64 in enumerate(page_images(pdf_path), start=1):
        content.append({"type": "text", "text": f"Page {i}:"})
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}})
    out = _chat([{"role": "user", "content": content}], model=vision_model(), json_mode=True)
    m = re.search(r"\{.*\}", out, re.S)
    return json.loads(m.group(0)) if m else {"error": "no JSON", "raw": out[:500]}


# ------------------------------------------------------------------ Q&A
def ask(question: str, findings: list[dict]) -> str:
    slim = [{k: f.get(k) for k in ("id", "tier", "kind", "title", "bdept", "town", "report",
                                   "report_date", "adt", "detour_km", "status")}
            | {"action": (f.get("action") or {}).get("type"),
               "crew": ((f.get("action") or {}).get("crew") or {}).get("crew")}
            for f in findings]
    if not available():
        return "[template - no XAI_API_KEY] Set XAI_API_KEY to ask questions in plain English."
    return _chat([
        {"role": "system", "content": SYSTEM + " Answer from the findings list; cite finding ids."},
        {"role": "user", "content": f"Findings: {json.dumps(slim)}\n\nQuestion: {question}"},
    ], temperature=0.2)
