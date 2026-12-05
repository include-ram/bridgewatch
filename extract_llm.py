"""LLM extraction for reports the rule parser can't read (real public reports
with free-text narrative; scanned reports via vision), plus the
text-vs-rating cross-check.

Pipeline (hybrid IE): PyMuPDF text per page -> pick narrative pages by rule ->
model extracts findings in the ontology schema -> Python verifies every
evidence_quote really appears on that page (fuzzy) -> cache in SQLite.
The model never changes a rating; mismatches are flagged for a human.

Run:  python extract_llm.py public        # 9 real reports
      python extract_llm.py crosscheck    # text-vs-rating on simulated reports
"""
import json
import re
import sqlite3
import sys
import time
from typing import Literal, Optional

import fitz
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

import llm
from config import OUT, REPORT_DIRS
from vocab import ITEM_SCOPE, ontology_text, ratings_text

DB = OUT / "bridgewatch.sqlite"
QUOTE_MIN_SCORE = 88  # rapidfuzz partial_ratio

Component = Literal["deck", "superstructure", "substructure", "channel", "culvert",
                    "approach", "railing", "signs", "other"]


class Finding(BaseModel):
    component: Component
    element: Optional[str] = Field(None, description="e.g. beam/girder, abutment, joint")
    defect: Optional[str] = Field(None, description="e.g. section loss, spall, scour")
    location: Optional[str] = Field(None, description="where on the element, as stated")
    quantity: Optional[str] = Field(None, description="as stated, e.g. '3 ft', '45 SF'")
    observed_condition: str = Field(description="short description in the report's terms")
    severity_as_reported: Optional[str] = None
    urgency_as_reported: Optional[str] = None
    recommended_action_as_reported: Optional[str] = None
    evidence_quote: str = Field(description="exact excerpt copied from the page, under 25 words")


class PageFindings(BaseModel):
    findings: list[Finding]
    missing_information: list[str] = []


class RatingCheck(BaseModel):
    implied_rating: int = Field(ge=0, le=9)
    reasoning: str = Field(description="one sentence tying the quote to the FHWA definition")
    evidence_quote: str


EXTRACT_SYSTEM = f"""You extract bridge inspection findings for a MassDOT engineer.
Rules:
- Extract only conditions the text states. Do not infer.
- Each finding follows: component -> element -> defect -> location -> quantity -> action.
- severity_as_reported, urgency_as_reported, recommended_action_as_reported: copy only if the
  text states them, else null.
- evidence_quote: copy EXACTLY from the page text, under 25 words.
- Skip boilerplate (orientation, access method, weather) unless it describes a defect.
- Return only JSON matching the schema. If the page has no defects, return {{"findings": []}}.
{ontology_text()}"""

FEWSHOT_PAGE = ("The north abutment exhibits a 3 ft long by 6 in. high spall with exposed "
                "reinforcement at the bridge seat under Beam 2. Recommend patching.")
FEWSHOT_OUT = {"findings": [{
    "component": "substructure", "element": "abutment", "defect": "spall",
    "location": "bridge seat under Beam 2, north abutment", "quantity": "3 ft x 6 in",
    "observed_condition": "spall with exposed reinforcement",
    "severity_as_reported": None, "urgency_as_reported": None,
    "recommended_action_as_reported": "Recommend patching",
    "evidence_quote": "3 ft long by 6 in. high spall with exposed reinforcement at the bridge seat"}],
    "missing_information": ["severity not stated"]}


# ------------------------------------------------------------------ storage
def db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS llm_findings(
        report TEXT, page INT, idx INT, data TEXT, quote_score INT, verified INT,
        model TEXT, created TEXT, PRIMARY KEY(report, page, idx))""")
    con.execute("""CREATE TABLE IF NOT EXISTS llm_pages(
        report TEXT, page INT, status TEXT, seconds REAL, model TEXT, PRIMARY KEY(report, page))""")
    con.execute("""CREATE TABLE IF NOT EXISTS rating_checks(
        report TEXT, item TEXT, recorded TEXT, implied INT, reasoning TEXT, quote TEXT,
        quote_score INT, model TEXT, PRIMARY KEY(report, item))""")
    return con


def verify_quote(quote: str, page_text: str) -> int:
    norm = lambda s: re.sub(r"\s+", " ", s or "").strip().lower()
    return int(fuzz.partial_ratio(norm(quote), norm(page_text)))


def narrative_pages(doc) -> list[int]:
    """Rule step of the hybrid pipeline: keep pages with real sentences
    (skip form pages, photo captions, sketches)."""
    keep = []
    for i, pg in enumerate(doc):
        t = pg.get_text()
        sentences = len(re.findall(r"[a-z]{3,}[,;]? [a-z]{2,} [a-z]{2,}", t))
        is_form = "ITEM 61 (This Report)" in t or "Recommend for Rating or Rerating" in t
        if len(t) > 900 and sentences > 15 and not is_form and "PHOTO" not in t[:200].upper():
            keep.append(i + 1)
    return keep


def extract_page(text: str) -> dict:
    msgs = [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"Page text:\n{FEWSHOT_PAGE}"},
        {"role": "assistant", "content": json.dumps(FEWSHOT_OUT)},
        {"role": "user", "content": f"Page text:\n{text[:6000]}"},
    ]
    return llm.chat(msgs, PageFindings, max_tokens=3000)


def run_report(path, con, max_pages=None):
    doc = fitz.open(path)
    pages = narrative_pages(doc)[:max_pages]
    done = {p for (p,) in con.execute("SELECT page FROM llm_pages WHERE report=? AND status='ok'",
                                      (path.name,))}
    for p in pages:
        if p in done:
            continue
        text = doc[p - 1].get_text()
        t0 = time.time()
        out = extract_page(text)
        secs = time.time() - t0
        if out["data"] is None:
            con.execute("REPLACE INTO llm_pages VALUES(?,?,?,?,?)",
                        (path.name, p, f"error: {out['error']}"[:300], secs, llm.MODEL))
            con.commit()
            print(f"  p{p}: ERROR {out['error'][:120]}", file=sys.stderr)
            continue
        con.execute("DELETE FROM llm_findings WHERE report=? AND page=?", (path.name, p))
        nv = 0
        for i, f in enumerate(out["data"].findings):
            score = verify_quote(f.evidence_quote, text)
            ok = score >= QUOTE_MIN_SCORE
            nv += ok
            con.execute("INSERT INTO llm_findings VALUES(?,?,?,?,?,?,?,datetime('now'))",
                        (path.name, p, i, f.model_dump_json(), score, int(ok), llm.MODEL))
        con.execute("REPLACE INTO llm_pages VALUES(?,?,?,?,?)", (path.name, p, "ok", secs, llm.MODEL))
        con.commit()
        print(f"  p{p}: {len(out['data'].findings)} findings, {nv} quotes verified, {secs:.0f}s",
              file=sys.stderr)


# ------------------------------------------------------------------ text vs rating
CALIBRATION = ("\n\nCalibration: MassDOT inspectors rate the WHOLE component. An explicit overall statement "
               "('Overall the deck is in satisfactory condition') is the inspector's judgement; localized "
               "defects with modest quantities usually stay within one point of it. Go lower only when the "
               "text describes loss of capacity: section loss through a primary member, perforation, "
               "undermining of a footing, load path compromised, voids, or posting/closure needs.")


def _calib_examples():
    """Train-split examples only (see eval.py: chosen on 80% train, scored on 20% test)."""
    import eval as E  # lazy: eval imports this module
    ex = E.calib_examples(E.get_split())
    return "\nExamples from other MassDOT reports (text -> recorded rating):\n" + "\n".join(
        f"- item {i}: \"{t}\" -> {v}" for i, t, v in ex)


def rating_check(component_item: str, recorded: str, narrative: str) -> dict:
    msgs = [{"role": "system", "content":
             "You compare an inspection report's words with the FHWA condition rating scale. "
             "You never change a rating; you only say which FHWA definition the text best matches, "
             "quoting the decisive words exactly. Return JSON only.\n\nFHWA General Condition Ratings:\n"
             + ratings_text() + CALIBRATION + _calib_examples()},
            {"role": "user", "content":
             f"NBI item {component_item} covers: {ITEM_SCOPE[component_item]}.\n"
             f"Report text about this component:\n{narrative[:4000]}\n\n"
             "Which rating (0-9) does the TEXT describe? Judge only from the text."}]
    return llm.chat(msgs, RatingCheck, max_tokens=800)


COMP_WORDS = {"58": ["DECK"], "59": ["SUPERSTRUCTURE", "beams/girders", "diaphragm", "bearing", "fascia beam"],
              "60": ["SUBSTRUCTURE", "pier", "abutment", "wingwall"], "61": ["CHANNEL", "scour"],
              "62": ["CULVERT", "culvert"]}


def crosscheck_simulated(con, only=None):
    reports = json.loads((OUT / "reports.json").read_text(encoding="utf-8"))
    for r in reports:
        if r["source"] != "current" or not r.get("has_text"):
            continue
        if only and not r["file"].startswith(only):
            continue
        text = r.get("remarks", "") + " " + " ".join(x["text"] for x in r["recommendations"])
        for item, rr in r["ratings"].items():
            if rr["value"] == "N":
                continue
            if con.execute("SELECT 1 FROM rating_checks WHERE report=? AND item=?",
                           (r["file"], item)).fetchone():
                continue
            sents = [s for s in re.split(r"(?<=[.;])\s+", text)
                     if any(w.lower() in s.lower() for w in COMP_WORDS[item])]
            if not sents:
                continue
            out = rating_check(item, rr["value"], " ".join(sents))
            if out["data"] is None:
                print(f"  {r['file']} {item}: ERROR {out['error'][:100]}", file=sys.stderr)
                continue
            d = out["data"]
            score = verify_quote(d.evidence_quote, text)
            con.execute("REPLACE INTO rating_checks VALUES(?,?,?,?,?,?,?,?)",
                        (r["file"], item, rr["value"], d.implied_rating, d.reasoning,
                         d.evidence_quote, score, llm.MODEL))
            con.commit()
            flag = "  <-- GAP" if abs(d.implied_rating - int(rr["value"])) >= 2 else ""
            print(f"  {r['file'][:30]} item {item}: recorded {rr['value']} text->{d.implied_rating}{flag}",
                  file=sys.stderr)


if __name__ == "__main__":
    if not llm.available(force=True):
        sys.exit(f"Model not available: {llm.status()}")
    con = db()
    mode = sys.argv[1] if len(sys.argv) > 1 else "public"
    if mode == "public":
        for p in sorted(REPORT_DIRS["public"].glob("*.pdf")):
            print(p.name, file=sys.stderr)
            run_report(p, con, max_pages=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif mode == "crosscheck":
        crosscheck_simulated(con, only=sys.argv[2] if len(sys.argv) > 2 else None)
