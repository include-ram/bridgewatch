"""Deterministic report index + rating-table reader (no model involved).

Why this exists: the agent previously had no path to an inspection report's own
ratings. Public PDFs were not indexed (extract.py parses only the simulated
template), the LLM extractor skips form pages (page 1 holds Items 58-62) and its
schema has no rating fields, and public findings were matched to bridges by
file-name substring (which misses files named by road, e.g. Apple Valley, Plymouth).

This module:
  - indexes every report PDF (PUBLIC and SIMULATED) by the structure number printed
    ON THE PAGE, normalised to the NBI Item 8 key (A13025-0FJ-MUN-NBI -> A130250FJMUNNBI),
    falling back to BR. DEPT. NO. + BIN from the file name;
  - reads Items 58-62 from the report's own rating table with the 1-based page number
    and the exact words found, via PyMuPDF word positions (MassDOT field-report form)
    or the simulated template;
  - returns page text on request.
The source PDFs are only read. The index is written to out/report_index.json.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import fitz

from config import OUT, REPORT_DIRS

LABELS = {"public": "PUBLIC", "current": "SIMULATED", "prior": "SIMULATED", "scanned": "SIMULATED"}
ITEM_NAMES = {"58": "Deck", "59": "Superstructure", "60": "Substructure", "61": "Channel & channel protection",
              "62": "Culvert"}
# Structure number as printed: A13025-0FJ-MUN-NBI, A130250FJMUNNBI, B160813HPDOT634, P10023-...-NBI
STRUCT_PRINTED = re.compile(r"\b([A-Z]\d{5})-?([0-9A-Z]{3})-?([0-9A-Z]{3})-?([0-9A-Z]{3})\b")
BDEPT_RE = re.compile(r"\b([A-Z])-?(\d{2})-?(\d{3})\b")
DATE_RE = re.compile(r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]* (\d{1,2}), (\d{4})\b")
MONTHS = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}
INDEX_FILE = OUT / "report_index.json"


def normalize_structure(s: str) -> str | None:
    """'A13025-0FJ-MUN-NBI' / 'a130250fjmunnbi' -> 'A130250FJMUNNBI' (NBI Item 8, 15 chars)."""
    if not s:
        return None
    k = re.sub(r"[^0-9A-Z]", "", s.upper())
    return k if re.fullmatch(r"[A-Z]\d{5}[0-9A-Z]{9}", k) else None


def _first_pages_text(doc, n=3):
    return "\n".join(doc[i].get_text() for i in range(min(n, len(doc))))


def _index_one(path: Path, folder: str) -> dict:
    doc = fitz.open(path)
    text = _first_pages_text(doc)
    sn = None
    for m in STRUCT_PRINTED.finditer(text):
        cand = normalize_structure("".join(m.groups()))
        if cand:
            sn = cand
            break
    bd = BDEPT_RE.search(path.name.upper().replace("_", " ")) or BDEPT_RE.search(text)
    bdept = f"{bd.group(1)}-{bd.group(2)}-{bd.group(3)}" if bd else None
    d = DATE_RE.search(text)
    fdate = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
    date = fdate.group(1) if fdate else (f"{d.group(3)}-{MONTHS[d.group(1)]:02d}-{int(d.group(2)):02d}" if d else None)
    rtype = next((t for t in ("routine", "special", "post-flood", "condition_assessment", "condition assessment")
                  if t in path.name.lower() or t.upper() in text[:3000].upper()), None)
    return {"file": path.name, "folder": folder, "label": LABELS[folder], "pages": len(doc),
            "has_text": len(text.strip()) > 50, "structure_number": sn,
            "bdept": bdept or (f"{sn[0]}-{sn[1:3]}-{sn[3:6]}" if sn else None),
            "bin": sn[6:9] if sn else None, "report_type": rtype, "date": date}


@lru_cache(maxsize=1)
def index(rebuild: bool = False) -> list[dict]:
    if INDEX_FILE.exists() and not rebuild:
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    rows = []
    for folder, d in REPORT_DIRS.items():
        for p in sorted(d.glob("*.pdf")):
            rows.append(_index_one(p, folder))
    INDEX_FILE.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def path_of(file: str) -> Path | None:
    for d in REPORT_DIRS.values():
        if (d / file).exists():
            return d / file
    return None


def reports_for(structure_number: str) -> list[dict]:
    """All indexed reports for one bridge. Matches the printed structure number;
    falls back to BR. DEPT. NO. + BIN (first 9 chars) for files without one."""
    sn = normalize_structure(structure_number) or structure_number
    out = [r for r in index() if r["structure_number"] == sn]
    if not out:
        out = [r for r in index() if r["structure_number"] is None and r["bdept"]
               and r["bdept"].replace("-", "") == sn[:6]]
    return sorted(out, key=lambda r: (r["label"] != "PUBLIC", r["date"] or ""), reverse=False)


# ------------------------------------------------------------------ rating table
def _ratings_form(doc) -> dict:
    """MassDOT field-report form: 'ITEM 58' label, value is the single 0-9/N
    word to its right on the same row (within the label's column)."""
    found = {}
    for pno, pg in enumerate(doc, start=1):
        words = pg.get_text("words")
        for i, w in enumerate(words[:-1]):
            if w[4].upper() != "ITEM" or words[i + 1][4] not in ITEM_NAMES:
                continue
            item, lx, ly = words[i + 1][4], w[0], w[1]
            if item in found:
                continue
            # next ITEM label to the right on the same row bounds the column
            right = min([v[0] for v in words if v[4].upper() == "ITEM" and abs(v[1] - ly) < 4 and v[0] > lx + 5]
                        or [lx + 190])
            cands = [v for v in words if re.fullmatch(r"[0-9N]", v[4]) and abs(v[1] - ly) <= 10
                     and lx + 30 < v[0] < right]
            if len(cands) == 1:  # strict: an ambiguous cell is not read (no guessing)
                v = cands[0]
                found[item] = {"item": item, "component": ITEM_NAMES[item], "value": v[4], "page": pno,
                               "evidence": f"ITEM {item} ... {v[4]}",
                               "bbox": [round(v[0], 1), round(v[1], 1), round(v[2], 1), round(v[3], 1)]}
    return found


def _ratings_template(doc) -> dict:
    """Simulated MassDOT-format template: '58\\nDECK\\n6\\n'."""
    found = {}
    for pno, pg in enumerate(doc, start=1):
        for item, name, val in re.findall(r"\n(58|59|60|61|62)\n([A-Z &]+)\n([0-9N])\n", "\n" + pg.get_text()):
            found.setdefault(item, {"item": item, "component": ITEM_NAMES[item], "value": val, "page": pno,
                                    "evidence": f"{item} {name.strip()} {val}"})
    return found


@lru_cache(maxsize=256)  # PDFs are read-only; parse once per process
def read_ratings(file: str) -> dict:
    """Items 58-62 as printed in the report. {} if the report has no readable rating table."""
    p = path_of(file)
    if not p:
        return {}
    doc = fitz.open(p)
    found = _ratings_template(doc)
    if not found:
        found = _ratings_form(doc)
    return found


STATUS_RE = re.compile(r"\b([ABDEKPR]):(OPEN|POSTED|CLOSED|SHORED|TEMPORARY)\b")


@lru_cache(maxsize=256)
def read_status(file: str) -> dict | None:
    """Item 41 (structure open/posted/closed) exactly as printed, e.g. 'A:OPEN', with page.
    This is an administrative status field - NOT an engineering safety determination."""
    p = path_of(file)
    if not p:
        return None
    for pno, pg in enumerate(fitz.open(p), start=1):
        t = pg.get_text()
        if "41-STATUS" not in t and "41 - STATUS" not in t:
            continue
        m = STATUS_RE.search(t)
        if m:
            return {"item": "41", "field": "Structure open, posted or closed (Item 41)",
                    "value_as_printed": m.group(0), "page": pno,
                    "note": "Administrative status field as printed; not a safety determination"}
    return None


def page_text(file: str, page: int, max_chars: int = 3500) -> dict:
    p = path_of(file)
    if not p:
        return {"status": "not_found", "file": file}
    doc = fitz.open(p)
    if not 1 <= page <= len(doc):
        return {"status": "bad_page", "file": file, "pages": len(doc)}
    t = doc[page - 1].get_text()
    return {"status": "found", "file": file, "page": page, "pages": len(doc),
            "text": t[:max_chars], "truncated": len(t) > max_chars,
            "note": "no text layer (scanned) - needs OCR/vision" if not t.strip() else None}


if __name__ == "__main__":
    rows = index(rebuild=True)
    print(f"indexed {len(rows)} reports; without structure number: "
          f"{[r['file'] for r in rows if not r['structure_number'] and r['has_text']]}")
    for r in [x for x in rows if x["label"] == "PUBLIC"]:
        rt = read_ratings(r["file"])
        print(f"{r['file'][:48]:48s} {r['structure_number']} {r['date']} "
              + " ".join(f"{k}={v['value']}(p{v['page']})" for k, v in sorted(rt.items())))
