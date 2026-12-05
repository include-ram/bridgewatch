"""Rule-based extraction of MassDOT-format inspection reports.

Hybrid approach (PolyU/Tongji 2024): the templated parts (header, NBI ratings,
deficiency table, recommendations) are parsed deterministically with page
citations. Grok is only used for what rules can't read: scanned PDFs and
free-text narrative (see grok.py).

Run:  python extract.py   ->  out/reports.json
"""
import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF

from config import OUT, REPORT_DIRS

FNAME_RE = re.compile(
    r"^(?P<bdept>[A-Z]-\d{2}-\d{3})_(?P<bin>[0-9A-Z]{3})_(?P<town>.+?)_"
    r"(?P<itype>routine|special|post-flood|[a-z-]+)_(?P<date>\d{4}-\d{2}-\d{2})"
)
STRUCT_RE = re.compile(r"\n([A-Z]\d{5}[0-9A-Z]{9})\n")  # NBI Item 8, 15 chars
RATING_RE = re.compile(r"\n(58|59|60|61|62)\n[A-Z &]+\n([0-9N])\n([A-Z][A-Z ]*)(?=\n)")
DEF_RE = re.compile(
    r"\n(\d{1,2})\n([A-Z]+ / [^\n]+)\n(.+?)\n([\d,.]+ ?[A-Z]{1,3})\n"
    r"(Minor|Moderate|Severe|Critical)\n(Immediate|ASAP|Prioritize|Schedule)(?=\n)",
    re.S,
)
REC_RE = re.compile(r"(Immediate|ASAP|Prioritize|Schedule): address ([^-\n]+?) - (.+)")
FREQ_RE = re.compile(r"current frequency of (\d+) months")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("�", "")).strip()


def parse_pdf(path: Path, source: str) -> dict:
    doc = fitz.open(path)
    pages = [pg.get_text() for pg in doc]
    full = "\n".join(pages)
    m = FNAME_RE.match(path.stem)
    rep = {
        "file": path.name,
        "path": str(path),
        "source": source,
        "pages": len(pages),
        "has_text": len(full.strip()) > 50,
        **({k: m.group(k) for k in ("bdept", "bin", "town", "itype", "date")} if m else {}),
    }
    if not rep["has_text"]:
        return rep  # scanned image: needs Grok vision

    s = STRUCT_RE.search(full)
    rep["structure_number"] = s.group(1) if s else None

    rep["ratings"] = {}
    rep["deficiencies"] = []
    rep["recommendations"] = []
    rep["remarks"] = ""
    for pno, text in enumerate(pages, start=1):
        t = "\n" + text
        for item, val, label in RATING_RE.findall(t):
            # keep the CONDITION label exactly as printed (e.g. 4 POOR, 3 SERIOUS); never derive it
            rep["ratings"].setdefault(item, {"value": val, "page": pno,
                                             "label_as_printed": label.strip() or None})
        for num, elem, desc, qty, sev, urg in DEF_RE.findall(t):
            comp, element = [x.strip() for x in elem.split("/", 1)]
            rep["deficiencies"].append({
                "n": int(num), "component": comp, "element": element,
                "description": _clean(desc), "qty": qty.strip(),
                "severity": sev, "urgency": urg, "page": pno,
            })
        if "RECOMMENDATIONS" in text:
            block = text.split("RECOMMENDATIONS", 1)[1].split("SYNTHETIC - NOT", 1)[0]
            # bullets may wrap over lines; split on the bullet glyph
            for raw in re.split(r"\n\s*[�•]\s*", "\n" + block):
                line = _clean(raw)
                if not line:
                    continue
                r = REC_RE.search(line)
                f = FREQ_RE.search(line)
                if r:
                    rep["recommendations"].append({
                        "urgency": r.group(1), "element": r.group(2).strip(),
                        "text": r.group(3).strip(), "page": pno})
                elif f:
                    rep["inspection_freq_months"] = int(f.group(1))
                    rep["inspection_freq_statement"] = {"text": line, "page": pno}
                else:
                    rep["recommendations"].append({"urgency": None, "element": None,
                                                   "text": line, "page": pno})
        lg = re.search(r"Urgency:\s*(Immediate \(I\)[^;]*);", text)
        if lg and "urgency_legend" not in rep:
            rep["urgency_legend"] = {"immediate": _clean(lg.group(1)), "page": pno}
        if "REMARKS" in text:
            rem = text.split("REMARKS", 1)[1].split("RECOMMENDATIONS", 1)[0]
            rep["remarks"] = _clean(rem)
            rep["remarks_page"] = pno
    return rep


def run() -> list[dict]:
    reports = []
    for source, d in REPORT_DIRS.items():
        if source == "public":
            continue  # real reports use different layouts; handled by Grok
        for p in sorted(d.glob("*.pdf")):
            reports.append(parse_pdf(p, source))
    (OUT / "reports.json").write_text(json.dumps(reports, indent=1), encoding="utf-8")
    return reports


if __name__ == "__main__":
    reps = run()
    for src in ("current", "prior", "scanned"):
        sub = [r for r in reps if r["source"] == src]
        n_def = sum(len(r.get("deficiencies", [])) for r in sub)
        no_rat = [r["file"] for r in sub if r.get("has_text") and len(r.get("ratings", {})) < 5]
        print(f"{src:8s} reports={len(sub):3d} deficiencies={n_def:4d} "
              f"text={sum(r['has_text'] for r in sub)} missing_ratings={no_rat[:3]}",
              file=sys.stderr)
