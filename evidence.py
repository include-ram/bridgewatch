"""Evidence preview: locate a cited value or quote on a PDF page and render the
page with a translucent highlight. Deterministic (PyMuPDF only, no model).

Safety rules
- Rating values are located by their ITEM label and column, never by searching
  the page for a digit. The candidate must be unique in that cell, and the text
  inside the box is re-read and must equal the cited value; otherwise no highlight.
- Quotes are highlighted only if the exact (whitespace-normalised) quote is found
  on the cited page exactly once.
- Rendering opens the PDF from bytes in memory and never saves: the dataset file
  is not modified.
"""
import re
from functools import lru_cache

import fitz
import pandas as pd

import report_index as R
from config import DATA

HIGHLIGHT_RGB = (1.0, 0.9, 0.0)  # yellow
OPACITY = 0.35


def _words(page):
    return page.get_text("words")  # (x0, y0, x1, y1, text, block, line, wordno)


def _verify(page, rect, value) -> bool:
    """Re-read the text inside the box. The box is shrunk to its vertical middle so glyphs
    from the line above/below can't bleed in; the comparison itself stays exact."""
    # Word-level re-read: the words lying inside the box must be exactly the cited value.
    # (get_textbox can pick up stray glyph boxes from neighbouring lines, e.g. 'E\n3'.)
    r = fitz.Rect(rect) + (-0.5, -0.5, 0.5, 0.5)
    # ignore oversized glyph boxes (the rotated 'SYNTHETIC - NOT A REAL INSPECTION' watermark,
    # whose single letters span ~60x60 pt); normal-size text inside the box must still match exactly
    words = [w[4] for w in page.get_text("words", clip=r)
             if (w[3] - w[1]) <= 3 * r.height and (w[2] - w[0]) <= 6 * max(r.width, 6)]
    return words == [str(value)]


# ------------------------------------------------------------------ rating cells
def _locate_form(page, item):
    """MassDOT field-report form: 'ITEM 58' label; the value is the only 0-9/N word
    to its right on the same row, before the next ITEM label."""
    W = _words(page)
    labels = [(i, w) for i, w in enumerate(W[:-1]) if w[4].upper() == "ITEM" and W[i + 1][4] == item]
    if len(labels) != 1:
        return None, f"ITEM {item} label found {len(labels)} times on this page"
    _, lab = labels[0]
    lx, ly = lab[0], lab[1]
    right = min([v[0] for v in W if v[4].upper() == "ITEM" and abs(v[1] - ly) < 4 and v[0] > lx + 5]
                or [lx + 190])
    cands = [v for v in W if re.fullmatch(r"[0-9N]", v[4]) and abs(v[1] - ly) <= 10 and lx + 30 < v[0] < right]
    if len(cands) != 1:
        return None, f"{len(cands)} candidate values in the ITEM {item} cell"
    v = cands[0]
    return {"rect": [v[0], v[1], v[2], v[3]], "value": v[4], "label_rect": [lab[0], lab[1], lab[2], lab[3]],
            "method": f"value right of 'ITEM {item}' label, same row, same column"}, None


def _locate_template(page, item):
    """Simulated template table: row '58  DECK  6  SATISFACTORY'. The item number
    must be followed on the same row by the component name and then one value."""
    W = _words(page)
    name = R.ITEM_NAMES[item].split()[0].upper()
    rows = []
    for w in W:
        if w[4] != item:
            continue
        same = sorted([v for v in W if abs(v[1] - w[1]) < 3 and v[0] > w[2]], key=lambda v: v[0])
        if same and same[0][4].upper().startswith(name[:4]):
            # value = the only 0-9/N token in this row (names can be several words,
            # e.g. 'CHANNEL & CHANNEL PROTECTION')
            vals = [v for v in same[1:] if re.fullmatch(r"[0-9N]", v[4])]
            if len(vals) == 1:
                rows.append((w, vals[0]))
    if len(rows) != 1:
        return None, f"{len(rows)} matching '{item} {name}' rows on this page"
    lab, v = rows[0]
    return {"rect": [v[0], v[1], v[2], v[3]], "value": v[4], "label_rect": [lab[0], lab[1], lab[2], lab[3]],
            "method": f"value in the '{item} {name}' row of the condition-ratings table"}, None


def locate_rating(file: str, item: str, page: int, expected: str) -> dict:
    """Where on `page` is ITEM `item`, and does it read `expected`?"""
    p = R.path_of(file)
    out = {"file": file, "page": page, "item": item, "expected": expected, "rect": None, "ok": False}
    if not p:
        return out | {"reason": "PDF not found"}
    doc = fitz.open(p)
    if not 1 <= page <= len(doc):
        return out | {"reason": f"page {page} out of range (1-{len(doc)})"}
    pg = doc[page - 1]
    if not pg.get_text().strip():
        return out | {"reason": "page has no text layer (scanned) and no OCR output is available"}
    hit, why = _locate_form(pg, item)
    if hit is None:
        hit, why2 = _locate_template(pg, item)
        why = f"{why}; table layout: {why2}" if hit is None else None
    if hit is None:
        return out | {"reason": f"could not place highlight safely: {why}"}
    if hit["value"] != str(expected):
        return out | {"reason": f"cell reads '{hit['value']}', cited value is '{expected}' - not highlighted"}
    if not _verify(pg, hit["rect"], expected):
        return out | {"reason": "text inside the box does not re-read as the cited value - not highlighted"}
    return out | {"rect": [round(x, 1) for x in hit["rect"]], "label_rect": [round(x, 1) for x in hit["label_rect"]],
                  "ok": True, "method": hit["method"]}


# ------------------------------------------------------------------ quotes
def locate_quote(file: str, page: int, quote: str) -> dict:
    p = R.path_of(file)
    out = {"file": file, "page": page, "quote": quote, "rects": [], "ok": False}
    if not p or not quote:
        return out | {"reason": "PDF or quote missing"}
    pg = fitz.open(p)[page - 1]
    q = re.sub(r"\s+", " ", quote).strip()
    text = re.sub(r"\s+", " ", pg.get_text())
    n = text.count(q)
    if n != 1:
        return out | {"reason": f"exact quote occurs {n} times on page {page} - not highlighted"}
    quads = pg.search_for(q, quads=True)
    if not quads:
        return out | {"reason": "quote text found but its position could not be resolved - not highlighted"}
    return out | {"rects": [list(qd.rect) for qd in quads], "ok": True, "method": "exact quote match (unique on page)"}


# ------------------------------------------------------------------ render
def render(file: str, page: int, rects=(), zoom: float = 1.6, clip_to=None) -> bytes:
    """PNG of the page with translucent yellow highlights. Opened from bytes and never
    saved, so the dataset PDF is untouched."""
    p = R.path_of(file)
    doc = fitz.open(stream=p.read_bytes(), filetype="pdf")
    pg = doc[page - 1]
    for r in rects or ():
        a = pg.add_highlight_annot(fitz.Rect(r).quad)
        a.set_colors(stroke=HIGHLIGHT_RGB)
        a.set_opacity(OPACITY)
        a.update()
        box = pg.add_rect_annot(fitz.Rect(r) + (-2, -2, 2, 2))   # outline so it is visible on boxed cells
        box.set_colors(stroke=(0.85, 0.6, 0.0))
        box.set_border(width=1.2)
        box.update()
    pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip_to, annots=True)
    png = pix.tobytes("png")
    doc.close()
    return png


# ------------------------------------------------------------------ NBI record
def _bridges():
    import data_store as DS
    return DS.table("bridges")


def _history():
    import data_store as DS
    return DS.table("rating_history")


NBI_FIELDS = ["STRUCTURE_NUMBER_008", "TOWN", "FACILITY_CARRIED_007", "FEATURES_DESC_006A",
              "DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CHANNEL_COND_061",
              "CULVERT_COND_062", "DATE_OF_INSPECT_090", "OPEN_CLOSED_POSTED_041", "OWNER_022"]


def nbi_record(structure_number: str, year: str = "2025") -> dict:
    """The derived NBI record(s) for a bridge: the current table row and the history row for `year`."""
    b = _bridges()
    row = b[b.STRUCTURE_NUMBER_008 == structure_number]
    h = _history()
    hy = h[(h.CURRENT_STRUCTURE_NUMBER_008 == structure_number) & (h.NBI_YEAR == year)]
    fields = row.iloc[0][NBI_FIELDS].to_dict() if len(row) else None
    if fields:
        from checks import nbi_month_text
        raw = str(fields.get("DATE_OF_INSPECT_090") or "")
        fields["DATE_OF_INSPECT_090"] = (f"{raw} (MMYY {raw.zfill(4)} = {nbi_month_text(raw)})"
                                         if raw.isdigit() else raw)
    return {
        "source": "DERIVED NBI record (database row) - not an inspection report, not a PDF",
        "table_row": {"file": "DERIVED_bridges.csv", "fields": fields} if fields else None,
        "edited_fields": __import__("data_store").edits_for("bridges", [structure_number]),
        "history_row": {"file": "DERIVED_rating_history.csv", "key": "CURRENT_STRUCTURE_NUMBER_008",
                        "NBI_YEAR": year,
                        "fields": hy.iloc[0][["NBI_YEAR", "STRUCTURE_NUMBER_008", "CURRENT_STRUCTURE_NUMBER_008",
                                              "DECK_COND_058", "SUPERSTRUCTURE_COND_059",
                                              "SUBSTRUCTURE_COND_060", "LINK_METHOD"]].to_dict()} if len(hy) else None,
    }
