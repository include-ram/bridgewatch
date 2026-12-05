"""Bridge Brief: a shareable PDF that organizes the source data for one bridge.

Reuses the app's data layer (tools.py), source labels, report index, findings,
and the evidence locator/renderer (evidence.py) - there is no second way to
locate evidence. Highlights are drawn only when evidence.locate_* confirms the
exact cited value or quote; source PDFs are never modified (rendered in memory).

    pdf_bytes = build_brief("A130010KBDOTNBI", engineer="...")

Built with PyMuPDF only (Story HTML layout + inserted page images).
"""
import csv
import html
import io
import json
import re
import sqlite3
from datetime import datetime

import fitz

import evidence as EV
import report_index as RI
import review_store as RS
import tools as T
from checks import nbi_month_text
from config import OUT

NA = "Not available"
DISCLAIMER = ("This brief organizes source data for engineer review. It does not make a safety "
              "determination or assign a bridge rating.")
LABEL_DEF = {"PUBLIC": "real published data, as published",
             "DERIVED": "built by the organizers from public sources (e.g. NBI)",
             "SIMULATED": "synthetic stand-in for internal records; not real conditions"}
# FHWA Recording and Coding Guide (1995): Item 22 Owner uses the Item 21 agency codes.
OWNER_CODES = {"01": "State Highway Agency", "02": "County Highway Agency", "03": "Town or Township Highway Agency",
               "04": "City or Municipal Highway Agency", "11": "State Park, Forest, or Reservation Agency",
               "12": "Local Park, Forest, or Reservation Agency", "21": "Other State Agencies",
               "25": "Other Local Agencies", "26": "Private (other than railroad)", "27": "Railroad",
               "31": "State Toll Authority", "32": "Local Toll Authority", "80": "Unknown"}
ITEMS = {"58": ("Deck", "DECK_COND_058"), "59": ("Superstructure", "SUPERSTRUCTURE_COND_059"),
         "60": ("Substructure", "SUBSTRUCTURE_COND_060"), "61": ("Channel", "CHANNEL_COND_061"),
         "62": ("Culvert", "CULVERT_COND_062")}
STATUS_41 = {"A": "Open, no restriction", "B": "Open, posting recommended but not legally implemented",
             "D": "Open, temporary shoring", "E": "Open, temporary structure", "K": "Closed",
             "P": "Posted for load", "R": "Posted for other load-capacity restriction"}
MAX_EVIDENCE_PAGES = 8


def esc(x):
    return html.escape(str(x)) if x not in (None, "", "nan") else NA


def tag(label):
    lab = label.split()[0].upper() if label else ""
    cls = {"PUBLIC": "pub", "DERIVED": "der", "SIMULATED": "sim"}.get(lab, "rule")
    return f'<span class="{cls}">{html.escape(label)}</span>'


def latlon(row):
    def dms(v, n):
        v = str(v).zfill(n + 6)
        return int(v[:n]) + int(v[n:n + 2]) / 60 + int(v[n + 2:]) / 100 / 3600
    try:
        return dms(row["LAT_016"], 2), -dms(row["LONG_017"], 3)
    except (ValueError, TypeError, KeyError):
        return None


def locator_png(sn):
    """Small offline locator: this bridge (red) among the dataset's bridges (grey). No basemap."""
    from PIL import Image, ImageDraw
    b = T._bridges()
    pts = {r["STRUCTURE_NUMBER_008"]: latlon(r) for _, r in b.iterrows()}
    pts = {k: v for k, v in pts.items() if v}
    if sn not in pts:
        return None
    lats, lons = [p[0] for p in pts.values()], [p[1] for p in pts.values()]
    W, H, pad = 520, 230, 14
    x = lambda lo: pad + (lo - min(lons)) / (max(lons) - min(lons)) * (W - 2 * pad)
    y = lambda la: H - pad - (la - min(lats)) / (max(lats) - min(lats)) * (H - 2 * pad)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W - 1, H - 1], outline=(200, 200, 200))
    for k, (la, lo) in pts.items():
        d.ellipse([x(lo) - 2, y(la) - 2, x(lo) + 2, y(la) + 2], fill=(170, 170, 170))
    la, lo = pts[sn]
    d.ellipse([x(lo) - 7, y(la) - 7, x(lo) + 7, y(la) + 7], outline=(200, 0, 0), width=3)
    d.text((6, 4), "W", fill=(120, 120, 120))
    d.text((W - 14, 4), "E", fill=(120, 120, 120))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue(), (la, lo)


# ------------------------------------------------------------------ data
def gather(sn: str) -> dict:
    b = T._bridges()
    rows = b[b.STRUCTURE_NUMBER_008 == sn]
    if rows.empty:
        raise ValueError(f"unknown bridge {sn}")
    row = rows.iloc[0].to_dict()
    findings = json.loads((OUT / "findings.json").read_text(encoding="utf-8"))
    flags = [f for f in findings if f["structure_number"] == sn]
    reps_json = {r["file"]: r for r in json.loads((OUT / "reports.json").read_text(encoding="utf-8"))}
    ev = T.get_report_evidence(sn)
    reports = []
    for r in ev.get("reports", []):
        printed = (reps_json.get(r["file"]) or {}).get("ratings", {})
        reports.append(r | {"printed_labels": {k: v.get("label_as_printed") for k, v in printed.items()}})
    mine = {x["file"]: x["label"] for x in RI.reports_for(sn)}
    public = []
    dbp = OUT / "bridgewatch.sqlite"
    if dbp.exists():
        con = sqlite3.connect(dbp)
        for rep, page, idx, data in con.execute(
                "SELECT report, page, idx, data FROM llm_findings WHERE verified=1 ORDER BY report, page, idx"):
            if rep in mine:
                d = json.loads(data)
                public.append({"file": rep, "page": page, "label": mine[rep], "component": d["component"],
                               "element": d.get("element"), "condition": d["observed_condition"],
                               "quote": d["evidence_quote"]})
    decisions = json.loads((OUT / "decisions.json").read_text()) if (OUT / "decisions.json").exists() else {}
    audit = []
    if (OUT / "audit_log.csv").exists():
        with open(OUT / "audit_log.csv", encoding="utf-8") as fh:
            audit = [r for r in csv.DictReader(fh)
                     if r["bridge"].replace(" ", "") == f"{row['STRUCTURE_NUMBER_008'][0]}-"
                     f"{row['STRUCTURE_NUMBER_008'][1:3]}-{row['STRUCTURE_NUMBER_008'][3:6]}{sn[6:9]}"]
    recs = {f: (reps_json.get(f) or {}).get("recommendations", []) for f in mine}
    return {"sn": sn, "row": row, "flags": flags, "reports": reports, "report_status": ev["status"],
            "recs": recs,
            "history": T.get_bridge_history(sn), "work_orders": T.get_work_orders(sn, limit=15),
            "corrections": __import__("data_store").corrections_for_bridge(sn),
            "bridge_edits": __import__("data_store").edits_for("bridges", [sn]),
            "review": RS.get_review(sn), "dataset_as_of": RS.dataset_as_of(), "app_data_as_of": RS.app_data_as_of(),
            "public": public, "decisions": {k: v for k, v in decisions.items() if k in {f["id"] for f in flags}},
            "audit": audit}


# ------------------------------------------------------------------ summary (HTML -> PDF)
CSS = """
* {font-family: sans-serif; font-size: 9pt; line-height: 1.25;}
h1 {font-size: 15pt; margin: 0 0 2pt 0;} h2 {font-size: 11pt; margin: 9pt 0 3pt 0; color: #1f3b5a;}
p {margin: 2pt 0;} .small {font-size: 7.5pt; color: #555;}
table {border-collapse: collapse; width: 100%; margin: 2pt 0;}
td, th {border: 0.5pt solid #bbb; padding: 2pt 3pt; vertical-align: top; font-size: 8pt;}
th {background-color: #eef2f6; text-align: left;}
.note {border: 0.8pt solid #c9a227; background-color: #fff8e1; padding: 4pt;}
.pub {color: #1d4ed8; font-weight: bold;} .der {color: #15803d; font-weight: bold;}
.sim {color: #c2410c; font-weight: bold;} .rule {color: #555; font-weight: bold;}
"""


def summary_html(g, generated, engineer):
    r = g["row"]
    sn = g["sn"]
    bd = f"{sn[0]}-{sn[1:3]}-{sn[3:6]}"
    raw90 = str(r.get("DATE_OF_INSPECT_090") or "")
    loc = latlon(r)
    o = str(r.get("OWNER_022") or "")
    h = [f"<h1>Bridge Brief — {esc(bd)} {esc(sn[6:9])} · {esc(r.get('TOWN'))}</h1>",
         f"<p class='small'>Generated {generated}" + (f" for {esc(engineer)}" if engineer else "")
         + " · BridgeWatch · Hackathon exercise on public and simulated data</p>",
         f"<p class='small'>Data as of: provided dataset files last modified {esc(g['dataset_as_of'])} "
         "(static files; no live external data connection) · app review data last saved "
         f"{esc(g['app_data_as_of'])}. Source ratings and findings are shown exactly as in their original "
         "records; this app does not edit source data.</p>",
         f"<p class='note'><b>{DISCLAIMER}</b> Report values and NBI values are separate sources and are "
         "shown side by side without explanation of differences.</p>",
         "<p class='small'>Source labels: " + " · ".join(f"{tag(k)} {v}" for k, v in LABEL_DEF.items()) + "</p>"]

    # 1. identity
    h.append(f"<h2>1. Bridge {tag('DERIVED (NBI 2025)')}</h2><table>")
    ident = [("Structure number (Item 8)", sn), ("BR. DEPT. NO. / BIN", f"{bd} / {sn[6:9]}"),
             ("Town", r.get("TOWN")), ("Facility carried / route (Item 7)", (r.get("FACILITY_CARRIED_007") or "").strip()),
             ("Feature intersected (Item 6A)", (r.get("FEATURES_DESC_006A") or "").strip()),
             ("Location (Item 9)", (r.get("LOCATION_009") or "").strip()),
             ("Owner (Item 22)", f"{o} — {OWNER_CODES[o]}" if o in OWNER_CODES else (f"code {o}" if o else None)),
             ("Latitude / longitude (Items 16/17)", f"{loc[0]:.5f}, {loc[1]:.5f}" if loc else None),
             ("Year built (Item 27)", r.get("YEAR_BUILT_027")),
             ("Average daily traffic (Items 29/30)", f"{r.get('ADT_029')} ({r.get('YEAR_ADT_030')})" if r.get("ADT_029") else None),
             ("Detour length (Item 19)", f"{r.get('DETOUR_KILOS_019')} km" if r.get("DETOUR_KILOS_019") else None),
             ("Status (Item 41)", f"{r.get('OPEN_CLOSED_POSTED_041')} — {STATUS_41.get(r.get('OPEN_CLOSED_POSTED_041'), NA)}"
              if r.get("OPEN_CLOSED_POSTED_041") else None)]
    h += [f"<tr><th>{k}</th><td>{esc(v)}</td></tr>" for k, v in ident]
    h.append("</table>")
    if loc:
        h.append("<p class='small'>Locator plot (no basemap): this bridge (red circle) among the 200 dataset "
                 f"bridges (grey), from NBI Items 16/17 {tag('DERIVED')}.</p><img src='locator.png' width='300'/>")

    # 2. current ratings
    h.append(f"<h2>2. Current condition ratings — two separate sources</h2>")
    h.append(f"<p><b>NBI 2025 record</b> {tag('DERIVED (NBI)')} · last inspection (Item 90, MMYY "
             f"{raw90.zfill(4) if raw90.isdigit() else NA}): {esc(nbi_month_text(raw90)) if raw90 else NA}</p>")
    def nbi_cell(c):
        e = g["bridge_edits"].get(c)
        return esc(r.get(c)) + (f" <b>(corrected; source value {esc(e['source_value'])})</b>" if e else "")
    h.append("<table><tr><th>Item</th><th>NBI 2025 value</th></tr>"
             + "".join(f"<tr><td>{k} {n}</td><td>{nbi_cell(c)}</td></tr>" for k, (n, c) in ITEMS.items())
             + "</table>")
    if not g["reports"]:
        h.append(f"<p><b>Inspection report ratings:</b> {NA} — no inspection report on file for this bridge.</p>")
    for rep in g["reports"]:
        h.append(f"<p><b>Report as printed</b> {tag(rep['label'] + ' report')} · {esc(rep['file'])} · "
                 f"report date {esc(rep.get('date'))}</p>")
        if not rep["ratings"]:
            h.append(f"<p class='small'>{esc(rep.get('ratings_status', NA))}</p>")
            continue
        h.append("<table><tr><th>Item</th><th>Value as printed</th><th>Printed label</th><th>Page</th></tr>"
                 + "".join(f"<tr><td>{x['item']} {x['component']}</td><td>{esc(x['value'])}</td>"
                           f"<td>{esc(rep['printed_labels'].get(x['item']))}</td><td>{x['page']}</td></tr>"
                           for x in rep["ratings"]) + "</table>")

    # 3. comparison
    h.append("<h2>3. Report vs NBI comparison (neutral)</h2>")
    if g["reports"] and any(rep["ratings"] for rep in g["reports"]):
        h.append("<table><tr><th>Report</th><th>Item</th><th>Report (as printed, page)</th>"
                 f"<th>NBI 2025 {tag('DERIVED')}</th><th>Values differ?</th></tr>")
        for rep in g["reports"]:
            for x in rep["ratings"]:
                nv = r.get(ITEMS[x["item"]][1])
                h.append(f"<tr><td>{esc(rep['file'])} {tag(rep['label'])}</td><td>{x['item']}</td>"
                         f"<td>{esc(x['value'])} (p.{x['page']})</td><td>{esc(nv)}</td>"
                         f"<td>{'Yes' if str(nv) != str(x['value']) else 'No'}</td></tr>")
        h.append("</table><p class='small'>Differences are listed, not explained. Verify against an actual "
                 "inspection before updating any inventory record.</p>")
    else:
        h.append(f"<p>{NA} — no report ratings to compare.</p>")

    # 4. history
    h.append(f"<h2>4. Rating history {tag('DERIVED (NBI 1992-2025)')}</h2>")
    hist = g["history"]
    if hist:
        h.append("<table><tr><th>NBI year</th><th>Deck</th><th>Super</th><th>Sub</th><th>Channel</th><th>Culvert</th></tr>"
                 + "".join(f"<tr><td>{x['year']}</td><td>{esc(x['deck'])}</td><td>{esc(x['super'])}</td>"
                           f"<td>{esc(x['sub'])}</td><td>{esc(x['channel'])}</td><td>{esc(x['culvert'])}</td></tr>"
                           for x in hist[-12:]) + "</table>")
        if len(hist) > 12:
            h.append(f"<p class='small'>Last 12 of {len(hist)} years shown ({hist[0]['year']}–{hist[-1]['year']}).</p>")
    else:
        h.append(f"<p>{NA}</p>")

    # 5. findings
    h.append("<h2>5. Inspection findings</h2>")
    if not g["flags"] and not g["public"]:
        h.append(f"<p>{NA} — no findings on file for this bridge.</p>")
    for f in g["flags"]:
        h.append(f"<p><b>[{esc(f['id'])}] {esc(f['title'])}</b></p><p>{esc(f['detail'])}</p>")
        if f.get("severity") or f.get("urgency"):
            h.append(f"<p class='small'>Severity / urgency as printed in the report: {esc(f.get('severity'))} / "
                     f"{esc(f.get('urgency'))}</p>")
        h.append("<table>" + "".join(
            f"<tr><td>{tag(e.get('label', 'SIMULATED report'))}</td><td>"
            + (f"{esc(e['file'])} p.{e['page']}" + (f" — {esc(e['role'])}" if e.get("role") else "")
               if "file" in e else f"{esc(e.get('dataset') or e.get('rule'))}: {esc(short_note(e.get('note')))}")
            + "</td></tr>" for e in f["evidence"]) + "</table>")
    if g["public"]:
        h.append(f"<p><b>Findings extracted from the public report(s)</b> {tag('PUBLIC report')} — "
                 "each quote verified on the cited page</p><table><tr><th>Component</th><th>Condition</th>"
                 "<th>Quoted evidence</th><th>Source</th></tr>")
        for x in g["public"][:15]:
            h.append(f"<tr><td>{esc(x['component'])} {esc(x.get('element') or '')}</td><td>{esc(x['condition'])}</td>"
                     f"<td>“{esc(x['quote'])}”</td><td>{esc(x['file'])} p.{x['page']}</td></tr>")
        h.append("</table>")
        if len(g["public"]) > 15:
            h.append(f"<p class='small'>15 of {len(g['public'])} public-report findings shown.</p>")

    # 6. work orders
    h.append(f"<h2>6. Work orders {tag('SIMULATED work orders')}</h2>")
    un = [f for f in g["flags"] if f["kind"] == "UNADDRESSED"]
    for f in un:
        h.append(f"<p>[{esc(f['id'])}] {esc((f.get('action') or {}).get('element', 'Finding'))}: "
                 "<b>No matching work order found in the provided dataset.</b></p>")
    if g["work_orders"]:
        h.append("<p class='small'>Related work orders on this bridge (matches are considered only within the "
                 "provided dataset; a related work order is not necessarily a response to a finding):</p>"
                 "<table><tr><th>Work order</th><th>Opened</th><th>Work type</th><th>Status</th></tr>"
                 + "".join(f"<tr><td>{esc(w['work_order_id'])}</td><td>{esc(w['date'])}</td>"
                           f"<td>{esc(w['work_type'])}</td><td>{esc(w['status'])}</td></tr>"
                           for w in g["work_orders"]) + "</table>")
    else:
        h.append(f"<p>{NA} — no work orders for this bridge in the provided dataset.</p>")

    # 7. decisions
    h.append("<h2>Corrections applied to this bridge's data</h2>")
    if g["corrections"]:
        h.append("<p class='small'>Values below were changed in this app; the provided dataset files are "
                 "unchanged and the source values are kept.</p><table><tr><th>When</th><th>By</th><th>Table</th>"
                 "<th>Field</th><th>Source value</th><th>New value</th><th>Reason</th></tr>"
                 + "".join(f"<tr><td>{esc(c['at'])}</td><td>{esc(c['who'])}</td><td>{esc(c['tbl'])}</td>"
                           f"<td>{esc(c['col'] if c['kind'] == 'edit' else 'new row')}</td>"
                           f"<td>{esc(c['source_value'])}</td><td>{esc(c['new_value'])[:160]}</td>"
                           f"<td>{esc(c['reason'])}</td></tr>" for c in g["corrections"]) + "</table>")
    else:
        h.append(f"<p>{NA} — no corrections to this bridge's data; all values are as provided.</p>")
    h.append("<h2>7. Engineer notes and logged decisions</h2>")
    rv = g["review"]
    h.append("<p><b>Bridge review</b> (engineer input, saved in the app)</p><table>"
             + "".join(f"<tr><th>{lbl}</th><td>{esc(rv.get(k))}</td></tr>" for k, lbl in RS.REVIEW_FIELDS.items())
             + f"<tr><th>Last saved</th><td>{esc(rv.get('updated_at'))}"
             + (f" by {esc(rv.get('updated_by'))}" if rv.get("updated_by") else "") + "</td></tr></table>")
    if g["decisions"] or g["audit"]:
        h.append("<table><tr><th>When</th><th>Finding</th><th>Decision</th><th>By</th><th>Note</th></tr>"
                 + "".join(f"<tr><td>{esc(a['timestamp'])}</td><td>{esc(a['finding_id'])}</td>"
                           f"<td>{esc(a['decision'])}</td><td>{esc(a['engineer'])}</td><td>{esc(a.get('note'))}</td></tr>"
                           for a in g["audit"]) + "</table>")
    else:
        h.append(f"<p>{NA} — no decisions or notes logged for this bridge.</p>")
    h.append(f"<p class='small'>Cited report pages follow, with highlights only where the evidence locator "
             "confirmed the exact value or quote.</p>")
    return "\n".join(h)


def short_note(note, limit=420):
    """Keep table cells short enough to lay out (one cell can't split across pages). Long
    related-work-order lists are cut with a count; the full list is in section 6 and the app."""
    note = note or ""
    if len(note) <= limit:
        return note
    head = note[:limit].rsplit(";", 1)[0]
    rest = note[len(head):].count(";") + 1
    return f"{head}; … and {rest} more (see section 6 / the app for the full list)"


def chunk_tables(html_text: str, rows: int = 4) -> str:
    """Split long tables into consecutive tables of <= `rows` rows (repeating a header row of
    <th> cells), so the layout engine can break pages between them instead of overflowing."""
    def split(m):
        body = m.group(1)
        trs = re.findall(r"<tr>.*?</tr>", body, re.S)
        if len(trs) <= rows + 1:
            return m.group(0)
        head = trs[0] if "<td" not in trs[0] else ""
        data = trs[1:] if head else trs
        return "".join(f"<table>{head}{''.join(data[i:i + rows])}</table>" for i in range(0, len(data), rows))
    return re.sub(r"<table>(.*?)</table>", split, html_text, flags=re.S)


# ------------------------------------------------------------------ evidence pages
def evidence_plan(g):
    """(file, page) -> list of {what, kind, args} citations, using the same locator as the app."""
    plan = {}

    def add(file, page, label, item):
        plan.setdefault((file, page), {"label": label, "items": []})["items"].append(item)
    for rep in g["reports"]:
        for x in rep["ratings"]:
            add(rep["file"], x["page"], rep["label"],
                {"what": f"Item {x['item']} = {x['value']}", "kind": "rating", "item": x["item"], "value": x["value"]})
    for f in g["flags"]:
        for e in f["evidence"]:
            if "file" not in e:
                continue
            role = e.get("role") or ""
            q = None
            m = re.search(r"“(.+?)”", f["detail"])
            if role.startswith("finding") and m:
                q = m.group(1)
            elif role.startswith("recommendation"):
                # the recommendation bullet as printed: "<Urgency>: address <element> - <text>"
                rr = [x for x in g["recs"].get(e["file"], []) if x["page"] == e["page"] and x["urgency"]
                      and f"address {x['element']}" in role]
                q = f"{rr[0]['urgency']}: address {rr[0]['element']} - {rr[0]['text']}" if len(rr) == 1 else None
            elif role.startswith("stated inspection interval"):
                q = re.search(r"“(.+?)”", f["detail"]).group(1) if "“" in f["detail"] else None
            elif role.startswith("urgency legend"):
                lg = re.search(r"'(.+)'", role)
                q = lg.group(1) if lg else None
            if role.startswith("rating as printed"):
                continue                       # the report's rating cells are already planned above
            add(e["file"], e["page"], e.get("label", "SIMULATED report").split()[0],
                {"what": f"[{f['id']}] {role or 'cited page'}", "kind": "quote" if q else "page", "quote": q})
    for x in g["public"][:6]:
        add(x["file"], x["page"], "PUBLIC", {"what": f"{x['component']}: {x['condition']}", "kind": "quote",
                                             "quote": x["quote"]})
    return dict(list(plan.items())[:MAX_EVIDENCE_PAGES])


def resolve_plan(plan):
    out = []
    for (file, page), v in plan.items():
        rects, lines = [], []
        seen = set()
        for it in v["items"]:
            key = (it["kind"], it.get("item"), it.get("quote"), it["what"])
            if key in seen:
                continue
            seen.add(key)
            if it["kind"] == "rating":
                loc = EV.locate_rating(file, it["item"], page, it["value"])
                ok, r = loc["ok"], ([loc["rect"]] if loc["ok"] else [])
            elif it["kind"] == "quote" and it.get("quote"):
                loc = EV.locate_quote(file, page, it["quote"])
                ok, r = loc["ok"], (loc["rects"] if loc["ok"] else [])
            else:
                loc, ok, r = {"reason": "citation points to the page, not to a specific value or quote"}, False, []
            rects += r
            lines.append(("Highlighted" if ok else "Not highlighted") + f": {it['what']}"
                         + (f" - {loc.get('method')}" if ok else f" - {loc.get('reason')}"))
        out.append({"file": file, "page": page, "label": v["label"], "rects": rects, "lines": lines})
    return out


# ------------------------------------------------------------------ build
def build_brief(sn: str, engineer: str = "", generated: str = None) -> bytes:
    g = gather(sn)
    generated = generated or datetime.now().strftime("%Y-%m-%d %H:%M")
    arch = fitz.Archive()
    loc = locator_png(sn)
    if loc:
        arch.add(loc[0], "locator.png")
    # Measure-then-place layout. PyMuPDF's own page splitting overshoots the page when it can't split
    # a block, so we paginate ourselves: split into small blocks (paragraph / table chunk / image;
    # a heading stays with the block after it), measure each block's height, start a new page when
    # it doesn't fit, then place it into a box exactly its height. A block taller than a whole page
    # raises - content is never drawn past the margin or silently dropped.
    blocks = [b for b in re.split(r"(?=<h2>|<p[ >]|<table>|<img )",
                                  chunk_tables(summary_html(g, generated, engineer))) if b.strip()]
    merged = []
    for b in blocks:                                # keep headings with their first block
        if merged and merged[-1].lstrip().startswith("<h2>") and "</h2>" in merged[-1] \
                and merged[-1].rstrip().endswith("</h2>"):
            merged[-1] += b
        else:
            merged.append(b)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("letter")
    where = mediabox + (40, 40, -40, -52)

    def height(block):
        more, filled = fitz.Story(html=block, user_css=CSS, archive=arch).place(
            fitz.Rect(where.x0, 0, where.x1, 20000))
        return fitz.Rect(filled).y1

    dev = writer.begin_page(mediabox)
    y = where.y0
    for block in merged:
        h = height(block)
        if h > where.height:
            raise RuntimeError(f"Bridge Brief layout: a block is {h:.0f} pt tall, taller than a page "
                               f"({where.height:.0f} pt)")
        if y + h > where.y1:
            writer.end_page()
            dev = writer.begin_page(mediabox)
            y = where.y0
        story = fitz.Story(html=block, user_css=CSS, archive=arch)
        more, filled = story.place(fitz.Rect(where.x0, y, where.x1, min(where.y1, y + h + 2)))
        if more or fitz.Rect(filled).y1 > where.y1 + 1:
            raise RuntimeError("Bridge Brief layout: block did not fit where it was measured to fit")
        story.draw(dev)
        y = fitz.Rect(filled).y1 + 2
    writer.end_page()
    writer.close()
    doc = fitz.open("pdf", buf.getvalue())

    for ev in resolve_plan(evidence_plan(g)):
        pg = doc.new_page(width=mediabox.width, height=mediabox.height)
        head = (f"Cited report page - {ev['file']} - page {ev['page']} - {ev['label']}\n"
                + "\n".join(ev["lines"])
                + "\nRendered from the original PDF in memory; the source file is not modified.")
        rc = fitz.Rect(40, 36, mediabox.width - 40, 36 + 12 * (3 + len(ev["lines"])))
        pg.insert_textbox(rc, head, fontsize=8, fontname="helv")
        png = EV.render(ev["file"], ev["page"], ev["rects"], zoom=1.6)
        pg.insert_image(fitz.Rect(40, rc.y1 + 6, mediabox.width - 40, mediabox.height - 52), stream=png,
                        keep_proportion=True)

    n = len(doc)
    for i, pg in enumerate(doc, start=1):
        pg.insert_textbox(fitz.Rect(40, mediabox.height - 44, mediabox.width - 40, mediabox.height - 20),
                          f"BridgeWatch Bridge Brief · {sn} · generated {generated} · page {i}/{n}\n{DISCLAIMER}",
                          fontsize=7, fontname="helv", color=(0.35, 0.35, 0.35))
    doc.set_metadata({"title": f"Bridge Brief {sn}", "creator": "BridgeWatch", "subject": DISCLAIMER})
    return doc.tobytes(garbage=3, deflate=True)


def preview_pngs(pdf_bytes: bytes, zoom: float = 1.3) -> list[bytes]:
    """Page images of the SAME bytes that are downloaded."""
    doc = fitz.open("pdf", pdf_bytes)
    return [p.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png") for p in doc]


if __name__ == "__main__":
    import sys
    sn = sys.argv[1] if len(sys.argv) > 1 else "A130010KBDOTNBI"
    pdf = build_brief(sn, generated="TEST")
    out = OUT / f"brief_{sn}.pdf"
    out.write_bytes(pdf)
    print(out, len(pdf), "bytes,", len(fitz.open("pdf", pdf)), "pages")
