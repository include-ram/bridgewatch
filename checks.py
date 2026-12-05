"""Deterministic checks: turn extracted reports into auditable findings.

Every finding carries evidence: file + page, the dataset row it was compared
against, and the rule that fired. Grok never decides a flag; it only explains
and drafts (grok.py). An engineer approves or rejects every action (app.py).

Run:  python checks.py   ->  out/findings.json, out/bridges_summary.json
"""
import json
import math
import re
import sys
from datetime import date, timedelta

import pandas as pd

from config import (AS_OF, CRITICAL_FOLLOWUP_DAYS, COMPONENTS, DATA, EXPECTED_URGENCY, NBI_COLS, OUT,
                    RATING_TOLERANCE, SEVERITY_RANK, URGENCY_DAYS, URGENCY_RANK)

# ---------------------------------------------------------------- reference data
def load():
    # current data = provided files + active user corrections (data_store); copies, never the cache
    import data_store as DS
    b = DS.table("bridges").copy()
    wo = DS.table("work_orders").copy()
    wo["DATE_OPENED"] = pd.to_datetime(wo.DATE_OPENED, errors="coerce").dt.date
    crews = DS.table("crews").copy()
    uc = DS.table("unit_costs").copy()
    for c in ("quantity", "office_estimate_unit", "low_bid_unit", "avg_other_bids_unit"):
        uc[c] = pd.to_numeric(uc[c], errors="coerce")
    proj = DS.table("projects").copy()
    hist = DS.table("rating_history").copy()
    return b, wo, crews, uc, proj, hist


# Work-order types that count as acting on a deficiency. Structural defects are
# only "addressed" by emergency shoring / a contract project, not by sweeping.
STRUCTURAL = {"Beams/girders", "Diaphragms", "Bearings", "Piers", "Abutments",
              "Wingwalls", "Scour", "Culvert barrel", "Load rating"}
ADDRESSED_BY = {
    "Joints": {"Reseal deck joint"},
    "Wearing surface": {"Patch potholes on bridge deck"},
    "Deck": {"Patch potholes on bridge deck", "Seal deck cracks", "Emergency shoring / temporary repair"},
    "Railing": {"Repair guardrail / bridge railing after collision"},
    "Signs": {"Install / replace signs (clearance, posting, object markers)", "Remove graffiti"},
    "Channel": {"Remove debris at piers / upstream face", "Emergency shoring / temporary repair"},
    "Load rating": {"Install / replace signs (clearance, posting, object markers)"},
}
EMERGENCY = {"Emergency shoring / temporary repair"}

# Reference MassDOT pay items (DERIVED_unit_costs.csv, 2026 bids) per element.
COST_ITEMS = {
    "Joints": ["482.31"], "Wearing surface": ["451.0", "451"], "Railing": ["620.13"],
    "Bearings": ["913.21"], "Beams/girders": ["107.97"], "Diaphragms": ["107.97"],
    "Scour": ["983.120", "983.12"], "Channel": ["983.120", "983.12"],
    "Abutments": ["953.12"], "Load rating": ["847.10", "847.1"],
}
EMERGENCY_ITEMS = ["950.11", "106.88"]
UNIT_ALIAS = {"LF": "FT", "EA": "EA", "SF": "SF", "SY": "SY"}


def cost_ref(uc, items):
    rows = uc[uc.item_no.isin(items)]
    if rows.empty:
        return None
    r = rows.iloc[0]
    return {
        "item_no": r.item_no, "description": r.item_description, "unit": r.unit,
        "low_bid_unit": float(rows.low_bid_unit.median()),
        "avg_bid_unit": float(rows.avg_other_bids_unit.median()),
        "engineer_est_unit": float(rows.office_estimate_unit.median()),
        "source_pdf": r.source_pdf, "n_contracts": int(rows.source_pdf.nunique()),
    }


def estimate(uc, element, qty):
    ref = cost_ref(uc, COST_ITEMS.get(element, []))
    if not ref:
        return None
    m = re.match(r"([\d,.]+)\s*([A-Z]+)", qty or "")
    total = None
    if m and UNIT_ALIAS.get(m.group(2)) == ref["unit"]:
        n = float(m.group(1).replace(",", ""))
        total = {"low": round(n * ref["low_bid_unit"]), "avg": round(n * ref["avg_bid_unit"])}
    return {**ref, "total": total}


# ---------------------------------------------------------------- helpers
def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def nbi_month(mmyy):
    """NBI Item 90 is MMYY (the CSV drops the leading zero: 924 -> 0924).
    Returns (year, month) - month precision only; no day is ever invented."""
    if not mmyy or not str(mmyy).isdigit():
        return None
    s = str(mmyy).zfill(4)
    yy, mm = int(s[2:]), int(s[:2])
    if not 1 <= mm <= 12:
        return None
    return (2000 + yy if yy < 50 else 1900 + yy, mm)


def nbi_month_text(mmyy):
    ym = nbi_month(mmyy)
    return f"{MONTHS[ym[1] - 1]} {ym[0]}" if ym else "unknown"


def pick_crew(crews, district, element):
    """Structural work needs the contractor; in-house crews can't do deck
    concrete/joints Dec 1 - Mar 31."""
    # crews exist for District 1 (Western MA) and 6 (Greater Boston); District 4
    # bridges in Cambridge/Somerville fall back to District 6 crews.
    d = 1 if int(district) == 1 else 6
    pool = crews[crews.DISTRICT.str.contains(f"District {d} ")]
    winter = AS_OF.month in (12, 1, 2, 3)
    if element in STRUCTURAL:
        c = pool[pool.CREW.str.contains("CONTRACTOR")].iloc[0]
        note = "Contract crew required (in-house crews cannot do structural steel, bearings, scour)."
    else:
        inh = pool[~pool.CREW.str.contains("CONTRACTOR")].copy()
        inh["h"] = inh.HOURS_PER_WEEK_AVAILABLE.astype(float)
        c = inh.sort_values("h", ascending=False).iloc[0]
        note = f"In-house crew, {c.HOURS_PER_WEEK_AVAILABLE} h/week available."
    # BOOKED_THROUGH means booked through that date - not an availability slot.
    note += f" Booked through {c.BOOKED_THROUGH} (no confirmed slot in the data)."
    blocked = (winter and element in {"Joints", "Deck", "Wearing surface"}
               and "No deck concrete or joint work" in str(c.WINTER_RESTRICTION))
    if blocked:
        note += f" Winter restriction blocks this work on {AS_OF.isoformat()}: '{c.WINTER_RESTRICTION}'."
    return {"crew": c.CREW, "booked_through": c.BOOKED_THROUGH, "winter_blocked": blocked,
            "note": note, "winter_restriction": c.WINTER_RESTRICTION, "label": "SIMULATED crew calendar"}


def owner_of(br):
    """NBI Item 22: 01 state highway agency; 02 county; 03 town; 04 city."""
    o = str(br.get("OWNER_022") or "").zfill(2)
    return "MassDOT" if o == "01" else "Municipal" if o in ("02", "03", "04") else "Other"


def consequence(br):
    """Traffic x detour: who is hurt if this bridge has to close."""
    adt = _int(br.get("ADT_029")) or 0
    det = _int(br.get("DETOUR_KILOS_019")) or 1
    return round(math.log10(adt + 10) * math.log10(det + 10), 2)


# ---------------------------------------------------------------- main
def run():
    b, wo, crews, uc, proj, hist = load()
    reports = json.loads((OUT / "reports.json").read_text(encoding="utf-8"))
    nbi = b.set_index("STRUCTURE_NUMBER_008")
    cur = [r for r in reports if r["source"] == "current" and r.get("has_text")]
    prior = {(r["bdept"], r["bin"]): r for r in reports if r["source"] == "prior"}
    findings, fid, seen_keys = [], 0, set()

    def label_evidence(rep, e):
        """Every piece of evidence carries its own source label, so SIMULATED report /
        work-order claims and DERIVED NBI claims are never blended."""
        if "label" in e:
            return e
        if "file" in e:
            lab = "PUBLIC report" if e["file"].lower().startswith(("ashfield", "pittsfield", "plymouth")) \
                else "SIMULATED report"
        elif "dataset" in e:
            lab = ("DERIVED (NBI)" if "bridges" in e["dataset"] or "rating_history" in e["dataset"]
                   else e["dataset"].split("_", 1)[0])
        else:
            lab = "RULE"
        return {**e, "label": lab}

    def add(rep, br, kind, tier, title, detail, evidence, action=None, **extra):
        nonlocal fid
        # stable de-dup key: bridge + report + kind + cited page + normalized text
        page = next((e.get("page") for e in evidence if "file" in e), None)
        key = (rep["structure_number"], rep["file"], kind, page,
               re.sub(r"[^a-z0-9]+", " ", f"{extra.get('item', '')} {detail}".lower()).strip()[:160])
        if key in seen_keys:
            return
        seen_keys.add(key)
        fid += 1
        evidence = [label_evidence(rep, e) for e in evidence]
        findings.append({
            "id": f"F{fid:03d}", "kind": kind, "tier": tier, "title": title, "detail": detail,
            "structure_number": rep["structure_number"], "bdept": rep["bdept"], "bin": rep["bin"],
            "town": rep["town"], "report": rep["file"], "report_date": rep["date"],
            "itype": rep["itype"], "evidence": evidence, "action": action,
            "adt": _int(br.get("ADT_029")), "detour_km": _int(br.get("DETOUR_KILOS_019")),
            "consequence": consequence(br), "status": "pending",
            "owner": owner_of(br), "label": "SIMULATED report", "dedupe_key": "|".join(map(str, key)),
            **extra,
        })

    # fallback join: BR. DEPT. NO. + BIN = first 9 chars of Item 8
    prefix = {s[:9]: s for s in nbi.index}
    for rep in reports:
        if rep.get("has_text") is False or rep.get("structure_number") in nbi.index:
            continue
        key = rep.get("bdept", "").replace("-", "") + rep.get("bin", "")
        rep["structure_number"] = prefix.get(key, rep.get("structure_number"))

    for rep in cur:
        sn = rep["structure_number"]
        if sn not in nbi.index:
            print("not in NBI:", rep["file"], sn, file=sys.stderr)
            continue
        br = nbi.loc[sn].to_dict()
        rdate = date.fromisoformat(rep["date"])
        bwo = wo[(wo.STRUCTURE_NUMBER_008 == sn) & (wo.DATE_OPENED >= rdate)]
        district = br.get("HIGHWAY_DISTRICT_002") or "6"
        cite = lambda page: {"file": rep["file"], "page": page}

        # 1) Unaddressed urgent findings: table rows + narrative recommendations
        urgent = [dict(d, origin="deficiency table") for d in rep["deficiencies"]
                  if d["urgency"] in ("Immediate", "ASAP")]
        for rec in rep["recommendations"]:
            if rec["urgency"] in ("Immediate", "ASAP") and len(rec["text"]) > 60:
                el = rec["element"].strip().capitalize()
                el = {"Beams/girders": "Beams/girders", "Culvert barrel": "Culvert barrel",
                      "Load rating": "Load rating"}.get(el, el.title() if "/" not in el else el)
                urgent.append({"element": el, "description": rec["text"], "qty": "",
                               "severity": "Critical" if rec["urgency"] == "Immediate" else "Severe",
                               "urgency": rec["urgency"], "page": rec["page"],
                               "origin": "recommendation narrative"})
        seen = set()
        for d in urgent:
            key = (d["element"], d["description"][:40])
            if key in seen:
                continue
            seen.add(key)
            due = rdate + timedelta(days=URGENCY_DAYS[d["urgency"]])
            if due > AS_OF:
                continue  # not overdue yet
            ok_types = (ADDRESSED_BY.get(d["element"], set()) | EMERGENCY)
            if d["element"] in STRUCTURAL:
                ok_types = EMERGENCY | ADDRESSED_BY.get(d["element"], set())
            match = bwo[bwo.WORK_TYPE.isin(ok_types)]
            in_project = proj[proj.description.fillna("").str.contains(rep["bdept"], regex=False)]
            if not match.empty or not in_project.empty:
                continue
            days_over = (AS_OF - due).days
            tier = 1 if d["urgency"] == "Immediate" or d["severity"] == "Critical" else 2
            el = d["element"].lower()
            # related = any work order on this bridge since the report; matching = its type is a repair
            # action for this element. They are listed separately so a deck sweep is never shown as a
            # response to a scour finding.
            related = [{"work_order_id": w.WORK_ORDER_ID, "date": str(w.DATE_OPENED), "work_type": w.WORK_TYPE,
                        "status": w.STATUS, "matches_finding_action": False, "label": "SIMULATED work order"}
                       for w in bwo.sort_values("DATE_OPENED").itertuples()]
            recs = [x for x in rep["recommendations"] if x["urgency"] and x["element"]
                    and x["element"].lower() == el and x["text"][:40] == d["description"][:40]]
            legend = rep.get("urgency_legend")
            ev = [cite(d["page"]) | {"role": f"finding: {d['severity']} / {d['urgency']} as printed ({d['origin']})"}]
            if legend and d["urgency"] == "Immediate":
                ev.append(cite(legend["page"]) | {"role": f"urgency legend: '{legend['immediate']}'"})
            ev += [cite(x["page"]) | {"role": f"recommendation: '{x['urgency']}: address {x['element']}'"}
                   for x in recs]
            ev += [{"dataset": "SIMULATED_work_orders.csv", "label": "SIMULATED work orders",
                    "note": f"No work order matching a {el} repair action ({', '.join(sorted(ok_types))}) since "
                            f"{rep['date']}. Related work orders on this bridge, not matching this finding: "
                            + ("; ".join(f"{w['work_order_id']} {w['work_type']} ({w['status']})" for w in related)
                               or "none")},
                   {"dataset": "DERIVED_projects.csv", "label": "DERIVED (projects)",
                    "note": f"No design-build project mentions {rep['bdept']}"}]
            if tier == 1:
                ev.append({"rule": "MassDOT Bridge Inspection Handbook 4.7.3", "label": "RULE",
                           "note": f"Critical deficiency follow-up due within {CRITICAL_FOLLOWUP_DAYS} days of the "
                                   f"report; {(AS_OF - rdate).days} days have passed"})
            add(rep, br, "UNADDRESSED", tier,
                f"{d['urgency']} {el} finding (simulated report): no matching {el} work order found in this "
                f"dataset ({(AS_OF - rdate).days} days since report)",
                f"The SIMULATED report marks this {d['severity']} / {d['urgency']}: “{d['description']}”"
                + (f" ({d['qty']})" if d.get("qty") else "")
                + (f". Its legend defines {legend['immediate']}." if legend and d["urgency"] == "Immediate" else "."),
                ev,
                action={"type": "Emergency work order" if tier == 1 else "Work order",
                        "element": d["element"], "severity": d["severity"], "urgency": d["urgency"],
                        "crew": pick_crew(crews, district, d["element"]),
                        "cost": estimate(uc, d["element"], d.get("qty")),
                        "emergency_cost": cost_ref(uc, EMERGENCY_ITEMS) if tier == 1 else None,
                        "critical_deficiency_log": d["severity"] == "Critical" or d["urgency"] == "Immediate"},
                severity=d["severity"], urgency=d["urgency"], days_overdue=days_over,
                origin=d["origin"], related_work_orders=related, matching_work_orders=[],
                report_says={"severity": d["severity"], "urgency": d["urgency"], "page": d["page"],
                             "recommendation_pages": [x["page"] for x in recs],
                             "label": "SIMULATED report"})

        # 2) Severity/urgency inconsistent with the report's own legend
        for d in rep["deficiencies"]:
            exp = EXPECTED_URGENCY[d["severity"]]
            if exp != d["urgency"]:
                under = URGENCY_RANK[d["urgency"]] > URGENCY_RANK[exp]
                add(rep, br, "QA_URGENCY", 2 if under else 4,
                    f"{'Under' if under else 'Over'}-prioritized: {d['severity']} rated '{d['urgency']}'",
                    f"{d['element']}: {d['description']}. Legend implies '{exp}'.",
                    [cite(d["page"])],
                    action={"type": "Return report to inspector for correction", "element": d["element"]},
                    severity=d["severity"], urgency=d["urgency"])

        # 3) Report vs inventory: rating gap beyond inspector tolerance
        raw90 = str(br.get("DATE_OF_INSPECT_090") or "")
        mmyy = raw90.zfill(4) if raw90.isdigit() else raw90
        for item, r in rep["ratings"].items():
            rv, nv = _int(r["value"]), _int(br.get(NBI_COLS[item]))
            if rv is None or nv is None or abs(rv - nv) <= RATING_TOLERANCE:
                continue
            lab = f" ({r['label_as_printed']})" if r.get("label_as_printed") else ""
            # A simulated report can't show a real inventory is stale: present a difference for review.
            add(rep, br, "NBI_MISMATCH", 3,
                f"{COMPONENTS[item]}: simulated report {rv}{lab} vs derived NBI 2025 {nv} — ratings differ; "
                "verify against an actual inspection before updating inventory",
                f"SIMULATED report ({rep['date']}, p.{r['page']}): {COMPONENTS[item]} {rv}{lab}. "
                f"DERIVED NBI 2025 record: {NBI_COLS[item]} = {nv}; Item 90 last inspection {nbi_month_text(mmyy)} "
                f"(MMYY {mmyy}). The two sources differ by {abs(rv - nv)} points (inspectors typically agree "
                f"within ±{RATING_TOLERANCE}).",
                [cite(r["page"]) | {"role": f"rating as printed: {rv}{lab}"},
                 {"dataset": "DERIVED_bridges.csv",
                  "note": f"{NBI_COLS[item]}={nv}; DATE_OF_INSPECT_090={raw90} (MMYY {mmyy} = {nbi_month_text(mmyy)})"}],
                action={"type": "Human review: compare with an actual inspection record (no inventory change "
                                "from a simulated report)", "element": COMPONENTS[item]},
                item=item, nbi_inspection_month=nbi_month_text(mmyy))

        # 4) Big drop since the prior-cycle report
        pr = prior.get((rep["bdept"], rep["bin"]))
        if pr:
            for item, r in rep["ratings"].items():
                rv, pv = _int(r["value"]), _int(pr["ratings"].get(item, {}).get("value"))
                if rv is not None and pv is not None and pv - rv >= 2:
                    add(rep, br, "RAPID_DECLINE", 1 if rv <= 4 else 2,
                        f"{COMPONENTS[item]} dropped {pv} -> {rv} in one cycle",
                        f"Prior report {pr['date']} rated {pv}; current {rep['date']} rates {rv}.",
                        [cite(r["page"]), {"file": pr["file"], "page": pr["ratings"][item]["page"]}],
                        action={"type": "Special inspection / load rating review", "element": COMPONENTS[item]})

        # 5) Poor bridge kept on a 24-month cycle
        low = [(k, v) for k, v in sorted(rep["ratings"].items())
               if _int(v["value"]) is not None and _int(v["value"]) <= 4]
        freq, stmt = rep.get("inspection_freq_months"), rep.get("inspection_freq_statement")
        if low and freq and freq > 12 and stmt:
            # labels exactly as printed (4 POOR, 3 SERIOUS); a number alone is not given a label
            desc = ", ".join(f"{COMPONENTS[k]} {v['value']}" + (f" ({v['label_as_printed']})"
                                                                 if v.get("label_as_printed") else "")
                             for k, v in low)
            add(rep, br, "FREQUENCY", 3,
                f"Report states a {freq}-month inspection interval while rating {desc}",
                f"The SIMULATED report says: “{stmt['text']}” (p.{stmt['page']}). It also rates {desc}. "
                "Presented as the report's stated interval, not as an error; an engineer may wish to review it.",
                [cite(stmt["page"]) | {"role": "stated inspection interval"}]
                + [cite(v["page"]) | {"role": f"rating as printed: {v['value']}"
                                      + (f" ({v['label_as_printed']})" if v.get("label_as_printed") else "")}
                   for k, v in low],
                action={"type": "Engineer review of the stated inspection interval"})

        # 6) Load posting recommended but bridge not posted in NBI
        for rec in rep["recommendations"]:
            if "posting" in rec["text"].lower():
                posted = br.get("OPEN_CLOSED_POSTED_041") in ("P", "R", "K")
                signs = bwo[bwo.WORK_TYPE.str.contains("posting")]
                if not posted:
                    add(rep, br, "POSTING", 1,
                        "Load posting required but bridge is not posted",
                        rec["text"],
                        [cite(rec["page"]), {"dataset": "DERIVED_bridges.csv",
                                             "note": f"OPEN_CLOSED_POSTED_041={br.get('OPEN_CLOSED_POSTED_041')} (A = open, no restriction)"},
                         {"dataset": "SIMULATED_work_orders.csv",
                          "note": f"{len(signs)} sign work orders since report"}],
                        action={"type": "Install load posting signs + update Item 41",
                                "element": "Load rating", "crew": pick_crew(crews, district, "Signs"),
                                "cost": cost_ref(uc, ["847.10", "847.1"]), "critical_deficiency_log": True})

    # same bridge: special inspection contradicting a recent routine one
    by_bridge = {}
    for rep in cur:
        by_bridge.setdefault((rep["bdept"], rep["bin"]), []).append(rep)
    for reps in by_bridge.values():
        if len(reps) < 2:
            continue
        reps = sorted(reps, key=lambda r: r["date"])
        a, z = reps[-2], reps[-1]
        br = nbi.loc[z["structure_number"]].to_dict()
        for item, r in z["ratings"].items():
            av, zv = _int(a["ratings"].get(item, {}).get("value")), _int(r["value"])
            if av is not None and zv is not None and av - zv >= 2:
                add(z, br, "RAPID_DECLINE", 1 if zv <= 4 else 2,
                    f"{COMPONENTS[item]}: {z['itype']} inspection rates {zv}, {a['itype']} rated {av} weeks earlier",
                    f"{a['file']} ({a['date']}) vs {z['file']} ({z['date']}).",
                    [{"file": a["file"], "page": a["ratings"][item]["page"]}, {"file": z["file"], "page": r["page"]}],
                    action={"type": "Reconcile ratings / QA review of routine inspection", "element": COMPONENTS[item]})

    # 7) Report words vs report rating (AI cross-check cached by extract_llm.py crosscheck).
    #    The model never changes a rating; a 2+ point gap is flagged for a human.
    dbp = OUT / "bridgewatch.sqlite"
    if dbp.exists():
        import sqlite3
        con = sqlite3.connect(dbp)
        try:
            rows = con.execute("SELECT report, item, recorded, implied, reasoning, quote, quote_score, model "
                               "FROM rating_checks").fetchall()
        except sqlite3.OperationalError:
            rows = []
        byfile = {r["file"]: r for r in cur}
        for rep_file, item, recorded, implied, reasoning, quote, qscore, model in rows:
            rep = byfile.get(rep_file)
            rv = _int(recorded)
            # Flag rule (validated on the 20% test split, see out/eval_results.md):
            # words 2+ points below the rating, OR words describe Poor (<=4) while rated Fair+ (>=5).
            crosses_poor = implied is not None and rv is not None and implied <= 4 and rv >= 5
            if not rep or rv is None or implied is None or qscore < 85 or not (rv - implied >= 2 or crosses_poor):
                continue
            br = nbi.loc[rep["structure_number"]].to_dict()
            add(rep, br, "TEXT_VS_RATING", 1 if implied <= 3 else 2,
                f"{COMPONENTS[item]} rated {rv}, but the report's own words describe about {implied}",
                f"“{quote}” — {reasoning}",
                [{"file": rep_file, "page": rep["ratings"][item]["page"]},
                 {"rule": "FHWA Coding Guide, General Condition Ratings",
                  "note": f"AI cross-check ({model}) compared the narrative with the FHWA definitions; "
                          "the rating itself is unchanged"}],
                action={"type": "QA review of the component rating", "element": COMPONENTS[item]})

    findings.sort(key=lambda f: (f["tier"], -f["consequence"], -(f.get("days_overdue") or 0)))
    (OUT / "findings.json").write_text(json.dumps(findings, indent=1, default=str), encoding="utf-8")
    return findings


if __name__ == "__main__":
    fs = run()
    import collections
    print(collections.Counter((f["tier"], f["kind"]) for f in fs), file=sys.stderr)
    for f in fs:
        if f["tier"] == 1:
            print(f"T{f['tier']} {f['bdept']} {f['town']:10s} {f['kind']:13s} {f['title']}", file=sys.stderr)
