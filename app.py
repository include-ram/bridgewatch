"""BridgeWatch - inspection-to-action gap finder for MassDOT District Bridge Engineers.

Run:  streamlit run app.py
"""
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import fitz
import pandas as pd
import streamlit as st

import grok
from config import AS_OF, DATA, OUT, REPORT_DIRS

st.set_page_config(page_title="BridgeWatch", page_icon="🌉", layout="wide")

AUDIT = OUT / "audit_log.csv"
DECISIONS = OUT / "decisions.json"
TIER_LABEL = {1: "🔴 Act now", 2: "🟠 Overdue / review", 3: "🟡 Reconcile", 4: "⚪ Info"}
KIND_LABEL = {"UNADDRESSED": "Finding not acted on", "NBI_MISMATCH": "Report vs inventory",
              "RAPID_DECLINE": "Rapid decline", "POSTING": "Load posting missing",
              "FREQUENCY": "Inspection interval", "QA_URGENCY": "Report QA"}


# ------------------------------------------------------------------ data
@st.cache_data
def load_findings():
    return json.loads((OUT / "findings.json").read_text(encoding="utf-8"))


@st.cache_data
def load_bridges():
    b = pd.read_csv(DATA / "DERIVED_bridges.csv", low_memory=False, dtype=str)

    def dms(v, deg_len):
        v = str(v).zfill(deg_len + 6)
        d, m, s = int(v[:deg_len]), int(v[deg_len:deg_len + 2]), int(v[deg_len + 2:]) / 100
        return d + m / 60 + s / 3600
    b["lat"] = b.LAT_016.apply(lambda v: dms(v, 2))
    b["lon"] = -b.LONG_017.apply(lambda v: dms(v, 3))
    return b


def load_decisions():
    return json.loads(DECISIONS.read_text()) if DECISIONS.exists() else {}


def record(fid, decision, who, note, finding):
    d = load_decisions()
    d[fid] = {"decision": decision, "by": who, "note": note,
              "at": datetime.now().isoformat(timespec="seconds")}
    DECISIONS.write_text(json.dumps(d, indent=1))
    new = not AUDIT.exists()
    with AUDIT.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "finding_id", "bridge", "kind", "title", "decision",
                        "engineer", "note", "evidence", "ai_model"])
        w.writerow([d[fid]["at"], fid, f"{finding['bdept']} {finding['bin']}", finding["kind"],
                    finding["title"], decision, who, note,
                    " | ".join(e.get("note") or f"{e['file']} p.{e['page']}" for e in finding["evidence"]),
                    grok.text_model() if grok.available() else "none (rules only)"])


def find_pdf(name):
    for d in REPORT_DIRS.values():
        p = d / name
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def page_png(name, page):
    p = find_pdf(name)
    return fitz.open(p)[page - 1].get_pixmap(dpi=90).tobytes("png") if p else None


def money(x):
    return f"${x:,.0f}" if x is not None else "-"


# ------------------------------------------------------------------ sidebar
findings = load_findings()
decisions = load_decisions()
for f in findings:
    if f["id"] in decisions:
        f["status"] = decisions[f["id"]]["decision"]

with st.sidebar:
    st.title("🌉 BridgeWatch")
    st.caption("Inspection reports → actions, with an engineer signing off on every one.")
    engineer = st.text_input("Signed in as", value=st.session_state.get("eng", "District Bridge Engineer"))
    st.session_state["eng"] = engineer
    st.divider()
    district = st.radio("District", ["All", "District 1 (Western MA)", "District 4/6 (Greater Boston)"])
    tiers = st.multiselect("Priority", [1, 2, 3, 4], default=[1, 2],
                           format_func=lambda t: TIER_LABEL[t])
    kinds = st.multiselect("Type", list(KIND_LABEL), default=list(KIND_LABEL),
                           format_func=KIND_LABEL.get)
    show_done = st.checkbox("Show decided items", value=False)
    st.divider()
    if grok.available():
        st.success(f"Grok connected · {grok.text_model()}")
    else:
        st.warning("Grok offline (no XAI_API_KEY). Rules still run; drafts use templates.")
    st.caption(f"As of {AS_OF:%b %d, %Y} · Hackathon data: PUBLIC + DERIVED + SIMULATED. "
               "Simulated findings are not real bridge conditions.")

bridges = load_bridges()
dist_of = dict(zip(bridges.STRUCTURE_NUMBER_008, bridges.HIGHWAY_DISTRICT_002))


def keep(f):
    if f["tier"] not in tiers or f["kind"] not in kinds:
        return False
    if not show_done and f["status"] != "pending":
        return False
    d = dist_of.get(f["structure_number"])
    if district.startswith("District 1") and d != "01":
        return False
    if district.startswith("District 4") and d == "01":
        return False
    return True


view = [f for f in findings if keep(f)]

# ------------------------------------------------------------------ header
reports = json.loads((OUT / "reports.json").read_text(encoding="utf-8"))
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Reports read", sum(r["source"] in ("current", "prior") for r in reports),
          help="Current + prior-cycle simulated reports, parsed with page citations")
c2.metric("Deficiencies extracted", sum(len(r.get("deficiencies", [])) for r in reports))
c3.metric("🔴 Act now", sum(f["tier"] == 1 and f["status"] == "pending" for f in findings))
c4.metric("Urgent findings never acted on", sum(f["kind"] == "UNADDRESSED" for f in findings))
c5.metric("Decisions logged", len(decisions))

tab_q, tab_map, tab_scan, tab_ask, tab_audit = st.tabs(
    ["Action queue", "Map", "Scanned reports (Grok vision)", "Ask Grok", "Audit log"])

# ------------------------------------------------------------------ queue
with tab_q:
    st.caption(f"{len(view)} items · sorted by priority, then by traffic × detour impact")
    for f in view:
        a = f.get("action") or {}
        head = (f"{TIER_LABEL[f['tier']]} · **{f['bdept']} {f['bin']} {f['town']}** · "
                f"{KIND_LABEL[f['kind']]} · {f['title']}")
        if f["status"] != "pending":
            head += f"  ✅ {f['status']}"
        with st.expander(head, expanded=False):
            left, right = st.columns([3, 2])
            with left:
                st.markdown(f"**What:** {f['detail']}")
                st.markdown(f"**Report:** `{f['report']}` ({f['itype']}, {f['report_date']})  ·  "
                            f"ADT {f['adt'] or '-'} · detour {f['detour_km'] or '-'} km")
                st.markdown("**Evidence**")
                for e in f["evidence"]:
                    st.markdown(f"- 📄 `{e['file']}` page {e['page']}" if "file" in e
                                else f"- 🗂️ `{e['dataset']}`: {e['note']}")
                if a:
                    st.markdown(f"**Proposed action:** {a.get('type')}")
                    crew = a.get("crew")
                    if crew:
                        st.markdown(f"- Crew **{crew['crew']}**, earliest start {crew['earliest_start']}. "
                                    f"{crew['note']}")
                    cost = a.get("cost")
                    if cost:
                        tot = cost.get("total")
                        st.markdown(
                            f"- Cost reference: MassDOT item {cost['item_no']} *{cost['description']}* — "
                            f"low bid {money(cost['low_bid_unit'])}/{cost['unit']} "
                            f"(avg {money(cost['avg_bid_unit'])}, {cost['source_pdf']})"
                            + (f" → est. **{money(tot['low'])}–{money(tot['avg'])}**" if tot else
                               " (quantity units differ; engineer to estimate)"))
                    ec = a.get("emergency_cost")
                    if ec:
                        st.markdown(f"- Interim: item {ec['item_no']} *{ec['description']}* "
                                    f"{money(ec['low_bid_unit'])}/{ec['unit']}")
                b1, b2 = st.columns(2)
                if b1.button("🤖 Grok briefing", key="b" + f["id"]):
                    with st.spinner("Grok is reading the evidence…"):
                        st.session_state["brief" + f["id"]] = grok.brief(f)
                if a.get("critical_deficiency_log") and b2.button("📝 Draft Critical Deficiency log",
                                                                   key="cd" + f["id"]):
                    with st.spinner("Drafting BIH 4.7.1 form…"):
                        st.session_state["cdres" + f["id"]] = grok.critical_deficiency_log(f, engineer)
                if "brief" + f["id"] in st.session_state:
                    st.info(st.session_state["brief" + f["id"]])
                if "cdres" + f["id"] in st.session_state:
                    cd = st.session_state["cdres" + f["id"]]
                    st.markdown("**Critical Deficiency Activity Log — DRAFT, not submitted**")
                    st.json(cd)
                    st.download_button("Download draft (JSON)", json.dumps(cd, indent=1, default=str),
                                       file_name=f"CD_log_{f['bdept']}_{f['bin']}.json",
                                       key="dl" + f["id"])
                st.divider()
                note = st.text_input("Engineer note", key="n" + f["id"])
                d1, d2, d3 = st.columns(3)
                for col, label in ((d1, "Approved"), (d2, "Rejected"), (d3, "Needs field check")):
                    if col.button(label, key=label + f["id"]):
                        record(f["id"], label, engineer, note, f)
                        st.toast(f"{f['id']} {label} by {engineer} — logged")
                        st.rerun()
            with right:
                cites = [e for e in f["evidence"] if "file" in e]
                if cites:
                    labels = [f"{c['file']} p.{c['page']}" for c in cites]
                    pick = labels.index(st.selectbox("Source page", labels, key="s" + f["id"]))
                    img = page_png(cites[pick]["file"], cites[pick]["page"])
                    if img:
                        st.image(img, width="stretch")

# ------------------------------------------------------------------ map
with tab_map:
    worst = {}
    for f in findings:
        if f["status"] == "pending":
            worst[f["structure_number"]] = min(worst.get(f["structure_number"], 9), f["tier"])
    m = bridges.copy()
    m["tier"] = m.STRUCTURE_NUMBER_008.map(worst)
    color = {1: [220, 38, 38], 2: [234, 138, 0], 3: [202, 170, 0], 4: [150, 150, 150]}
    m["color"] = m.tier.map(lambda t: color.get(t, [70, 130, 180]))
    m["size"] = m.tier.map(lambda t: 350 if t == 1 else 220 if t == 2 else 90)
    st.caption("🔴 act now · 🟠 overdue · 🔵 no open flags. All 200 bridges in the dataset.")
    st.map(m, latitude="lat", longitude="lon", color="color", size="size")
    st.dataframe(m[m.tier.notna()][["STRUCTURE_NUMBER_008", "TOWN", "FACILITY_CARRIED_007",
                                     "FEATURES_DESC_006A", "ADT_029", "tier"]].sort_values("tier"),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ scanned
with tab_scan:
    st.markdown("10 reports arrive as noisy scans with **no text layer**. Grok vision reads them; "
                "we score it against the clean twin of the same report.")
    scans = sorted(p.name for p in REPORT_DIRS["scanned"].glob("*.pdf"))
    name = st.selectbox("Scanned report", scans)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.image(page_png(name, 1), caption="Page 1 as received", width="stretch")
    with c2:
        cache = OUT / f"scan_{Path(name).stem}.json"
        if st.button("🤖 Read with Grok vision", disabled=not grok.available()):
            with st.spinner("Grok is reading the scan…"):
                res = grok.read_scanned(find_pdf(name))
                cache.write_text(json.dumps(res, indent=1))
        if cache.exists():
            res = json.loads(cache.read_text())
            twin = next((r for r in reports if r["source"] == "current"
                         and r["file"] == name.replace("_SCANNED", "")), None)
            if twin and "ratings" in res:
                rows, ok, n = [], 0, 0
                for k, v in twin["ratings"].items():
                    got = str((res.get("ratings") or {}).get(k))
                    rows.append({"field": f"Item {k}", "truth": v["value"], "grok": got,
                                 "match": got == v["value"]})
                    ok += got == v["value"]; n += 1
                truth_d = {(d["element"].lower(), d["severity"], d["urgency"]) for d in twin["deficiencies"]}
                got_d = {(str(d.get("element", "")).lower(), d.get("severity"), d.get("urgency"))
                         for d in res.get("deficiencies") or []}
                hit = len(truth_d & got_d)
                st.metric("Ratings correct", f"{ok}/{n}")
                st.metric("Deficiencies matched (element+severity+urgency)", f"{hit}/{len(truth_d)}")
                st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.json(res, expanded=False)
        elif not grok.available():
            st.info("Set XAI_API_KEY to enable vision extraction.")

# ------------------------------------------------------------------ ask
with tab_ask:
    q = st.text_input("Ask about the backlog",
                      placeholder="Which Western MA bridges need the contractor crew before spring?")
    if q:
        with st.spinner("Grok is thinking…"):
            st.markdown(grok.ask(q, findings))

# ------------------------------------------------------------------ audit
with tab_audit:
    if AUDIT.exists():
        log = pd.read_csv(AUDIT)
        st.dataframe(log, hide_index=True, width="stretch")
        st.download_button("Export audit log (CSV)", AUDIT.read_bytes(), file_name="bridgewatch_audit_log.csv")
    else:
        st.caption("No decisions yet. Every approve/reject is recorded here with evidence and the AI model used.")
