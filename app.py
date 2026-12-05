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

import ai
import llm
from config import AS_OF, DATA, OUT, REPORT_DIRS

st.set_page_config(page_title="BridgeWatch", page_icon="🌉", layout="wide")

AUDIT = OUT / "audit_log.csv"
DECISIONS = OUT / "decisions.json"
TIER_LABEL = {1: "🔴 Act now", 2: "🟠 Overdue / review", 3: "🟡 Reconcile", 4: "⚪ Info"}
KIND_LABEL = {"UNADDRESSED": "No matching work order", "NBI_MISMATCH": "Report vs inventory",
              "RAPID_DECLINE": "Rapid decline", "POSTING": "Load posting missing",
              "FREQUENCY": "Inspection interval", "QA_URGENCY": "Report QA",
              "TEXT_VS_RATING": "Words vs rating"}


# ------------------------------------------------------------------ data
def load_findings():  # not cached: checks.py may refresh it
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


def record_draft(finding, text, who):
    """Save the edited draft (status: reviewed) and add an audit row. Nothing is sent."""
    d = OUT / "drafts"
    d.mkdir(exist_ok=True)
    (d / f"{finding['id']}_followup.md").write_text(text, encoding="utf-8")
    new = not AUDIT.exists()
    with AUDIT.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "finding_id", "bridge", "kind", "title", "decision",
                        "engineer", "note", "evidence", "ai_model"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), finding["id"],
                    f"{finding['bdept']} {finding['bin']}", "DRAFT", "Follow-up memo", "Draft reviewed",
                    who, f"saved drafts/{finding['id']}_followup.md ({len(text)} chars)",
                    " | ".join(e.get("note") or f"{e['file']} p.{e['page']}" for e in finding["evidence"] if "file" in e),
                    llm.MODEL if llm.available() else "none (template)"])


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
                    llm.MODEL if llm.available() else "none (rules only)"])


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
    engineer = st.text_input("Signed in as", value=st.session_state.get("eng", "District Bridge Inspection Engineer"))
    st.session_state["eng"] = engineer
    st.divider()
    district = st.radio("District", ["All", "District 1 (Western MA)", "District 4/6 (Greater Boston)"])
    tiers = st.multiselect("Priority", [1, 2, 3, 4], default=[1, 2],
                           format_func=lambda t: TIER_LABEL[t])
    kinds = st.multiselect("Type", list(KIND_LABEL), default=list(KIND_LABEL),
                           format_func=KIND_LABEL.get)
    show_done = st.checkbox("Show decided items", value=False)
    st.divider()
    if llm.available():
        st.success(llm.status())
    else:
        st.warning(f"Offline mode — {llm.status()}. Rules, queue and bridge pages still work; "
                   "drafts use templates.")
    st.markdown("**Source labels**  \n🟦 PUBLIC real published · 🟩 DERIVED built from public · "
                "🟧 SIMULATED synthetic stand-in")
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
c4.metric("Urgent findings, no matching work order", sum(f["kind"] == "UNADDRESSED" for f in findings))
c5.metric("Decisions logged", len(decisions))

tab_q, tab_bridge, tab_ask, tab_map, tab_scan, tab_audit, tab_data = st.tabs(
    ["Action queue", "Bridge detail", "Ask BridgeWatch", "Map", "Scanned reports (AI vision)",
     "Audit log", "Dataset"])

# ------------------------------------------------------------------ dataset browser
with tab_data:
    st.markdown("Browse the hackathon data as provided. **PUBLIC** = real published, "
                "**DERIVED** = built from public sources, **SIMULATED** = synthetic stand-in.")
    kind = st.radio("Show", ["Tables (CSV)", "Report PDFs"], horizontal=True)
    if kind.startswith("Tables"):
        csvs = sorted(p.name for p in DATA.glob("*.csv"))
        fname = st.selectbox("File", csvs)
        df = pd.read_csv(DATA / fname, dtype=str, low_memory=False)
        st.caption(f"{len(df):,} rows × {df.shape[1]} columns")
        q = st.text_input("Filter rows containing (e.g. a bridge number like B-16-061 or B16061)")
        if q:
            df = df[df.apply(lambda r: r.str.contains(q, case=False, na=False, regex=False).any(), axis=1)]
            st.caption(f"{len(df):,} matching rows")
        st.dataframe(df.head(2000), hide_index=True, width="stretch", height=480)
    else:
        folder = st.selectbox("Folder", list(REPORT_DIRS), format_func=lambda k: REPORT_DIRS[k].name)
        pdfs = sorted(p.name for p in REPORT_DIRS[folder].glob("*.pdf"))
        pdf = st.selectbox(f"Report ({len(pdfs)} files)", pdfs)
        doc = fitz.open(REPORT_DIRS[folder] / pdf)
        pg = st.number_input(f"Page (1–{len(doc)})", 1, len(doc), 1)
        st.image(doc[pg - 1].get_pixmap(dpi=100).tobytes("png"), width="stretch")

# ------------------------------------------------------------------ queue
with tab_q:
    st.caption(f"{len(view)} items · sorted by priority, then by traffic × detour impact")
    for f in view:
        a = f.get("action") or {}
        head = (f"{TIER_LABEL[f['tier']]} · **{f['bdept']} {f['bin']} {f['town']}** · "
                f"{KIND_LABEL[f['kind']]} · {f['title']} · 🟧 {f.get('owner', '')}")
        if f["status"] != "pending":
            head += f"  ✅ {f['status']}"
        with st.expander(head, expanded=False):
            left, right = st.columns([3, 2])
            with left:
                st.markdown(f"**What:** {f['detail']}")
                st.caption("🟧 SIMULATED report (bridge identity and NBI ratings are real) · "
                           f"Owner: {f.get('owner', '-')} (NBI Item 22)")
                st.markdown(f"**Report:** `{f['report']}` ({f['itype']}, {f['report_date']})  ·  "
                            f"ADT {f['adt'] or '-'} · detour {f['detour_km'] or '-'} km")
                st.markdown("**Evidence**")
                for e in f["evidence"]:
                    st.markdown(f"- 📄 `{e['file']}` page {e['page']}" if "file" in e
                                else f"- 📘 **{e['rule']}**: {e['note']}" if "rule" in e
                                else f"- 🗂️ `{e['dataset']}`: {e['note']}")
                if a:
                    st.markdown(f"**Proposed action:** {a.get('type')}")
                    crew = a.get("crew")
                    if crew:
                        st.markdown(f"- Possible crew **{crew['crew']}** · 🟧 SIMULATED crew calendar. "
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
                b1, b2, b3 = st.columns(3)
                if b1.button("🤖 AI briefing", key="b" + f["id"]):
                    with st.spinner("Reading the evidence…"):
                        st.session_state["brief" + f["id"]] = ai.brief(f)
                if a.get("critical_deficiency_log") and b2.button("📝 Critical Deficiency form",
                                                                   key="cd" + f["id"]):
                    with st.spinner("Drafting BIH 4.7 form…"):
                        st.session_state["cdres" + f["id"]] = ai.critical_deficiency_log(f, engineer)
                if f["kind"] == "UNADDRESSED" and f["tier"] == 1 and b3.button("✉️ Follow-up memo",
                                                                                key="fm" + f["id"]):
                    with st.spinner("Drafting BIH 4.7.3 follow-up…"):
                        st.session_state["memo" + f["id"]] = ai.followup_memo(f, engineer)
                if "memo" + f["id"] in st.session_state:
                    memo = st.text_area("Follow-up memo — DRAFT, edit before sending",
                                        st.session_state["memo" + f["id"]], height=320, key="mt" + f["id"])
                    st.download_button("Export memo (.md)", memo,
                                       file_name=f"followup_{f['bdept']}_{f['bin']}.md", key="dm" + f["id"])
                    if st.button("✅ Mark draft reviewed", key="rv" + f["id"]):
                        record_draft(f, memo, engineer)
                        st.toast(f"Draft for {f['id']} marked reviewed by {engineer} — saved and logged")
                    dpath = OUT / "drafts" / f"{f['id']}_followup.md"
                    if dpath.exists():
                        st.caption(f"Reviewed draft saved: `{dpath.name}` (status: reviewed, not sent)")
                if "brief" + f["id"] in st.session_state:
                    st.info(st.session_state["brief" + f["id"]])
                if "cdres" + f["id"] in st.session_state:
                    cd = st.session_state["cdres" + f["id"]]
                    st.markdown("**Critical Deficiency Activity Log / Verification Form — DRAFT, not submitted**")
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

# ------------------------------------------------------------------ bridge detail
with tab_bridge:
    import sqlite3

    import tools as T
    flagged = sorted({f["structure_number"] for f in findings},
                     key=lambda s: min(f["tier"] for f in findings if f["structure_number"] == s))
    allb = flagged + [s for s in bridges.STRUCTURE_NUMBER_008 if s not in set(flagged)]
    lab = dict(zip(bridges.STRUCTURE_NUMBER_008,
                   bridges.STRUCTURE_NUMBER_008.str[0] + "-" + bridges.STRUCTURE_NUMBER_008.str[1:3] + "-"
                   + bridges.STRUCTURE_NUMBER_008.str[3:6] + " " + bridges.STRUCTURE_NUMBER_008.str[6:9]
                   + " · " + bridges.TOWN + " · " + bridges.FACILITY_CARRIED_007.str.strip()))
    sn = st.selectbox("Bridge (flagged bridges first)", allb, format_func=lambda s: lab.get(s, s))
    b = bridges[bridges.STRUCTURE_NUMBER_008 == sn].iloc[0]
    st.subheader(lab[sn])
    st.caption(f"Crosses {b.FEATURES_DESC_006A.strip()} · built {b.YEAR_BUILT_027} · ADT {b.ADT_029} · "
               f"detour {b.DETOUR_KILOS_019} km · owner code {b.OWNER_022} · 🟩 DERIVED (NBI 2025)")
    m1, m2, m3, m4, m5 = st.columns(5)
    for col, (lbl, c) in zip((m1, m2, m3, m4, m5), [("Deck", "DECK_COND_058"), ("Superstructure", "SUPERSTRUCTURE_COND_059"),
                                                   ("Substructure", "SUBSTRUCTURE_COND_060"), ("Channel", "CHANNEL_COND_061"),
                                                   ("Culvert", "CULVERT_COND_062")]):
        col.metric(lbl, b[c])
    st.caption("↑ NBI 2025 inventory values (🟩 DERIVED) — not taken from an inspection report.")
    ev = T.get_report_evidence(sn)
    if ev["status"] == "found":
        st.markdown("**Ratings as printed in the inspection report(s)** — separate source from NBI")
        rows = []
        for r in ev["reports"]:
            tag = "🟦 PUBLIC" if r["label"] == "PUBLIC" else "🟧 SIMULATED"
            for g in r["ratings"]:
                rows.append({"report": r["file"], "label": tag, "date": r["date"], "item": g["item"],
                             "component": g["component"], "value as printed": g["value"], "page": g["page"],
                             "evidence": g["evidence"]})
            if not r["ratings"]:
                rows.append({"report": r["file"], "label": tag, "date": r["date"],
                             "evidence": r.get("ratings_status", "")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("No inspection report on file for this bridge; only NBI values are available.")
    hist = pd.DataFrame(T.get_bridge_history(sn))
    if not hist.empty:
        h = hist.set_index(hist.year.astype(int))[["deck", "super", "sub", "channel", "culvert"]]
        h = h.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        st.markdown("**Condition rating history** (0–9, 4 = poor) · 🟩 DERIVED")
        st.line_chart(h, height=220)
    fl = [f for f in findings if f["structure_number"] == sn]
    st.markdown(f"**Flags from inspection reports ({len(fl)})** · 🟧 SIMULATED reports")
    for f in fl:
        ev = next((e for e in f["evidence"] if "file" in e), {})
        st.markdown(f"- {TIER_LABEL[f['tier']]} [{f['id']}] {f['title']} — 📄 `{ev.get('file')}` p.{ev.get('page')}")
    dbp = OUT / "bridgewatch.sqlite"
    if dbp.exists():
        con = sqlite3.connect(dbp)
        rc = pd.read_sql("SELECT report, item, recorded, implied, reasoning, quote FROM rating_checks", con)
        rc = rc[rc.report.str.startswith(lab[sn][:8])]
        if not rc.empty:
            st.markdown("**Report words vs report rating** (AI cross-check; flags only, never changes a rating)")
            rc["gap"] = (rc.implied - pd.to_numeric(rc.recorded, errors="coerce")).abs()
            st.dataframe(rc, hide_index=True, width="stretch")
        key6 = sn[:6]
        pf = pd.read_sql("SELECT report, page, data, quote_score FROM llm_findings WHERE verified=1", con)
        pf = pf[pf.report.str.upper().str.replace("-", "").str.contains(key6)]
        if not pf.empty:
            st.markdown(f"**Findings extracted from the real report ({len(pf)})** · 🟦 PUBLIC · quotes verified on the page")
            for r in pf.itertuples():
                d = json.loads(r.data)
                st.markdown(f"- **{d['component']}** {d.get('element') or ''}: {d['observed_condition']}  \n"
                            f"  > “{d['evidence_quote']}” — `{r.report}` p.{r.page}")
    wo = pd.DataFrame(T.get_work_orders(sn, limit=50))
    st.markdown(f"**Work orders ({len(wo)})** · 🟧 SIMULATED")
    if not wo.empty:
        st.dataframe(wo.drop(columns=["bridge_id", "label"]), hide_index=True, width="stretch", height=250)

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
    st.markdown("10 reports arrive as noisy scans with **no text layer**. the vision model reads them; "
                "we score it against the clean twin of the same report.")
    scans = sorted(p.name for p in REPORT_DIRS["scanned"].glob("*.pdf"))
    name = st.selectbox("Scanned report", scans)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.image(page_png(name, 1), caption="Page 1 as received", width="stretch")
    with c2:
        cache = OUT / f"scan_{Path(name).stem}.json"
        if st.button("🤖 Read with AI vision", disabled=not llm.available()):
            with st.spinner("Reading the scan…"):
                res = ai.read_scanned(find_pdf(name))
                cache.write_text(json.dumps(res, indent=1))
        if cache.exists():
            res = json.loads(cache.read_text())
            twin = next((r for r in reports if r["source"] == "current"
                         and r["file"] == name.replace("_SCANNED", "")), None)
            if twin and "ratings" in res:
                rows, ok, n = [], 0, 0
                for k, v in twin["ratings"].items():
                    got = str((res.get("ratings") or {}).get(k))
                    rows.append({"field": f"Item {k}", "truth": v["value"], "model": got,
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
        elif not llm.available():
            st.info("Offline mode: connect a vision-capable model to read scans.")

# ------------------------------------------------------------------ ask
with tab_ask:
    st.markdown("Ask in plain English. The agent calls tools on the data; every step is shown, "
                "and only ids a tool returned can be cited.")
    examples = ["Which Western Mass bridges have findings with no matching work order?",
                "What work was done on B-16-061 after its 2024 inspection?",
                "Which crew could do structural steel repair in Western Mass?"]
    ec = st.columns(len(examples))
    for i, ex in enumerate(examples):
        if ec[i].button(ex, key=f"ex{i}"):
            st.session_state["q"] = ex
    q = st.text_input("Question", key="q")
    if q and llm.available():
        with st.spinner("Agent working…"):
            res = ai.ask(q)
        for k, stp in enumerate(res["steps"], 1):
            args = ", ".join(f"{a}={v!r}" for a, v in stp["args"].items())
            with st.expander(f"Step {k}: called {stp['tool']}({args}) → {stp['n_rows']} rows"):
                st.json(stp["result"], expanded=False)
        st.markdown(res["answer"])
        if res["dropped"]:
            st.warning(f"Removed {len(res['dropped'])} id(s) the tools never returned: {res['dropped']}")
        byid = {f["id"]: f for f in findings}
        for cid in res["cited"]:
            if cid in byid:
                f = byid[cid]
                ev = next((e for e in f["evidence"] if "file" in e), {})
                st.info(f"**[{cid}] {f['bdept']} {f['town']}** — {f['title']}  \n"
                        f"📄 `{ev.get('file')}` p.{ev.get('page')} · 🟧 SIMULATED report")
    elif q:
        st.warning("Offline mode: the agent needs a model. The queue and bridge pages still work.")

# ------------------------------------------------------------------ audit
with tab_audit:
    if AUDIT.exists():
        log = pd.read_csv(AUDIT)
        st.dataframe(log, hide_index=True, width="stretch")
        st.download_button("Export audit log (CSV)", AUDIT.read_bytes(), file_name="bridgewatch_audit_log.csv")
    else:
        st.caption("No decisions yet. Every approve/reject is recorded here with evidence and the AI model used.")

st.divider()
st.caption("Draft for human review. Not an engineering determination. · Hackathon exercise on public and "
           "simulated data; simulated findings are not real bridge conditions.")
