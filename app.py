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
import review_store as RS
from config import AS_OF, DATA, OUT, REPORT_DIRS

st.set_page_config(page_title="BridgeWatch", page_icon="🌉", layout="wide")

# Floating BridgeWatch chat: pins the keyed launcher/panel containers to the bottom-right.
# Injected here (top of script) so it is present on the very first render.
_dark = (getattr(st.context.theme, "type", None) or "dark") != "light"
_PANEL = ("#1e1f24", "#e6e6e6", "#3a3d44") if _dark else ("#ffffff", "#1f2328", "#d0d7de")
st.markdown("""<style>
.st-key-bw_fab {position: fixed; right: 22px; bottom: 22px; z-index: 999990; width: auto !important;}
.st-key-bw_fab button {border-radius: 999px; padding: 0.45rem 0.95rem; box-shadow: 0 3px 12px rgba(0,0,0,.25);
  background: #1f3b5a; color: #fff; border: 0;}
.st-key-bw_chat {position: fixed; right: 16px; bottom: 16px; z-index: 999991;
  width: min(410px, calc(100vw - 32px)) !important; max-height: min(78vh, 680px); overflow-y: auto;
  background: PANEL_BG; color: PANEL_FG; border: 1px solid PANEL_BORDER; border-radius: 14px;
  box-shadow: 0 8px 28px rgba(0,0,0,.28); padding: 10px 12px 12px 12px;}
.st-key-bw_chat_conv {max-height: 300px; overflow-y: auto;}
/* keep page content (PDF previews, tables, map) out from under the launcher / panel */
.block-container {padding-bottom: 96px;}
@media (min-width: 900px) { body:has(.st-key-bw_chat) .block-container {padding-right: 440px;} }
@media (max-width: 640px) {
  .st-key-bw_chat {left: 8px; right: 8px; bottom: 8px; width: auto !important; max-height: 72vh;}
  .st-key-bw_fab {right: 12px; bottom: 12px;}
  .st-key-bw_chat_conv {max-height: 26vh;}
}
</style>""".replace("PANEL_BG", _PANEL[0]).replace("PANEL_FG", _PANEL[1]).replace("PANEL_BORDER", _PANEL[2]),
            unsafe_allow_html=True)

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


def load_bridges():
    import data_store as DS
    return _load_bridges(DS.version())


@st.cache_data
def _load_bridges(ver):  # no leading underscore: st.cache_data must hash the version
    import data_store as DS
    b = DS.table("bridges").copy()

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
    RS.append_audit({"timestamp": RS.now(), "finding_id": finding["id"],
                     "bridge": f"{finding['bdept']} {finding['bin']}", "kind": "DRAFT",
                     "title": "Follow-up memo", "decision": "Draft reviewed", "engineer": who,
                     "note": f"saved drafts/{finding['id']}_followup.md ({len(text)} chars)",
                     "evidence": " | ".join(f"{e['file']} p.{e['page']}" for e in finding["evidence"] if "file" in e),
                     "ai_model": llm.MODEL if llm.available() else "none (template)"})


def record(fid, decision, who, note, finding):
    d = load_decisions()
    d[fid] = {"decision": decision, "by": who, "note": note, "at": RS.now()}
    DECISIONS.write_text(json.dumps(d, indent=1))
    RS.append_audit({"timestamp": d[fid]["at"], "finding_id": fid,
                     "bridge": f"{finding['bdept']} {finding['bin']}", "kind": finding["kind"],
                     "title": finding["title"], "decision": decision, "engineer": who, "note": note,
                     "evidence": " | ".join(e.get("note") or f"{e['file']} p.{e['page']}" for e in finding["evidence"]),
                     "ai_model": llm.MODEL if llm.available() else "none (rules only)"})


def _open_evidence(sel, bridge_sn):
    """Open a citation in the existing Bridge detail evidence preview."""
    st.session_state["bridge_sel"] = bridge_sn
    st.session_state["ev_sn"] = bridge_sn
    st.session_state["ev_sel"] = sel
    st.session_state["main_tab"] = "Bridge"


def render_cited(res, key_prefix, with_links=False):
    """Citation cards for an agent answer. Shared by the Ask tab (with_links=False, unchanged
    output) and the floating chat (with_links=True adds 'Open evidence' buttons)."""
    import re as _re

    import report_index as _RI
    byid = {f["id"]: f for f in findings}
    for cid in res["cited"]:
        if cid in byid:
            f = byid[cid]
            ev = next((e for e in f["evidence"] if "file" in e), {})
            st.info(f"**[{cid}] {f['bdept']} {f['town']}** — {f['title']}  \n"
                    f"📄 `{ev.get('file')}` p.{ev.get('page')} · 🟧 SIMULATED report")
            if with_links and ev:
                m = _re.search(r"“(.+?)”", f["detail"])
                q = m.group(1) if m and (ev.get("role") or "").startswith("finding") else ""
                st.button("📄 Open evidence", key=f"{key_prefix}_ev_{cid}", on_click=_open_evidence,
                          args=({"kind": "quote" if q else "page", "file": ev["file"], "page": ev["page"],
                                 "label": (ev.get("label") or "SIMULATED report").split()[0], "quote": q},
                                f["structure_number"]))
        elif with_links and cid.startswith("WO-"):
            st.caption(f"[{cid}] 🟧 SIMULATED work order (synthetic record)")
        elif with_links and cid.startswith("P:"):
            _, file, page, _idx = cid.split(":")
            row = next((r for r in _RI.index() if r["file"] == file), {})
            st.info(f"**[{cid}]** 📄 `{file}` p.{page} · 🟦 PUBLIC report")
            if row.get("structure_number"):
                st.button("📄 Open evidence", key=f"{key_prefix}_ev_{cid}", on_click=_open_evidence,
                          args=({"kind": "page", "file": file, "page": int(page), "label": "PUBLIC"},
                                row["structure_number"]))
    if with_links:
        for i, pc in enumerate(dict.fromkeys(res.get("page_cites", []))):
            file, page = pc.rsplit(" p.", 1)
            row = next((r for r in _RI.index() if r["file"].lower() == file.lower()), None)
            if not row:
                continue
            chip = "🟦 PUBLIC" if row["label"] == "PUBLIC" else "🟧 SIMULATED"
            c1, c2 = st.columns([3, 2])
            c1.caption(f"📄 `{row['file']}` p.{page} · {chip} report")
            if row.get("structure_number"):
                c2.button("Open page", key=f"{key_prefix}_pc{i}", on_click=_open_evidence,
                          args=({"kind": "page", "file": row["file"], "page": int(page), "label": row["label"]},
                                row["structure_number"]))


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
    engineer = st.text_input("Signed in as", value=st.session_state.get("eng", "District Bridge Inspection Engineer"))
    st.session_state["eng"] = engineer
    st.caption(("🟢 AI: " if llm.available() else "⚪ AI offline: ") + llm.status())
    st.caption("🟦 PUBLIC real · 🟩 DERIVED from public · 🟧 SIMULATED synthetic  \n"
               f"Data as of {AS_OF:%b %d, %Y}. Simulated findings are not real bridge conditions.")

bridges = load_bridges()
dist_of = dict(zip(bridges.STRUCTURE_NUMBER_008, bridges.HIGHWAY_DISTRICT_002))


def keep(f):
    tiers = st.session_state.get("flt_tiers", [1, 2])
    kinds = st.session_state.get("flt_kinds", list(KIND_LABEL))
    district = st.session_state.get("flt_district", "All")
    if f["tier"] not in tiers or f["kind"] not in kinds:
        return False
    if not st.session_state.get("flt_done", False) and f["status"] != "pending":
        return False
    d = dist_of.get(f["structure_number"])
    if district.startswith("District 1") and d != "01":
        return False
    if district.startswith("District 4") and d == "01":
        return False
    return True


# ------------------------------------------------------------------ header
reports = json.loads((OUT / "reports.json").read_text(encoding="utf-8"))
pending = [f for f in findings if f["status"] == "pending"]
c1, c2, c3 = st.columns(3)
c1.metric("🔴 Act now", sum(f["tier"] == 1 for f in pending))
c2.metric("🟠 Need review", sum(f["tier"] == 2 for f in pending))
c3.metric("Bridges flagged", len({f["structure_number"] for f in pending}))

tab_q, tab_bridge, tab_ask, tab_data = st.tabs(["Queue", "Bridge", "Ask", "Data"], key="main_tab", on_change="rerun")

# ------------------------------------------------------------------ dataset browser
with tab_data:
    import data_store as DS
    st.markdown("Browse or correct the hackathon data. **PUBLIC** = real published, "
                "**DERIVED** = built from public sources, **SIMULATED** = synthetic stand-in.")
    kind = st.radio("Show", ["Tables (as provided)", "Edit data (corrections)", "Report PDFs", "Map",
                             "Scanned reports", "Audit log"], horizontal=True, key="data_mode")
    data_mode = kind
    if kind.startswith("Tables"):
        csvs = sorted(p.name for p in DATA.glob("*.csv"))
        fname = st.selectbox("File", csvs)
        df = pd.read_csv(DATA / fname, dtype=str, low_memory=False)
        st.caption(f"{len(df):,} rows × {df.shape[1]} columns · the provided file, without corrections")
        q = st.text_input("Filter rows containing (e.g. a bridge number like B-16-061 or B16061)")
        if q:
            df = df[df.apply(lambda r: r.str.contains(q, case=False, na=False, regex=False).any(), axis=1)]
            st.caption(f"{len(df):,} matching rows")
        st.dataframe(df.head(2000), hide_index=True, width="stretch", height=480)
    elif kind.startswith("Edit"):
        st.info("Any value in these tables can be corrected. The provided dataset files are never modified: "
                "each change is saved as a correction (original value kept, who / when / why recorded, "
                "audit-logged, revertible) and applied immediately everywhere — queue flags are recomputed, "
                "and the Bridge page, the Bridge Brief and the chatbot use the corrected value, marked as edited. "
                "Report PDFs and the values printed in them are evidence and are not editable.")
        tname = st.selectbox("Table", list(DS.TABLES), format_func=lambda k: f"{DS.TABLES[k]['title']} · "
                             f"{DS.TABLES[k]['label']}", key="edit_table")
        spec = DS.TABLES[tname]
        cur = DS.table(tname)
        flt = st.text_input("Find rows (text in any column, e.g. A13001 or WO-B-002515)", key=f"edit_q_{tname}")
        view_df = cur[cur.apply(lambda r: r.str.contains(flt, case=False, regex=False).any(), axis=1)] if flt else cur
        if len(view_df) > 300:
            st.caption(f"{len(view_df):,} rows match — showing the first 300; narrow the search to edit others.")
        view_df = view_df.head(300).reset_index(drop=True)
        st.caption(f"Key column(s) {spec['key']} identify the record and can't be edited."
                   + (" Add a row at the bottom of the grid to record a new work order." if spec["add_rows"] else ""))
        edited = st.data_editor(view_df, key=f"editor_{tname}_{flt}", hide_index=True, width="stretch", height=380,
                                disabled=spec["key"] if not spec["add_rows"] else False,
                                num_rows="dynamic" if spec["add_rows"] else "fixed")
        keys = spec["key"]
        kf = lambda r: tuple(str(r[k]) for k in keys)                                     # noqa: E731
        before = {kf(r): r for _, r in view_df.iterrows()}
        changes, removed = [], []
        for _, r in edited.fillna("").astype(str).iterrows():
            k = kf(r)
            if k in before:
                for c in view_df.columns:
                    if c not in keys and str(r[c]) != str(before[k][c]):
                        changes.append({"key": list(k), "col": c, "new": r[c]})
            elif any(str(v).strip() for v in r.values):
                changes.append({"add": r.to_dict()})
        after_keys = {kf(r) for _, r in edited.fillna("").astype(str).iterrows()}
        removed = [k for k in before if k not in after_keys]
        if removed:
            st.warning("Deleting rows isn't supported (records are kept for the audit trail). Change a field "
                       "such as STATUS instead. Removed rows will be ignored.")
        reason = st.text_input("Reason for these changes (required)", key=f"edit_reason_{tname}")
        st.caption(f"{len(changes)} pending change(s) · will be saved as **{engineer}**")
        if st.button("💾 Save changes", key=f"edit_save_{tname}", disabled=not changes or not reason.strip()):
            try:
                ids = DS.save(tname, changes, engineer, reason)
                st.session_state["edit_msg"] = (f"Saved {len(ids)} change(s) to {spec['title']} — flags recomputed; "
                                                "all views now use the corrected data.")
                st.session_state.pop(f"editor_{tname}_{flt}", None)
                st.rerun()
            except ValueError as e:
                st.error(f"Not saved: {e}")
        if st.session_state.get("edit_msg"):
            st.success(st.session_state.pop("edit_msg"))
        st.markdown("**Corrections log** (newest first; originals kept)")
        hist = DS.history()
        if hist.empty:
            st.caption("No corrections yet.")
        else:
            st.dataframe(hist[["id", "at", "who", "tbl", "row_key", "col", "source_value", "previous_value",
                               "new_value", "reason", "active", "reverted_at", "reverted_by", "revert_reason"]],
                         hide_index=True, width="stretch", height=240)
            act = hist[hist.active == 1]
            if not act.empty:
                r1, r2, r3 = st.columns([2, 4, 1], vertical_alignment="bottom")
                cid = r1.selectbox("Revert correction #", act.id.tolist(), key="rev_id")
                rr = r2.text_input("Reason for revert (required)", key="rev_reason")
                if r3.button("↩ Revert", key="rev_btn", disabled=not rr.strip()):
                    try:
                        DS.revert(int(cid), engineer, rr)
                        st.session_state["edit_msg"] = f"Correction #{cid} reverted — all views updated."
                        st.rerun()
                    except ValueError as e:
                        st.error(f"Not reverted: {e}")
    elif kind == "Report PDFs":
        folder = st.selectbox("Folder", list(REPORT_DIRS), format_func=lambda k: REPORT_DIRS[k].name)
        pdfs = sorted(p.name for p in REPORT_DIRS[folder].glob("*.pdf"))
        pdf = st.selectbox(f"Report ({len(pdfs)} files)", pdfs)
        doc = fitz.open(REPORT_DIRS[folder] / pdf)
        pg = st.number_input(f"Page (1–{len(doc)})", 1, len(doc), 1)
        st.image(doc[pg - 1].get_pixmap(dpi=100).tobytes("png"), width="stretch")

# ------------------------------------------------------------------ queue
TIER_DOT = {1: "🔴", 2: "🟠", 3: "🟡", 4: "⚪"}


def short_title(f):
    """One-line queue label; the full wording is shown when the item is opened."""
    if f["kind"] == "UNADDRESSED":
        el = ((f.get("action") or {}).get("element") or "finding").lower()
        days = (AS_OF - datetime.fromisoformat(f["report_date"]).date()).days
        return f"{el}: no matching work order · {days} days"
    t = f["title"]
    return t if len(t) <= 80 else t[:77] + "…"
with tab_q:
    with st.expander("Filters"):
        f1, f2 = st.columns(2)
        f1.radio("District", ["All", "District 1 (Western MA)", "District 4/6 (Greater Boston)"], key="flt_district")
        f1.checkbox("Show decided items", key="flt_done")
        f2.multiselect("Priority", [1, 2, 3, 4], default=[1, 2], format_func=lambda t: TIER_LABEL[t], key="flt_tiers")
        f2.multiselect("Type", list(KIND_LABEL), default=list(KIND_LABEL), format_func=KIND_LABEL.get,
                       key="flt_kinds")
    view = [f for f in findings if keep(f)]
    st.caption(f"{len(view)} items · most urgent and highest-traffic first · click one to open it")
    for f in view:
        a = f.get("action") or {}
        head = f"{TIER_DOT[f['tier']]} **{f['bdept']} {f['bin']} {f['town']}** — {short_title(f)}"
        if f["status"] != "pending":
            head += f"  ✅ {f['status']}"
        with st.expander(head, expanded=False):
            st.markdown(f"**{f['title']}**  \n{f['detail']}")
            st.caption(f"{KIND_LABEL[f['kind']]} · `{f['report']}` ({f['itype']}, {f['report_date']}) · "
                       f"🟧 SIMULATED report · owner {f.get('owner', '-')}")
            ev0 = next((e for e in f["evidence"] if "file" in e), None)
            o1, o2, o3 = st.columns([1, 1, 1])
            if ev0:
                o1.button("📄 Open in Bridge", key="open" + f["id"], on_click=_open_evidence,
                          args=({"kind": "page", "file": ev0["file"], "page": ev0["page"],
                                 "label": (ev0.get("label") or "SIMULATED report").split()[0]},
                                f["structure_number"]))
            with o2.popover("Details", width="stretch"):
                st.markdown("**Evidence**")
                for e in f["evidence"]:
                    tag = f" · _{e['label']}_" if e.get("label") else ""
                    st.markdown(f"- 📄 `{e['file']}` p.{e['page']}{tag}" + (f" — {e['role']}" if e.get("role") else "")
                                if "file" in e
                                else f"- 📘 **{e['rule']}**{tag}: {e['note']}" if "rule" in e
                                else f"- 🗂️ `{e['dataset']}`{tag}: {e['note']}")
                if a:
                    st.markdown(f"**Proposed next step:** {a.get('type')}")
                    crew = a.get("crew")
                    if crew:
                        st.markdown(f"- Possible crew **{crew['crew']}** · 🟧 SIMULATED crew calendar. {crew['note']}")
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
            with o3.popover("Drafts", width="stretch"):
                if st.button("🤖 AI briefing", key="b" + f["id"]):
                    with st.spinner("Reading the evidence…"):
                        st.session_state["brief" + f["id"]] = ai.brief(f)
                if a.get("critical_deficiency_log") and st.button("📝 Critical Deficiency form", key="cd" + f["id"]):
                    with st.spinner("Drafting BIH 4.7 form…"):
                        st.session_state["cdres" + f["id"]] = ai.critical_deficiency_log(f, engineer)
                if f["kind"] == "UNADDRESSED" and f["tier"] == 1 and st.button("✉️ Follow-up memo", key="fm" + f["id"]):
                    with st.spinner("Drafting BIH 4.7.3 follow-up…"):
                        st.session_state["memo" + f["id"]] = ai.followup_memo(f, engineer)
            if "memo" + f["id"] in st.session_state:
                memo = st.text_area("Follow-up memo — DRAFT, edit before sending",
                                    st.session_state["memo" + f["id"]], height=280, key="mt" + f["id"])
                m1, m2 = st.columns(2)
                m1.download_button("Export memo (.md)", memo,
                                   file_name=f"followup_{f['bdept']}_{f['bin']}.md", key="dm" + f["id"])
                if m2.button("✅ Mark draft reviewed", key="rv" + f["id"]):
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
                st.json(cd, expanded=False)
                st.download_button("Download draft (JSON)", json.dumps(cd, indent=1, default=str),
                                   file_name=f"CD_log_{f['bdept']}_{f['bin']}.json", key="dl" + f["id"])
            n1, n2, n3, n4 = st.columns([3, 1, 1, 1], vertical_alignment="bottom")
            note = n1.text_input("Note (optional)", key="n" + f["id"])
            for col, label in ((n2, "Approved"), (n3, "Rejected"), (n4, "Needs field check")):
                if col.button(label, key=label + f["id"]):
                    record(f["id"], label, engineer, note, f)
                    st.toast(f"{f['id']} {label} by {engineer} — logged")
                    st.rerun()

# ------------------------------------------------------------------ bridge detail
LABEL_CHIP = {"PUBLIC": "🟦 PUBLIC", "SIMULATED": "🟧 SIMULATED", "DERIVED": "🟩 DERIVED"}
NBI_COL = {"58": "DECK_COND_058", "59": "SUPERSTRUCTURE_COND_059", "60": "SUBSTRUCTURE_COND_060",
           "61": "CHANNEL_COND_061", "62": "CULVERT_COND_062"}


def show_evidence(sel):
    """Right-hand evidence panel. PDF citations open the cited page with a verified
    highlight; NBI citations show the database record and are never shown as a PDF."""
    import evidence as E
    if sel is None:
        st.info("Click a 📄 report citation or 🗂 NBI value on the left to preview its evidence here.")
        return
    if sel["kind"] == "nbi":
        st.markdown(f"#### 🗂 NBI record · {LABEL_CHIP['DERIVED']}")
        st.warning("Derived NBI inventory record (database row). This is **not** an inspection report "
                   "and has no PDF page.")
        rec = E.nbi_record(sel["sn"])
        if sel.get("item"):
            st.markdown(f"Item {sel['item']}: **{sel.get('value')}** — field `{NBI_COL[sel['item']]}` "
                        f"in `DERIVED_bridges.csv` (NBI 2025)")
        if rec["table_row"]:
            st.dataframe(pd.DataFrame(rec["table_row"]["fields"].items(), columns=["field", "value"]),
                         hide_index=True, width="stretch")
        if rec["history_row"]:
            st.caption(f"`DERIVED_rating_history.csv`, NBI_YEAR {rec['history_row']['NBI_YEAR']}, joined on "
                       "CURRENT_STRUCTURE_NUMBER_008:")
            st.dataframe(pd.DataFrame(rec["history_row"]["fields"].items(), columns=["field", "value"]),
                         hide_index=True, width="stretch")
        return
    st.markdown(f"#### 📄 `{sel['file']}`")
    st.markdown(f"Page **{sel['page']}** · {LABEL_CHIP[sel['label']]}"
                + (f" · Item {sel['item']} = **{sel['value']}** as printed" if sel["kind"] == "rating" else ""))
    if sel["kind"] == "rating":
        loc = E.locate_rating(sel["file"], sel["item"], sel["page"], sel["value"])
        rects = [loc["rect"]] if loc["ok"] else []
    elif sel.get("quote"):
        loc = E.locate_quote(sel["file"], sel["page"], sel["quote"])
        rects = loc["rects"] if loc["ok"] else []
        st.markdown(f"> “{sel['quote']}”")
    else:
        loc = {"ok": False, "reason": "this citation points to a page, not to a specific value or quote"}
        rects = []
    if loc["ok"]:
        st.success(f"Highlighted: {loc['method']}. Text inside the box re-read and matches the citation.")
    else:
        st.warning(f"Showing page {sel['page']} without a highlight — {loc.get('reason')}.")
    try:
        st.image(E.render(sel["file"], sel["page"], rects), width="stretch")
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not render page {sel['page']}: {e}")
    st.caption("Rendered in memory from the original PDF; the file is not modified. "
               "Draft for human review. Not an engineering determination.")


with tab_bridge:
    import sqlite3

    import report_index as RI
    import tools as T
    flagged = sorted({f["structure_number"] for f in findings},
                     key=lambda s: min(f["tier"] for f in findings if f["structure_number"] == s))
    allb = flagged + [s for s in bridges.STRUCTURE_NUMBER_008 if s not in set(flagged)]
    lab = dict(zip(bridges.STRUCTURE_NUMBER_008,
                   bridges.STRUCTURE_NUMBER_008.str[0] + "-" + bridges.STRUCTURE_NUMBER_008.str[1:3] + "-"
                   + bridges.STRUCTURE_NUMBER_008.str[3:6] + " " + bridges.STRUCTURE_NUMBER_008.str[6:9]
                   + " · " + bridges.TOWN + " · " + bridges.FACILITY_CARRIED_007.str.strip()))
    sn = st.selectbox("Bridge (flagged bridges first)", allb, format_func=lambda s: lab.get(s, s),
                      key="bridge_sel")
    if st.session_state.get("ev_sn") != sn:          # new bridge: clear the evidence panel
        st.session_state["ev_sn"], st.session_state["ev_sel"] = sn, None
    b = bridges[bridges.STRUCTURE_NUMBER_008 == sn].iloc[0]
    st.subheader(lab[sn])
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.caption(f"Crosses {b.FEATURES_DESC_006A.strip()} · built {b.YEAR_BUILT_027} · ADT {b.ADT_029} · "
                   f"detour {b.DETOUR_KILOS_019} km · owner code {b.OWNER_022} · 🟩 DERIVED (NBI 2025)")
        import data_store as _DS
        _bridge_edits = _DS.edits_for("bridges", [sn])
        _bridge_corr = _DS.corrections_for_bridge(sn)
        m1, m2, m3, m4, m5 = st.columns(5)
        for col, (lbl, c) in zip((m1, m2, m3, m4, m5), [("Deck", "DECK_COND_058"), ("Superstructure", "SUPERSTRUCTURE_COND_059"),
                                                       ("Substructure", "SUBSTRUCTURE_COND_060"), ("Channel", "CHANNEL_COND_061"),
                                                       ("Culvert", "CULVERT_COND_062")]):
            e = _bridge_edits.get(c)
            col.metric(lbl + (" ✏️" if e else ""), b[c],
                       help=(f"Corrected by {e['who']} at {e['at']}: source value {e['source_value']!r} -> "
                             f"{e['new_value']!r}. Reason: {e['reason']}") if e else None)
        st.caption("↑ NBI 2025 inventory values (🟩 DERIVED) — not taken from an inspection report."
                   + (f" ✏️ = corrected in this app ({len(_bridge_corr)} correction(s) apply to this bridge; "
                      "originals kept — see Dataset → Edit data)." if _bridge_corr else ""))

        # ---- reconciliation: report (as printed) vs NBI, side by side, each clickable
        ev = T.get_report_evidence(sn)
        st.markdown("**Reconciliation — report as printed vs NBI 2025** (two separate sources; "
                    "differences are shown, not explained)")
        if ev["status"] != "found":
            st.caption("No inspection report on file for this bridge; only the NBI record is available.")
        for r in ev.get("reports", []):
            st.markdown(f"`{r['file']}` · {LABEL_CHIP[r['label']]} · {r['date'] or 'date ?'}")
            if not r["ratings"]:
                st.caption(r.get("ratings_status", "no rating table"))
                continue
            h1, h2, h3 = st.columns([2, 3, 2])
            h1.caption("Item")
            h2.caption("Report (PDF, as printed)")
            h3.caption("NBI 2025 (🟩 DERIVED)")
            for g in r["ratings"]:
                c1, c2, c3 = st.columns([2, 3, 2])
                c1.markdown(f"{g['item']} {g['component']}")
                if c2.button(f"{g['value']} · 📄 p.{g['page']}", key=f"evr_{r['file']}_{g['item']}",
                             help=f"{r['file']} page {g['page']}"):
                    st.session_state["ev_sel"] = {"kind": "rating", "file": r["file"], "page": g["page"],
                                                  "item": g["item"], "value": g["value"], "label": r["label"]}
                nv = b[NBI_COL[g["item"]]]
                if c3.button(f"{nv} · 🗂 NBI", key=f"evn_{r['file']}_{g['item']}"):
                    st.session_state["ev_sel"] = {"kind": "nbi", "sn": sn, "item": g["item"], "value": nv}
        if st.button("🗂 Show full NBI record", key="evn_all"):
            st.session_state["ev_sel"] = {"kind": "nbi", "sn": sn}

        fl = [f for f in findings if f["structure_number"] == sn]
        st.markdown(f"**Flags ({len(fl)})** · 🟧 SIMULATED reports")
        for f in fl:
            e1 = next((e for e in f["evidence"] if "file" in e), {})
            fc1, fc2 = st.columns([5, 2])
            fc1.markdown(f"{TIER_LABEL[f['tier']]} [{f['id']}] {f['title']}")
            if e1 and fc2.button(f"📄 p.{e1['page']}", key=f"evf_{f['id']}", help=e1["file"]):
                st.session_state["ev_sel"] = {"kind": "page", "file": e1["file"], "page": e1["page"],
                                              "label": "SIMULATED"}
        dbp = OUT / "bridgewatch.sqlite"
        if dbp.exists():
            con = sqlite3.connect(dbp)
            mine = {x["file"]: x["label"] for x in RI.reports_for(sn)}
            rc = pd.read_sql("SELECT report, item, recorded, implied, reasoning, quote FROM rating_checks", con)
            rc = rc[rc.report.isin(mine)]
            if not rc.empty:
                with st.expander("Report words vs report rating (AI cross-check)"):
                    st.caption("Flags only — never changes a rating.")
                    rc["gap"] = (rc.implied - pd.to_numeric(rc.recorded, errors="coerce")).abs()
                    st.dataframe(rc, hide_index=True, width="stretch")
            pf = pd.read_sql("SELECT report, page, idx, data FROM llm_findings WHERE verified=1", con)
            pf = pf[pf.report.isin(mine)]
            if not pf.empty:
                with st.expander(f"Findings extracted from the report ({len(pf)}) · quotes verified on the page"):
                    for r in pf.itertuples():
                        d = json.loads(r.data)
                        q1, q2 = st.columns([5, 2])
                        q1.markdown(f"**{d['component']}** {d.get('element') or ''}: {d['observed_condition']}  \n"
                                    f"> “{d['evidence_quote']}”")
                        if q2.button(f"📄 p.{r.page}", key=f"evq_{r.report}_{r.page}_{r.idx}", help=r.report):
                            st.session_state["ev_sel"] = {"kind": "quote", "file": r.report, "page": int(r.page),
                                                          "label": mine[r.report], "quote": d["evidence_quote"]}
        hist = pd.DataFrame(T.get_bridge_history(sn))
        if not hist.empty:
            with st.expander("Rating history since 1992 · 🟩 DERIVED NBI"):
                hh = hist.set_index(hist.year.astype(int))[["deck", "super", "sub", "channel", "culvert"]]
                hh = hh.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
                st.line_chart(hh, height=200)
        wo = pd.DataFrame(T.get_work_orders(sn, limit=50))
        with st.expander(f"Work orders ({len(wo)}) · 🟧 SIMULATED"):
            if not wo.empty:
                st.dataframe(wo.drop(columns=["bridge_id", "label", "edited_fields"], errors="ignore"),
                             hide_index=True, width="stretch", height=250)
            else:
                st.caption("None in the provided dataset.")
    with right:
        st.markdown("### Evidence")
        show_evidence(st.session_state.get("ev_sel"))

    # ---- Engineer review (bridge level): every change is written to disk + audit log immediately
    with st.expander("📝 Engineer review"):
        rv = RS.get_review(sn)                                   # always read from disk, not the session
        bridge_ref = f"{sn[0]}-{sn[1:3]}-{sn[3:6]} {sn[6:9]}"

        def _save(field, key):
            val = st.session_state[key]
            val = val.isoformat() if hasattr(val, "isoformat") else val
            try:
                RS.save_review_field(sn, bridge_ref, field, val, engineer)
                st.session_state["rv_err"] = None
            except Exception as e:  # noqa: BLE001
                st.session_state["rv_err"] = f"{RS.REVIEW_FIELDS[field]} was NOT saved: {e}"

        r1, r2, r3 = st.columns([2, 2, 1])
        dec = rv.get("decision") or RS.DECISIONS[0]
        r1.selectbox("Decision", RS.DECISIONS, index=RS.DECISIONS.index(dec) if dec in RS.DECISIONS else 0,
                     key=f"rv_decision_{sn}", on_change=_save, args=("decision", f"rv_decision_{sn}"))
        r2.text_input("Follow-up owner", value=rv.get("followup_owner", ""), key=f"rv_owner_{sn}",
                      on_change=_save, args=("followup_owner", f"rv_owner_{sn}"))
        from datetime import date as _date
        due = _date.fromisoformat(rv["due_date"]) if rv.get("due_date") else None
        r3.date_input("Due date", value=due, key=f"rv_due_{sn}", on_change=_save, args=("due_date", f"rv_due_{sn}"))
        st.text_area("Notes", value=rv.get("notes", ""), key=f"rv_notes_{sn}", height=80,
                     on_change=_save, args=("notes", f"rv_notes_{sn}"))
        if st.session_state.get("rv_err"):
            st.error(st.session_state["rv_err"])
        rv = RS.get_review(sn)
        if rv.get("updated_at"):
            st.caption(f"✅ Saved to `reviews.json` and the audit log — last saved {rv['updated_at']} by "
                       f"{rv.get('updated_by') or 'unknown'} (read back from disk).")
        else:
            st.caption("No review saved for this bridge yet. Changes are saved as soon as you leave a field.")

    # ---- Bridge Brief: rebuilt automatically for the selected bridge whenever saved data changes.
    # Preview and download are the same cached bytes, keyed on (bridge, data version).

    @st.cache_data(show_spinner=False, max_entries=16)
    def _brief(bridge_sn, version, who):
        # NB: no leading underscores - st.cache_data does not hash "_"-prefixed arguments,
        # which would serve one bridge's brief for another.
        import brief as BR
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pdf = BR.build_brief(bridge_sn, engineer=who, generated=ts)
        return pdf, ts, BR.preview_pngs(pdf)

    with st.expander("📄 Bridge Brief (PDF)"):
        if st.button("↻ Rebuild from latest data", key="brief_gen"):
            _brief.clear()
        with st.spinner("Updating the brief…"):
            pdf, gen_ts, pages = _brief(sn, RS.data_version(), engineer)
        st.session_state["brief_current"] = {"sn": sn, "generated": gen_ts, "pdf": pdf}   # what is on screen
        st.caption(f"Preview for **{lab[sn]}** · generated {gen_ts} · {len(pages)} pages · data as of: dataset files "
                   f"last modified {RS.dataset_as_of()} (static; no live external connection), app review data "
                   f"last saved {RS.app_data_as_of()}. It organizes source data for engineer review; it does not make "
                   "a safety determination or assign a rating.")
        st.download_button("⬇️ Download this Bridge Brief (PDF)", pdf, mime="application/pdf",
                           file_name=f"BridgeBrief_{bridge_ref.replace(' ', '_')}_{gen_ts[:10]}.pdf", key=f"brief_dl_{sn}")
        for i, png in enumerate(pages, 1):
            st.image(png, caption=f"Page {i}/{len(pages)} — {bridge_ref}", width="stretch")

# ------------------------------------------------------------------ map
if data_mode == "Map":
    with tab_data:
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
if data_mode == "Scanned reports":
    with tab_data:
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
    st.caption("Ask in plain English. Every step the agent takes is shown; it can only cite what its tools returned.")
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
        render_cited(res, key_prefix="ask")
    elif q:
        st.warning("Offline mode: the agent needs a model. The queue and bridge pages still work.")

# ------------------------------------------------------------------ audit
if data_mode == "Audit log":
    with tab_data:
        if AUDIT.exists():
            log = pd.read_csv(AUDIT)
            st.dataframe(log, hide_index=True, width="stretch")
            st.download_button("Export audit log (CSV)", AUDIT.read_bytes(), file_name="bridgewatch_audit_log.csv")
        else:
            st.caption("No decisions yet. Every approve/reject is recorded here with evidence and the AI model used.")

# ------------------------------------------------------------------ floating BridgeWatch chat
# Real Streamlit widgets (button, form, text input) inside keyed containers; CSS only pins the
# containers to the bottom-right corner. Questions go through the same ai.ask() agent, tools,
# model config, citation checks and labels as the Ask BridgeWatch tab.
# (launcher/panel CSS is injected at the top of the script so it applies on the first render)

CHAT_KEY, OPEN_KEY = "bw_chat_history", "bw_chat_open"
st.session_state.setdefault(CHAT_KEY, [])
st.session_state.setdefault(OPEN_KEY, False)


def _toggle_chat():
    st.session_state[OPEN_KEY] = not st.session_state[OPEN_KEY]


def _chat_context():
    """Bridge context only on Bridge detail (active tab is tracked by st.tabs key)."""
    if st.session_state.get("main_tab") != "Bridge":
        return None
    sn_ctx = st.session_state.get("bridge_sel")
    if not sn_ctx:
        return None
    return {"sn": sn_ctx, "ref": f"{sn_ctx[0]}-{sn_ctx[1:3]}-{sn_ctx[3:6]} {sn_ctx[6:9]}"}


def _ask_chat():
    q = (st.session_state.get("bw_chat_q") or "").strip()
    if not q:
        return
    ctx = _chat_context() if st.session_state.get("bw_chat_use_ctx", True) else None
    hist = st.session_state[CHAT_KEY]
    hist.append({"role": "user", "text": q, "context": ctx["ref"] if ctx else None})
    st.session_state["bw_chat_pending"] = {"q": q, "ctx": ctx}


if not st.session_state[OPEN_KEY]:
    with st.container(key="bw_fab"):
        st.button("🌉 Ask BridgeWatch", key="bw_fab_btn", on_click=_toggle_chat,
                  help="Open the BridgeWatch assistant (same agent as the Ask BridgeWatch tab)")
else:
    with st.container(key="bw_chat"):
        with st.container(horizontal=True, vertical_alignment="center", key="bw_chat_head"):
            st.markdown("**🌉 BridgeWatch**", width="stretch")
            if st.button("🗑", key="bw_chat_clear", help="Clear this conversation"):
                st.session_state[CHAT_KEY] = []
            st.button("✕ Minimize", key="bw_chat_close", on_click=_toggle_chat, help="Minimize the chat")
        ctx = _chat_context()
        if ctx:
            st.checkbox(f"Context: bridge {ctx['ref']} (Bridge page)", value=True, key="bw_chat_use_ctx")
        else:
            st.caption("No bridge context (open the Bridge tab to ask about a bridge).")
        if not llm.available():
            st.caption(f"⚠️ {llm.status()} — answers need a model; the rest of the app works offline.")

        pending = st.session_state.pop("bw_chat_pending", None)
        if pending:
            q = pending["q"]
            if pending["ctx"]:
                q = (f"[Context: the user is viewing bridge {pending['ctx']['ref']} (structure "
                     f"{pending['ctx']['sn']}) on the Bridge page. Use it when the question says "
                     f"'this bridge' or names no bridge.]\n{q}")
            with st.spinner("BridgeWatch is checking the data…"):
                try:
                    if not llm.available():
                        raise RuntimeError("no model is connected (offline mode)")
                    res = ai.ask(q)
                    st.session_state[CHAT_KEY].append({"role": "assistant", "res": res})
                except Exception as e:  # noqa: BLE001
                    st.session_state[CHAT_KEY].append({
                        "role": "error",
                        "text": f"Sorry — that question couldn't be answered: {e}. "
                                "Try again, rephrase, or use the Ask BridgeWatch tab. No data was changed."})

        conv = st.container(border=True, key="bw_chat_conv")        # height capped by CSS (scrolls)
        with conv:
            if not st.session_state[CHAT_KEY]:
                st.caption("Ask about findings, work orders, ratings or crews. Answers cite report pages and "
                           "label sources 🟦 PUBLIC · 🟩 DERIVED · 🟧 SIMULATED.")
            for n, m in enumerate(st.session_state[CHAT_KEY]):
                if m["role"] == "user":
                    st.markdown(f"**You:** {m['text']}" + (f"  \n_context: {m['context']}_" if m.get("context") else ""))
                elif m["role"] == "error":
                    st.error(m["text"])
                else:
                    res = m["res"]
                    st.markdown(res["answer"])
                    render_cited(res, key_prefix=f"bwc{n}", with_links=True)
        with st.form("bw_chat_form", clear_on_submit=True, border=False):
            st.text_input("Question", key="bw_chat_q", placeholder="e.g. Any open work orders here?",
                          label_visibility="collapsed")
            st.form_submit_button("Send", on_click=_ask_chat, use_container_width=True)

st.divider()
st.caption("Draft for human review. Not an engineering determination. · Hackathon exercise on public and "
           "simulated data; simulated findings are not real bridge conditions.")
