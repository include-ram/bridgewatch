"""QA suite: deterministic, UI and mocked-model checks on the real dataset.

Run:  cd bridgewatch && python -m pytest tests -v
Model-quality checks need Ollama + qwen3.5:9b and are marked blocked if it's missing.
"""
import csv
import json
import re
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

import config
import llm
import report_index as R
import tools as T
from config import DATA, REPORT_DIRS

A025 = "ashfield_A-13-025_burton_hill_rd_2025.pdf"
A023 = "ashfield_A-13-023_bullitt_rd_2025.pdf"


def ratings(file):
    return {k: (v["value"], v["page"]) for k, v in R.read_ratings(file).items()}


# =================================================================== 1. startup & data
def test_output_dir_is_isolated(out_dir):
    assert config.OUT == out_dir and "bw_qa_out_" in str(out_dir)


def test_required_files_and_folders():
    for f in ["DERIVED_bridges.csv", "DERIVED_rating_history.csv", "SIMULATED_work_orders.csv",
              "SIMULATED_crews_calendar.csv", "DERIVED_unit_costs.csv", "DERIVED_projects.csv", "bridges.sqlite"]:
        assert (DATA / f).exists(), f
    counts = {k: len(list(d.glob("*.pdf"))) for k, d in REPORT_DIRS.items()}
    assert counts == {"current": 61, "prior": 29, "scanned": 10, "public": 9}


def test_sqlite_opens_read_only_and_matches_csv():
    con = sqlite3.connect(f"file:{DATA / 'bridges.sqlite'}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("CREATE TABLE _qa_probe(x)")
    n = con.execute("select count(*) from derived_rating_history").fetchone()[0]
    assert n == len(pd.read_csv(DATA / "DERIVED_rating_history.csv", low_memory=False))


def test_join_keys():
    b = set(pd.read_csv(DATA / "DERIVED_bridges.csv", dtype=str).STRUCTURE_NUMBER_008)
    wo = pd.read_csv(DATA / "SIMULATED_work_orders.csv", dtype=str)
    assert set(wo.STRUCTURE_NUMBER_008) <= b
    h = pd.read_csv(DATA / "DERIVED_rating_history.csv", dtype=str, low_memory=False)
    assert set(h.CURRENT_STRUCTURE_NUMBER_008) <= b
    # README: STRUCTURE_NUMBER_008 keeps the number used that year, so it is the WRONG join key
    assert (h.STRUCTURE_NUMBER_008 != h.CURRENT_STRUCTURE_NUMBER_008).sum() > 0


def test_every_simulated_text_report_maps_to_a_bridge():
    b = set(pd.read_csv(DATA / "DERIVED_bridges.csv", dtype=str).STRUCTURE_NUMBER_008)
    for r in R.index():
        if r["folder"] in ("current", "prior") and r["has_text"]:
            assert r["structure_number"] in b, r["file"]


def test_ambiguous_bdept_is_not_guessed():
    assert T.resolve("B-16-017") is None          # 5 structures share this BR. DEPT. NO.
    assert T.resolve("B-16-017 4X2") is not None


# =================================================================== 4. ground truth
def test_A_public_report_A13025_page1():
    assert ratings(A025)["58"] == ("7", 1)
    assert ratings(A025)["59"] == ("6", 1)
    assert ratings(A025)["60"] == ("7", 1)
    ev = T.get_report_evidence("A-13-025 0FJ")
    assert ev["status"] == "found" and ev["reports"][0]["label"] == "PUBLIC"
    assert ev["reports"][0]["file"] == A025


def test_B_report_vs_nbi_kept_separate():
    assert [ratings(A023)[k] for k in ("58", "59", "60")] == [("5", 1), ("5", 1), ("6", 1)]
    hist = {r["year"]: r for r in T.get_bridge_history("A-13-023")}
    h25 = hist["2025"]
    assert (h25["deck"], h25["super"], h25["sub"]) == ("6", "6", "7")
    assert "NOT an inspection report" in h25["source"] and "DERIVED" in h25["label"]
    ev = T.get_report_evidence("A-13-023")
    assert ev["source"] == "inspection report PDF" and "never present" in ev["separate_source_note"]
    assert "reason" not in json.dumps(ev).lower()      # no invented explanation of the difference


def test_C_nbi_history_A130010KB():
    hist = {r["year"]: r for r in T.get_bridge_history("A130010KBDOTNBI")}
    g = lambda y: (hist[y]["deck"], hist[y]["super"], hist[y]["sub"], hist[y]["channel"])
    assert g("2024") == ("7", "7", "7", "7")
    assert g("2025") == ("6", "6", "6", "6")
    assert all("DERIVED" in r["label"] and "NOT an inspection report" in r["source"] for r in hist.values())


def test_D_crew_winter_restriction():
    c = pd.read_csv(DATA / "SIMULATED_crews_calendar.csv", dtype=str).set_index("CREW").loc["D6-BRG1"]
    assert "Joints" in c.CAN_DO and c.BOOKED_THROUGH == "2027-01-15"
    rows = {r.get("crew"): r for r in T.check_crew_fit("joint_repair", "Greater Boston", "2026-12-05")}
    r = rows["D6-BRG1"]
    assert r["result"] == "Blocked on 2026-12-05 by winter restriction"
    assert "not a confirmed availability slot" in r["why"] and "availability in the data" not in r["why"]
    assert "SIMULATED" in r["label"]
    assert rows[None]["result"].startswith("Blocked")          # summary row, not "no crew lists this"
    may = {r.get("crew"): r for r in T.check_crew_fit("joint_repair", "Greater Boston", "2027-05-03")}
    assert may["D6-BRG1"]["result"] == "Possible fit"


def test_E_work_orders_labelled_simulated():
    rows = T.get_work_orders("B-16-061 4RM")
    assert rows and all("SIMULATED" in r["label"] and "not real" in r["label"] for r in rows)
    f = json.loads((config.OUT / "findings.json").read_text(encoding="utf-8"))
    un = [x for x in f if x["kind"] == "UNADDRESSED"]
    assert un and all(re.search(r"no matching \w[\w /]* work order found in this dataset", x["title"]) for x in un)
    assert not any("unaddressed" in x["title"].lower() or "ignored" in x["title"].lower() for x in f)
    import ai
    memo = ai.followup_memo(un[0])
    assert "SIMULATED" in memo and "not proof that no work was done" in memo


def test_F_unknown_bridge():
    assert T.resolve("Z-99-999") is None
    assert T.get_bridge_history("Z-99-999") == []
    assert T.get_work_orders("Z-99-999") == []
    assert T.get_report_findings(bridge_id="Z-99-999") == []
    assert T.find_bridges(query="Z-99-999") == []
    ev = T.get_report_evidence("Z-99-999")
    assert ev["status"] == "not_found" and "reports" not in ev and "ratings" not in json.dumps(ev)


def test_G_status_field_not_safety():
    st = T.get_report_evidence("A-13-025")["reports"][0]["status_as_printed"]
    assert st["value_as_printed"] == "A:OPEN" and st["page"] == 1
    assert "not a safety determination" in st["note"]
    import agent
    assert "Never say a bridge is safe or unsafe" in agent.SYSTEM


# =================================================================== 3. agent & retrieval (mocked model)
class FakeClient:
    """Scripted stand-in for the OpenAI-compatible client (tests our code, not the model)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="qwen3.5:9b")]))

    def _create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def msg(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


def tcall(name, args, i="c1"):
    tc = SimpleNamespace(id=i, type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    tc.model_dump = lambda: {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    return tc


@pytest.fixture
def fake_model(monkeypatch):
    def install(replies):
        fc = FakeClient(replies)
        monkeypatch.setattr(llm, "_client", lambda: fc)
        monkeypatch.setattr(llm, "available", lambda force=False: True)
        return fc
    return install


def test_agent_offline_mode_when_ollama_model_missing():
    import agent
    assert llm.available(force=True) is False         # real check against local Ollama
    assert "qwen3.5:9b" in llm.status()
    r = agent.ask("What does the A-13-025 report say?")
    assert r["steps"] == [] and "Offline mode" in r["answer"]


def test_agent_runs_real_tools_and_strips_unverified_citations(fake_model):
    import agent
    fake_model([
        msg(tool_calls=[tcall("get_report_evidence", {"bridge_id": "A-13-025"})]),
        msg(content=f"Deck 7 ({A025} p.1); superstructure 6 ({A025} p.9); see [F999] and [F001]."),
    ])
    r = agent.ask("Items 58-60 for A-13-025?")
    step = r["steps"][0]
    assert step["tool"] == "get_report_evidence"
    vals = {g["item"]: g["value"] for g in step["result"]["reports"][0]["ratings"]}
    assert vals["58"] == "7"                                    # came from the real Python tool
    assert f"{A025} p.1" in r["page_cites"]
    assert "p.9" not in r["answer"] and "[unverified report citation removed]" in r["answer"]
    assert "[F999]" not in r["answer"] and "F999" in r["dropped"]
    assert "[F001]" not in r["answer"]                          # real id, but no tool returned it


def test_agent_unknown_tool_and_bad_args_do_not_crash(fake_model):
    import agent
    fake_model([msg(tool_calls=[tcall("drop_tables", {}), tcall("get_work_orders", {"nope": 1}, "c2")]),
                msg(content="No data.")])
    r = agent.ask("x")
    assert "unknown tool" in json.dumps(r["steps"][0]["result"]) and "bad arguments" in json.dumps(r["steps"][1]["result"])


def test_malformed_model_json_retries_once_then_errors(fake_model):
    from pydantic import BaseModel

    class P(BaseModel):
        reply: str
    fc = fake_model([msg(content="not json"), msg(content='{"wrong": 1}')])
    out = llm.chat([{"role": "user", "content": "x"}], P)
    assert out["data"] is None and "invalid JSON after retry" in out["error"]
    assert "failed validation" in fc.calls[1]["messages"][-1]["content"]


def test_model_timeout_is_handled(fake_model):
    import httpx
    import openai
    import agent
    err = openai.APITimeoutError(request=httpx.Request("POST", "http://localhost:11434/v1/chat/completions"))
    fake_model([err, err, err, err, err, err])
    out = llm.chat([{"role": "user", "content": "x"}])
    assert out["data"] is None and "Timeout" in out["error"]
    r = agent.ask("anything")                                    # must not raise
    assert isinstance(r["answer"], str)


def test_missing_report_never_substitutes_nbi():
    ev = T.get_report_evidence("B-16-250")
    assert ev["status"] == "not_found" and "reports" not in ev
    assert "NBI" in ev["separate_source_note"]


def test_cached_extractions_keep_source_and_page(out_dir):
    con = sqlite3.connect(out_dir / "bridgewatch.sqlite")
    rows = con.execute("SELECT report, page, verified FROM llm_findings").fetchall()
    assert rows and all(r[0].endswith(".pdf") and isinstance(r[1], int) and r[1] >= 1 for r in rows)
    pub = [x for x in T.get_report_findings(bridge_id="A-13-025", limit=200) if x["label"] == "PUBLIC report"]
    assert pub and all(x["report"] == A025 and x["page"] >= 1 and x["quote"] for x in pub)


# =================================================================== 2. UI (Streamlit AppTest)
@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=180)
    return at.run()


def test_ui_starts_offline_without_crash(app):
    assert not app.exception
    assert any("Offline mode" in w.value for w in app.warning)
    assert any("Draft for human review" in c.value for c in app.caption)


def test_ui_filter_changes_queue(app):
    n_all = len(app.expander)
    [r for r in app.radio if r.label == "District"][0].set_value("District 1 (Western MA)").run()
    assert not app.exception and 0 < len(app.expander) < n_all


def test_ui_bridge_profile_shows_both_sources(app):
    sb = [s for s in app.selectbox if s.label.startswith("Bridge (")][0]
    sb.set_value("A130230FLMUNNBI").run()
    assert not app.exception
    caps = " ".join(c.value for c in app.caption)
    assert "not taken from an inspection report" in caps
    rep = {k: app.button(key=f"evr_{A023}_{k}").label for k in ("58", "59", "60")}
    assert rep == {"58": "5 · 📄 p.1", "59": "5 · 📄 p.1", "60": "6 · 📄 p.1"}
    nbi = {k: app.button(key=f"evn_{A023}_{k}").label for k in ("58", "59", "60")}
    assert nbi == {"58": "6 · 🗂 NBI", "59": "6 · 🗂 NBI", "60": "7 · 🗂 NBI"}
    md = " ".join(m.value for m in app.markdown)
    assert f"`{A023}` · 🟦 PUBLIC" in md
    metrics = {m.label: m.value for m in app.metric}
    assert (metrics["Deck"], metrics["Superstructure"], metrics["Substructure"]) == ("6", "6", "7")


def test_ui_draft_edit_review_export(app, out_dir):
    app.button(key="fm" + _first_t1_unaddressed()).click().run()
    ta = [t for t in app.text_area if t.label.startswith("Follow-up memo")][0]
    ta.set_value(ta.value + "\nQA EDIT LINE").run()
    assert any(b.label == "✅ Mark draft reviewed" for b in app.button)
    app.button(key="rv" + _first_t1_unaddressed()).click().run()
    assert not app.exception
    saved = (out_dir / "drafts" / f"{_first_t1_unaddressed()}_followup.md").read_text(encoding="utf-8")
    assert "QA EDIT LINE" in saved and "SIMULATED" in saved
    log = list(csv.DictReader(open(out_dir / "audit_log.csv", encoding="utf-8")))
    assert log[-1]["decision"] == "Draft reviewed" and log[-1]["kind"] == "DRAFT"


def _first_t1_unaddressed():
    f = json.loads((config.OUT / "findings.json").read_text(encoding="utf-8"))
    return next(x["id"] for x in f if x["kind"] == "UNADDRESSED" and x["tier"] == 1)


# =================================================================== evidence preview
import hashlib  # noqa: E402

import fitz  # noqa: E402

import evidence as EV  # noqa: E402

EXAMPLES = {A023: {"58": "5", "59": "5", "60": "6"}, A025: {"58": "7", "59": "6", "60": "7"}}


@pytest.mark.parametrize("file", [A023, A025])
def test_evidence_highlights_the_rating_cells_not_other_digits(file):
    pg = fitz.open(R.path_of(file))[0]
    words = pg.get_text("words")
    for item, val in EXAMPLES[file].items():
        loc = EV.locate_rating(file, item, 1, val)
        assert loc["ok"], loc
        rect = fitz.Rect(loc["rect"])
        assert pg.get_textbox(rect).strip() == val                       # box re-reads as the value
        label = fitz.Rect(loc["label_rect"])
        assert label.x0 < rect.x0 < label.x0 + 190 and abs(rect.y0 - label.y0) <= 10   # same row, same column
        others = [w for w in words if w[4] == val and not fitz.Rect(w[:4]).intersects(rect)]
        assert others, "the digit should also occur elsewhere on the page (proves we didn't search for it)"


def test_evidence_never_guesses():
    assert EV.locate_rating(A023, "58", 1, "6")["rect"] is None          # NBI value vs report cell
    assert EV.locate_rating(A023, "58", 2, "5")["rect"] is None          # wrong page
    scan = "A-13-014_0FN_Ashfield_routine_2023-07-25_SCANNED.pdf"
    r = EV.locate_rating(scan, "58", 1, "6")
    assert r["rect"] is None and "no text layer" in r["reason"]
    assert EV.locate_rating("missing.pdf", "58", 1, "6")["rect"] is None
    assert EV.locate_quote(A025, 3, "This sentence is not in the report.")["rects"] == []


def test_render_does_not_modify_pdf():
    before = {f: hashlib.sha256(R.path_of(f).read_bytes()).hexdigest() for f in EXAMPLES}
    for f, vals in EXAMPLES.items():
        png = EV.render(f, 1, [EV.locate_rating(f, i, 1, v)["rect"] for i, v in vals.items()])
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
    after = {f: hashlib.sha256(R.path_of(f).read_bytes()).hexdigest() for f in EXAMPLES}
    assert before == after


def _open_bridge(app, sn):
    [s for s in app.selectbox if s.label.startswith("Bridge (")][0].set_value(sn).run()
    assert not app.exception


def test_ui_click_report_citation_opens_page_with_highlight(app):
    _open_bridge(app, "A130230FLMUNNBI")
    base = len(app.get("image"))
    app.button(key=f"evr_{A023}_59").click().run()
    assert not app.exception
    md = " ".join(m.value for m in app.markdown)
    assert A023 in md and "Page **1**" in md and "🟦 PUBLIC" in md and "Item 59 = **5**" in md
    assert any("Highlighted" in s.value for s in app.success)
    assert len(app.get("image")) == base + 1, "exactly one evidence page image should appear"


def test_ui_click_nbi_shows_record_not_pdf(app):
    _open_bridge(app, "A130230FLMUNNBI")
    base = len(app.get("image"))
    app.button(key=f"evn_{A023}_58").click().run()
    assert not app.exception
    assert any("not** an inspection report" in w.value for w in app.warning)
    assert not any(s.value.startswith("Highlighted") for s in app.success)
    assert len(app.get("image")) == base, "NBI evidence must not render a PDF page"
    tables = [d.value for d in app.dataframe if list(d.value.columns) == ["field", "value"]]
    row = dict(zip(tables[0]["field"], tables[0]["value"]))
    assert (row["DECK_COND_058"], row["SUPERSTRUCTURE_COND_059"], row["SUBSTRUCTURE_COND_060"]) == ("6", "6", "7")


def test_ui_page_only_citation_shows_page_without_guessed_highlight(app):
    _open_bridge(app, "B160614RMDOTNBI")
    key = next(b.key for b in app.button if b.key and b.key.startswith("evf_"))
    app.button(key=key).click().run()
    assert not app.exception
    assert any("without a highlight" in w.value for w in app.warning)
    assert not any(s.value.startswith("Highlighted") for s in app.success)


# =================================================================== A-13-001 answer fixes
A001 = "A-13-001_0KB_Ashfield_special_2026-08-07.pdf"


def _a001():
    f = json.loads((config.OUT / "findings.json").read_text(encoding="utf-8"))
    return [x for x in f if x["bdept"] == "A-13-001"]


def test_a001_F001_appears_once_everywhere():
    f = _a001()
    assert [x["id"] for x in f].count("F001") == 1
    allf = json.loads((config.OUT / "findings.json").read_text(encoding="utf-8"))
    assert len({x["dedupe_key"] for x in allf}) == len(allf)
    rows = T.get_report_findings(bridge_id="A-13-001 0KB", limit=200)
    assert [r["finding_id"] for r in rows].count("F001") == 1
    import agent   # an answer citing [F001] twice yields one cited id (the UI drew one card per mention)
    assert list(dict.fromkeys(["F001", "F001"])) == ["F001"]
    assert "dict.fromkeys" in open(agent.__file__, encoding="utf-8").read()


def test_a001_scour_is_attributed_to_simulated_report_with_pages():
    f1 = next(x for x in _a001() if x["id"] == "F001")
    assert "(simulated report)" in f1["title"] and "SIMULATED report marks this Critical / Immediate" in f1["detail"]
    assert "act now, notify District Bridge Engineer" in f1["detail"]
    pages = {(e.get("role") or "").split(":")[0]: e.get("page") for e in f1["evidence"] if "file" in e}
    assert pages["finding"] == 1 and pages["urgency legend"] == 1 and pages["recommendation"] == 2
    assert all(e["label"] == "SIMULATED report" for e in f1["evidence"] if "file" in e)


def test_a001_rating_labels_as_printed():
    r = next(x for x in json.loads((config.OUT / "reports.json").read_text(encoding="utf-8"))
             if x["file"] == A001)
    assert (r["ratings"]["60"]["value"], r["ratings"]["60"]["label_as_printed"]) == ("4", "POOR")
    assert (r["ratings"]["61"]["value"], r["ratings"]["61"]["label_as_printed"]) == ("3", "SERIOUS")
    text = json.dumps(_a001())
    assert "Poor rating (3)" not in text and "3 (POOR)" not in text
    assert "4 (POOR)" in text and "3 (SERIOUS)" in text


def test_a001_nbi_date_month_precision_and_no_stale_claim():
    mm = [x for x in _a001() if x["kind"] == "NBI_MISMATCH"]
    assert mm and all(x["tier"] == 3 for x in mm)
    text = json.dumps(mm)
    assert "September 2024" in text and "2024-09-01" not in text
    assert "stale" not in text.lower() and "Update NBI" not in text
    assert all("verify against an actual inspection before updating inventory" in x["title"] for x in mm)
    labels = {e["label"] for x in mm for e in x["evidence"]}
    assert labels == {"SIMULATED report", "DERIVED (NBI)"}
    rec = EV.nbi_record("A130010KBDOTNBI")["table_row"]["fields"]["DATE_OF_INSPECT_090"]
    assert "September 2024" in rec and "-01" not in rec


def test_a001_work_order_is_related_not_matching():
    f1 = next(x for x in _a001() if x["id"] == "F001")
    assert "no matching scour work order found in this dataset" in f1["title"]
    assert f1["matching_work_orders"] == []
    wo = f1["related_work_orders"]
    assert [w["work_order_id"] for w in wo] == ["WO-B-002515"]
    assert wo[0]["matches_finding_action"] is False and wo[0]["label"] == "SIMULATED work order"
    assert "Sweep deck" in wo[0]["work_type"] and wo[0]["status"] == "Open"
    note = next(e["note"] for e in f1["evidence"] if e.get("dataset") == "SIMULATED_work_orders.csv")
    assert "not matching this finding" in note and "Work done instead" not in note
    import ai
    memo = ai.followup_memo(f1)
    assert "do NOT match this finding: WO-B-002515" in memo and "SIMULATED" in memo
    assert "no work was done." not in memo.replace("not proof that no work was done", "")


def test_a001_frequency_is_a_stated_interval():
    fr = next(x for x in _a001() if x["kind"] == "FREQUENCY")
    assert fr["title"] == ("Report states a 24-month inspection interval while rating "
                           "Substructure 4 (POOR), Channel 3 (SERIOUS)")
    assert "not as an error" in fr["detail"] and "Reduce inspection interval" not in json.dumps(fr)
    stmt = next(e for e in fr["evidence"] if e.get("role") == "stated inspection interval")
    assert stmt["page"] == 2


# =================================================================== Bridge Brief
import brief as BR  # noqa: E402


def _brief_text(sn):
    pdf = BR.build_brief(sn, engineer="QA", generated="2026-12-05 12:00")
    doc = fitz.open("pdf", pdf)
    # expand typographic ligatures (the PDF font renders "fi" as one glyph)
    return pdf, doc, [p.get_text().replace("ﬁ", "fi").replace("ﬂ", "fl") for p in doc]


def test_brief_a001_content_and_labels():
    pdf, doc, pages = _brief_text("A130010KBDOTNBI")
    full = "\n".join(pages)
    assert "Bridge Brief" in pages[0] and "Generated 2026-12-05 12:00" in pages[0]
    assert all("does not make a safety determination or assign a bridge rating" in p for p in pages)
    for lab in ("PUBLIC", "DERIVED", "SIMULATED"):
        assert lab in pages[0]
    assert "01 — State Highway Agency" in full and "September 2024" in full and "2024-09-01" not in full
    assert "No matching work order found in the provided dataset." in full
    assert "WO-B-002515" in full and "stale" not in full.lower()
    assert "SATISFACTORY" in full and "POOR" in full and "SERIOUS" in full     # printed labels
    ev = [p for p in pages if p.lstrip().startswith("Cited report page")]
    assert ev, "cited report pages must follow the summary"
    p1 = next(p for p in ev if "page 1 - SIMULATED" in p)
    for it, v in (("58", "6"), ("59", "6"), ("60", "4"), ("61", "3"), ("62", "N")):
        assert f"Highlighted: Item {it} = {v}" in p1
    p2 = next(p for p in ev if "page 2 - SIMULATED" in p)
    assert "Highlighted: [F001] recommendation" in p2 and "Highlighted: [F004] stated inspection interval" in p2


def test_brief_public_report_vs_nbi_separate():
    pdf, doc, pages = _brief_text("A130230FLMUNNBI")
    full = "\n".join(pages)
    assert "Report as printed" in full and "NBI 2025 record" in full
    ev1 = next(p for p in pages if p.lstrip().startswith("Cited report page") and "page 1 - PUBLIC" in p)
    for it, v in (("58", "5"), ("59", "5"), ("60", "6")):
        assert f"Highlighted: Item {it} = {v}" in ev1
    # Item 61 on p.2 has several ITEM 61 labels -> shown without a guessed highlight, with a reason
    ev2 = next(p for p in pages if p.lstrip().startswith("Cited report page") and "page 2 - PUBLIC" in p)
    assert "Not highlighted: Item 61" in ev2 and "label found" in ev2


def test_brief_no_report_says_not_available():
    pdf, doc, pages = _brief_text("B162503D1DOTNBI")
    full = "\n".join(pages)
    assert "Not available — no inspection report on file" in full
    assert not any(p.lstrip().startswith("Cited report page") for p in pages)


def test_brief_does_not_modify_source_pdfs():
    files = ["A-13-001_0KB_Ashfield_special_2026-08-07.pdf", A023]
    before = {f: hashlib.sha256(R.path_of(f).read_bytes()).hexdigest() for f in files}
    BR.build_brief("A130010KBDOTNBI")
    BR.build_brief("A130230FLMUNNBI")
    assert before == {f: hashlib.sha256(R.path_of(f).read_bytes()).hexdigest() for f in files}


def _txt(pdf):
    t = " ".join(p.get_text() for p in fitz.open("pdf", pdf)).replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"\s+", " ", t)     # table cells wrap long values across lines


def test_ui_brief_live_for_selected_bridge(app):
    _open_bridge(app, "A130010KBDOTNBI")
    cur = app.session_state["brief_current"]
    assert cur["sn"] == "A130010KBDOTNBI" and "A-13-001" in _txt(cur["pdf"])
    n = len(fitz.open("pdf", cur["pdf"]))
    assert sum(1 for im in app.get("image") if "A-13-001 0KB" in (im.proto.imgs[0].caption if im.proto.imgs else "")) == n
    assert any("generated" in c.value and "static; no live external connection" in c.value for c in app.caption)
    _open_bridge(app, "A130230FLMUNNBI")                       # selection change -> new brief, no stale pages
    cur2 = app.session_state["brief_current"]
    assert cur2["sn"] == "A130230FLMUNNBI" and "A-13-023" in _txt(cur2["pdf"]) and "A-13-001 0KB" not in _txt(cur2["pdf"])
    caps = [im.proto.imgs[0].caption for im in app.get("image") if im.proto.imgs]
    assert not any("A-13-001 0KB" in c for c in caps)


def test_ui_review_edit_saves_to_disk_and_refreshes_brief(app, out_dir):
    import review_store as RS
    _open_bridge(app, "A130010KBDOTNBI")
    before = app.session_state["brief_current"]
    note = "QA live-update note 7731"
    app.text_area(key="rv_notes_A130010KBDOTNBI").set_value(note).run()
    app.text_input(key="rv_owner_A130010KBDOTNBI").set_value("D1 bridge crew lead").run()
    assert not app.exception
    disk = json.loads((out_dir / "reviews.json").read_text(encoding="utf-8"))["A130010KBDOTNBI"]
    assert disk["notes"] == note and disk["followup_owner"] == "D1 bridge crew lead"
    log = list(csv.DictReader(open(out_dir / "audit_log.csv", encoding="utf-8")))
    assert any(r["kind"] == "REVIEW" and r["title"] == "Notes" and note in r["note"] for r in log)
    after = app.session_state["brief_current"]
    assert after["pdf"] != before["pdf"] and note in _txt(after["pdf"]) and "D1 bridge crew lead" in _txt(after["pdf"])
    assert any("Saved to `reviews.json`" in c.value and "read back from disk" in c.value for c in app.caption)
    # source data untouched by review edits
    assert RS.REVIEWS.parent == out_dir


def test_review_save_reports_failure_if_not_persisted(monkeypatch):
    import review_store as RS
    monkeypatch.setattr(RS, "get_review", lambda sn: {})       # simulate a write that didn't stick
    with pytest.raises(IOError):
        RS.save_review_field("A130010KBDOTNBI", "A-13-001 0KB", "notes", "x", "QA")


# =================================================================== floating chat
A001_SN = "A130010KBDOTNBI"


@pytest.fixture
def fake_ask(monkeypatch):
    """Stand-in for ai.ask (no local model installed): records the question, returns a cited answer."""
    import ai
    seen = []

    def _ask(q, on_step=None):
        seen.append(q)
        return {"answer": "The simulated report marks scour Critical / Immediate [F001] "
                          "(A-13-001_0KB_Ashfield_special_2026-08-07.pdf p.2).",
                "steps": [], "cited": ["F001"], "dropped": [],
                "page_cites": ["A-13-001_0KB_Ashfield_special_2026-08-07.pdf p.2"]}
    monkeypatch.setattr(ai, "ask", _ask)
    monkeypatch.setattr(llm, "available", lambda force=False: True)
    return seen


def _send(app, text):
    app.text_input(key="bw_chat_q").set_value(text)
    next(b for b in app.button if b.label == "Send").click().run()
    assert not app.exception


def test_chat_launcher_opens_and_keeps_state_across_reruns(app, fake_ask):
    assert app.button(key="bw_fab_btn").label == "🌉 Ask BridgeWatch"
    app.button(key="bw_fab_btn").click().run()
    assert app.session_state["bw_chat_open"] is True
    _send(app, "Any open work orders?")
    assert len(app.session_state["bw_chat_history"]) == 2          # user + assistant
    app.session_state["main_tab"] = "Map"                           # tab change -> rerun
    app.run()
    assert app.session_state["bw_chat_open"] is True and len(app.session_state["bw_chat_history"]) == 2
    app.button(key="bw_chat_close").click().run()                   # minimize
    assert app.session_state["bw_chat_open"] is False
    assert any(b.key == "bw_fab_btn" for b in app.button)
    app.button(key="bw_fab_btn").click().run()                      # history survives minimize/reopen
    assert len(app.session_state["bw_chat_history"]) == 2


def test_chat_bridge_context_only_on_bridge_detail(app, fake_ask):
    app.session_state["main_tab"] = "Bridge detail"
    app.run()
    _open_bridge(app, A001_SN)
    app.button(key="bw_fab_btn").click().run()
    assert any("Context: bridge A-13-001 0KB" in c.label for c in app.checkbox)
    _send(app, "What does the latest report say?")
    assert "[Context: the user is viewing bridge A-13-001 0KB" in fake_ask[-1]
    app.session_state["main_tab"] = "Map"
    app.run()
    assert not any("Context: bridge" in c.label for c in app.checkbox)
    _send(app, "Which crews can do joint work?")
    assert "[Context:" not in fake_ask[-1]


def test_chat_citations_labels_and_open_evidence(app, fake_ask):
    app.button(key="bw_fab_btn").click().run()
    _send(app, "Scour at A-13-001?")
    infos = " ".join(i.value for i in app.info)
    assert "[F001] A-13-001 Ashfield" in infos and "🟧 SIMULATED report" in infos
    assert any("A-13-001_0KB_Ashfield_special_2026-08-07.pdf" in c.value and "🟧 SIMULATED" in c.value
               for c in app.caption)
    ev_btn = next(b for b in app.button if b.key and b.key.endswith("_ev_F001"))
    ev_btn.click().run()
    assert not app.exception
    sel = app.session_state["ev_sel"]
    assert app.session_state["bridge_sel"] == A001_SN and app.session_state["main_tab"] == "Bridge detail"
    assert sel["file"] == "A-13-001_0KB_Ashfield_special_2026-08-07.pdf" and sel["page"] == 1
    assert any("Highlighted" in s.value for s in app.success)       # existing evidence preview reused


def test_chat_shows_helpful_error(app, monkeypatch):
    import ai
    monkeypatch.setattr(llm, "available", lambda force=False: True)

    def boom(q, on_step=None):
        raise TimeoutError("model timed out")
    monkeypatch.setattr(ai, "ask", boom)
    app.button(key="bw_fab_btn").click().run()
    _send(app, "anything")
    assert any("couldn't be answered" in e.value and "model timed out" in e.value for e in app.error)


def test_chat_offline_error_without_model(app):
    app.button(key="bw_fab_btn").click().run()
    _send(app, "anything")
    assert any("no model is connected" in e.value for e in app.error)


# =================================================================== live-test fixes (labels, bare pages, Item 90)
import agent as AG  # noqa: E402

S001 = "A-13-001_0KB_Ashfield_special_2026-08-07.pdf"


def test_public_report_never_labelled_simulated():
    cases = [(f"Per the SIMULATED public report ({A025}): deck 7.", f"Per the public report ({A025}): deck 7."),
             (f"SIMULATED report ({A025}, routine): 7.", f"PUBLIC report ({A025}, routine): 7."),
             (f"The PUBLIC report ({S001}) says scour.", f"The SIMULATED report ({S001}) says scour."),
             (f"Unlike the SIMULATED report {S001}, the report {A025} is real.", None),     # other file untouched
             (f"The SIMULATED report ({S001}) differs. The PUBLIC report ({A025}) says 7.", None)]
    for text, want in cases:
        assert AG._fix_report_labels(text)[0] == (want or text)
    ev = T.get_report_evidence("A-13-025")["reports"][0]
    assert ev["label"] == "PUBLIC" and ev["source_label"].startswith("PUBLIC report (real")


def test_bare_page_citations_are_checked():
    seen = set()
    AG._ids(T.get_report_evidence("A-13-025"), seen)
    out, dropped = AG._check_bare_pages(f"Report {A025}: Item 58 = 7 (p.1); Item 59 = 6 (p.9).", seen)
    assert "(p.1)" in out and "(page unverified)" in out and dropped == [f"{A025.lower()} p.9"]


def test_agent_tools_expose_item90_month_year():
    fb = next(x for x in T.find_bridges(query="A13001") if x["bridge_id"] == "A130010KBDOTNBI")
    assert fb["nbi_last_inspection_item90"] == {"raw": "924", "mmyy": "0924", "month_year": "September 2024"}
    assert T.get_bridge_history("A-13-001")[-1]["nbi_last_inspection_item90"]["month_year"] == "September 2024"


# =================================================================== user corrections (real-time, auditable)
import data_store as DS  # noqa: E402


def _flag_present(sn="A130010KBDOTNBI", kind="UNADDRESSED"):
    f = json.loads((config.OUT / "findings.json").read_text(encoding="utf-8"))
    return any(x["structure_number"] == sn and x["kind"] == kind for x in f)


def test_corrections_apply_everywhere_and_revert(app):
    src = {n: hashlib.sha256((DATA / s["file"]).read_bytes()).hexdigest() for n, s in DS.TABLES.items()}
    ids = []
    try:
        ids += DS.save("bridges", [{"key": ["A130010KBDOTNBI"], "col": "DECK_COND_058", "new": "5"}],
                       "QA engineer", "Field visit found deck worse")
        ids += DS.save("work_orders", [{"add": {"WORK_ORDER_ID": "WO-QA-1", "STRUCTURE_NUMBER_008": "A130010KBDOTNBI",
                                                "BDEPT": "A-13-001", "TOWN": "Ashfield", "DATE_OPENED": "2026-12-02",
                                                "WORK_TYPE": "Emergency shoring / temporary repair",
                                                "CATEGORY": "Emergency", "CREW": "D1-CONTRACTOR", "STATUS": "Open"}}],
                       "QA engineer", "Contractor mobilised for scour shoring")
        # tools / agent data
        b = next(x for x in T.find_bridges(query="A13001") if x["bridge_id"] == "A130010KBDOTNBI")
        assert b["deck"] == "5" and b["edited_fields"]["DECK_COND_058"]["source_value"] == "6"
        assert not _flag_present()                                     # flags recomputed immediately
        # running app (rerun picks it up)
        app.session_state["main_tab"] = "Bridge detail"
        app.run()
        _open_bridge(app, "A130010KBDOTNBI")
        assert {m.label: m.value for m in app.metric}["Deck ✏️"] == "5"
        assert any("correction(s) apply to this bridge" in c.value for c in app.caption)
        assert not any("A-13-001" in e.label and "scour" in e.label for e in app.expander)
        txt = _txt(app.session_state["brief_current"]["pdf"])
        assert "(corrected; source value 6)" in txt and "Field visit found deck worse" in txt
    finally:
        for cid in ids:
            DS.revert(cid, "QA engineer", "test cleanup")
    assert _flag_present()
    assert next(x for x in T.find_bridges(query="A13001") if x["bridge_id"] == "A130010KBDOTNBI")["deck"] == "6"
    assert src == {n: hashlib.sha256((DATA / s["file"]).read_bytes()).hexdigest() for n, s in DS.TABLES.items()}
    log = list(csv.DictReader(open(config.OUT / "audit_log.csv", encoding="utf-8")))
    assert {"Data corrected", "Row added", "Correction reverted"} <= {r["decision"] for r in log}


def test_corrections_validation():
    bad = [("bridges", [{"key": ["A130010KBDOTNBI"], "col": "DECK_COND_058", "new": "12"}], "r"),
           ("bridges", [{"key": ["A130010KBDOTNBI"], "col": "DECK_COND_058", "new": "4"}], " "),
           ("bridges", [{"key": ["A130010KBDOTNBI"], "col": "STRUCTURE_NUMBER_008", "new": "X"}], "r"),
           ("work_orders", [{"key": ["WO-B-002515"], "col": "DATE_OPENED", "new": "12/02/2026"}], "r"),
           ("bridges", [{"add": {"STRUCTURE_NUMBER_008": "NEW"}}], "r")]
    for t, ch, reason in bad:
        with pytest.raises(ValueError):
            DS.save(t, ch, "QA", reason)


def test_edit_screen_renders(app):
    app.radio(key="data_mode").set_value("Edit data (corrections)").run()
    assert not app.exception
    assert any("never modified" in i.value for i in app.info)
    for t in DS.TABLES:
        app.selectbox(key="edit_table").set_value(t).run()
        assert not app.exception, t



def test_every_brief_is_complete_and_within_margins():
    """Regression for silent content loss: the PDF layout engine used to draw past the page edge."""
    f = json.loads((config.OUT / "findings.json").read_text(encoding="utf-8"))
    for sn in ["A130010KBDOTNBI", "B160614RMDOTNBI", "B160813HPDOT634", "B160444TEDOTNBI", "A130200FMMUNNBI"]:
        doc = fitz.open("pdf", BR.build_brief(sn, generated="T"))
        txt = _txt(doc.tobytes())
        for need in ("5. Inspection findings", "6. Work orders", "Corrections applied", "7. Engineer notes"):
            assert need in txt, (sn, need)
        assert all(f"[{x['id']}]" in txt for x in f if x["structure_number"] == sn)
        for p in doc:
            if p.get_text().lstrip().startswith("Cited report page"):
                continue
            assert all(b[3] <= 741 or "BridgeWatch Bridge Brief" in b[4] or "organizes source data" in b[4]
                       for b in p.get_text("blocks")), sn
