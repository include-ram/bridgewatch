# BridgeWatch

**Grok Bot Hackathon: Massachusetts Infrastructure — Bridges track (Dec 5, 2026)**

BridgeWatch helps MassDOT bridge engineers find serious bridge problems that nobody acted on. It reads
inspection reports, checks them against repair records and the official bridge inventory, and builds a
ranked list of cited actions. An engineer reviews and signs off on each one.

> Hackathon exercise on public and simulated data. Simulated findings are not real conditions of real
> bridges. BridgeWatch organizes source data for engineer review; it does not make safety determinations
> or assign ratings.

## The problem

Inspectors write more reports than engineers have time to read, so serious findings get missed.
MassDOT's own handbook (§4.7.3) requires follow-up on a critical deficiency within one month. In this
dataset, some critical findings have no matching repair after 600–1,000 days. One example is a beam
with 100% bottom-flange section loss whose only later work orders were graffiti removal and pothole
patching.

## What it does

| | |
|---|---|
| **Reads reports** | The simulated MassDOT-template reports are parsed with rules: ratings with their printed labels (e.g. *4 POOR*), the deficiency table, recommendations and the urgency legend, each with its page number. The 9 real public reports are read by an LLM, and every quote is checked against the page. Every PDF is indexed by the structure number printed in it. |
| **Checks** | **No matching work order** for urgent findings (related and matching work orders are shown separately) · **MassDOT 30-day critical follow-up** · **report vs NBI differences** (worded neutrally) · **rapid decline** since the prior report · **load posting missing** · **report QA** (labels that contradict the report's own legend) · **stated inspection interval** · **report words vs its own rating** (LLM cross-check; it only flags and never changes a rating). |
| **Ranks** | By priority tier, then by traffic × detour impact. |
| **Shows evidence** | Clicking any citation opens the PDF page with a yellow highlight. The highlight is placed only when the cited value or quote is confirmed at that spot on the page. NBI values open as database records, never as PDF evidence. |
| **Drafts** | The Critical Deficiency Activity Log (routed for MassDOT-owned vs municipal bridges, per BIH §4.7.1/4.7.2) and the §4.7.3 follow-up memo. Both can be edited, marked reviewed and exported. |
| **Bridge Brief** | A shareable PDF per bridge: summary, report vs NBI, history, findings, work orders, corrections and the engineer review, followed by the cited report pages with highlights. It updates when the data changes; the preview and the download are the same file. |
| **Asks** | An agent with 6 tools (Ask tab, plus a floating chat button on every page). Code-level guards remove any citation or finding ID that no tool returned, correct PUBLIC/SIMULATED labels, check page citations, never present NBI values as report contents, and never make safety claims. |
| **Edits** | Any value in the data tables can be corrected, and new work orders can be added. Each change records the source value, who, when and a required reason. Changes are audit-logged, can be reverted, and apply everywhere immediately. The provided dataset files are never modified. |
| **Signs off** | Every decision, review field, draft and correction goes to an exportable audit log. |

Source labels appear everywhere: 🟦 **PUBLIC** (real, published) · 🟩 **DERIVED** (built from public sources, e.g. NBI) · 🟧 **SIMULATED** (synthetic stand-ins for internal records).

## Results

| Check | Result |
|---|---|
| Reports parsed | 90 simulated reports (61 current + 29 prior), 383 deficiencies, 0 parse gaps; 427 findings from the 9 public reports, **427/427 quotes verified on the page** |
| Flags | 62, including 10 "act now" |
| **80/20 evaluation** (split by bridge; the 20% test bridges were unseen while tuning) | Extraction: **100% recall, 100% precision**, 100% correct severity, urgency and quantity. From narrative text only (no table): 100% recall, 98.4% precision, **0 invented severities** |
| Report words vs rating (test split) | **97.3% exact, 100% within ±1, 0 false alarms**, and B-16-061 is still caught. Details in `out/eval_results.md` |
| **Official NBI cross-check** | All **24,400** bridge-table values match FHWA's official MA 2025 file, and all **995** 2024 rating values match MA 2024 (`tests/nbi_crosscheck.py`) |
| Live agent test (Claude Sonnet 5.5) | 8/8 ground-truth questions answered correctly after fixes (report ratings with pages, report vs NBI, crew winter block, scour follow-up, unknown bridge, safety question, NBI inspection date) |
| Automated tests | **56 passing** (`python -m pytest tests`) |

## Run

```bash
# 1. data: the hackathon repo, cloned next to this folder
git clone https://github.com/Enlaye/Grokathon ../Grokathon

# 2. install
pip install -r requirements.txt          # add pytest to run the tests

# 3. choose a model in .env (copy .env.example). Without a model, everything except the AI features works.
#    a) Claude through a local Claude Code login (used for the demo):
#       LLM_PROVIDER=claude_cli
#       LLM_MODEL=claude-sonnet-5-5
#    b) local Ollama (OpenAI-compatible):
#       LLM_PROVIDER=openai_compatible
#       LLM_BASE_URL=http://localhost:11434/v1
#       LLM_MODEL=qwen3.5:9b
#       LLM_API_KEY=ollama
#    c) any other OpenAI-compatible endpoint (e.g. Grok/xAI): set LLM_BASE_URL, LLM_MODEL, LLM_API_KEY
#    d) offline: LLM_PROVIDER=none

# 4. run
streamlit run app.py
```

The generated data (`out/reports.json`, `out/findings.json`, `out/bridgewatch.sqlite`) is included,
so the app runs straight away. To rebuild it:

```bash
python extract.py                    # parse simulated reports (rules)
python report_index.py               # index all report PDFs
python extract_llm.py public         # LLM extraction of the 9 public reports (needs a model)
python extract_llm.py crosscheck     # words-vs-rating cross-check (needs a model)
python checks.py                     # flags
python eval.py split|extract-test zeroshot|rating-test calibrated   # 80/20 evaluation
```

## Code map

| File | Role |
|---|---|
| `app.py` | Streamlit UI: Queue · Bridge · Ask · Data |
| `extract.py`, `report_index.py` | Rule-based report parsing; PDF index and rating-table reader |
| `extract_llm.py`, `vocab.py` | LLM extraction with quote verification; bridge vocabulary and FHWA rating definitions |
| `checks.py` | All flags, ranking, crew fit and cost references |
| `evidence.py` | Locates and verifies cited values and quotes; renders highlights in memory |
| `brief.py` | Bridge Brief PDF |
| `llm.py`, `agent.py`, `tools.py`, `ai.py` | Model layer (Claude CLI / Ollama / OpenAI-compatible), agent loop, 6 tools, drafts |
| `data_store.py`, `review_store.py` | Corrections layer and audit log; review fields |
| `eval.py`, `tests/` | 80/20 evaluation, QA suite, NBI cross-check, performance script |

## Why a public owner can adopt it

- **Human sign-off** on every action. The model never decides a flag, a rating or a safety question.
- **Every claim is cited** to a report file and page or a dataset record, with its source label.
  Citations a tool didn't return are removed.
- **Auditable:** decisions, review fields, drafts and data corrections are logged with who, when and
  why; corrections are revertible and keep the source value.
- **Fits existing process:** MassDOT BIH §4.7 critical-deficiency forms and 30-day follow-up, NBI
  items and codes, the federal requirement to track critical findings to resolution (23 CFR 650.313).
- **Model-agnostic:** one setting switches between Claude, a local Ollama model or another
  OpenAI-compatible endpoint.

## Limits

- Most reports in the dataset are **simulated**. Real public reports exist only for a few Ashfield,
  Pittsfield and Plymouth bridges.
- **Local Ollama end-to-end has not been tested** with a real model (only with a stand-in). The demo
  runs on Claude, which sends questions and report text to Anthropic.
- **Scanned reports** (no text layer) need a vision model; vision extraction hasn't been evaluated.
- Work-order "matching" uses a finding-type → work-type mapping that an engineer should confirm.
- Simulated reports all use one template, so extraction accuracy on them is higher than on varied real
  reports.

## Research we built on

- **Hybrid extraction** (Zhang et al., 2024, PolyU/Tongji): rules for structured parts, the LLM for free text.
- **Ontology-guided prompting** (Cardiff): component → element → defect → location → quantity → action.
- **Text → condition rating** (UVA; Li et al.; Feng et al.): cross-check a report's words against its rating.
- **BridgeEQA** (Varghese et al., 2025): ±1 rating agreement as the metric, and evidence-cited answers.
