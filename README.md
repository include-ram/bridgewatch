# BridgeWatch

**Grok Bot Hackathon: Massachusetts Infrastructure — Bridges track (Dec 5, 2026)**

We help bridge engineers at MassDOT find dangerous bridge problems that nobody fixed, by using Grok to read inspection reports, check them against repair records, and show a ranked to-do list that an engineer approves.

> Hackathon exercise on public and simulated data. Simulated findings are not real conditions of real bridges.

## The problem

Bridge inspectors write a lot of reports, and engineers don't have time to read them all. Serious problems get missed. In the hackathon data we found a beam with 100% flange section loss whose only follow-up work was graffiti cleaning, and a flood-damaged bridge with no repair months later.

## What it does

1. **Reads every report** (`extract.py`). The report template is parsed with rules, and every rating and deficiency keeps its page number. Scanned reports with no text layer go to Grok vision.
2. **Checks it** (`checks.py`). Rules, not the LLM, decide every flag:
   - **Not acted on:** an Immediate or ASAP finding is past due and there is no matching work order or project. A deck sweep doesn't count as fixing a beam.
   - **Report vs inventory:** the report rating differs from NBI 2025 by 2 or more points. Inspectors agree within ±1, so a bigger gap means the inventory is stale.
   - **Rapid decline:** a rating drops 2 or more points since the prior cycle, or between a routine and a special inspection.
   - **Load posting missing:** a re-rating says the bridge must be posted, but NBI Item 41 says it is open with no restriction.
   - **Report QA:** the severity and urgency labels don't match the report's own legend, or a poor bridge stays on a 24-month inspection cycle.
3. **Plans the fix.** It picks a crew by skill and winter restrictions, and prices the work from real 2026 MassDOT bid prices (`DERIVED_unit_costs.csv`), citing the contract.
4. **Grok briefs and drafts** (`grok.py`). It writes a plain-English briefing with citations and drafts the **Critical Deficiency Activity Log** (MassDOT Bridge Inspection Handbook §4.7.1). Every draft is labelled as a draft.
5. **An engineer decides** (`app.py`). They approve, reject or send for a field check. Every decision goes to an audit log with the evidence and the AI model used.

## Results on the hackathon data

- 90 reports parsed (61 current + 29 prior), 383 deficiencies, 0 parse gaps
- 14 act-now flags, including:
  - B-16-061: 100% flange loss, no structural follow-up
  - A-13-001: post-flood scour, Immediate, 113 days overdue
  - B-16-081: load posting required, not posted
  - W-09-009: culvert rated 3 in the report vs 7 in NBI
  - C-20-004: 3 Immediate structural findings, 659 days overdue

## Run

```bash
git clone https://github.com/Enlaye/Grokathon ../Grokathon   # hackathon data
pip install -r requirements.txt
echo XAI_API_KEY=xai-... > .env       # optional; without it, rules run and drafts use templates
python extract.py && python checks.py
streamlit run app.py
```

## Why a public owner can adopt it

- **Human sign-off** on every action. The AI never decides a flag.
- **Every flag cites evidence:** report file and page, plus the dataset row it was checked against.
- **Exportable audit log** (CSV).
- **Runs locally.** Only text or images of the report being drafted are sent to the model.
- **Fits existing process:** MassDOT's Critical Deficiency form, NBI items and crew calendars.

## References

- BridgeEQA (Varghese et al., 2025): Grok 4 Fast on bridge inspection, with ±1 rating agreement as the metric.
- Zhang et al. (2024): hybrid rule-based and LLM extraction of inspection reports.
- LLM-powered report-driven Markov modelling for bridge maintenance (NeurIPS 2025 UrbanAI workshop).
