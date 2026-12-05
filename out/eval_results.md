# BridgeWatch — evaluation (80/20 split by bridge)

**Setup.** 61 simulated inspection reports covering 60 bridges. The split is made **by bridge**
(seed 42), so no bridge appears in both sets: 48 train bridges (49 reports) and 12 test
bridges (12 reports). The split is saved in `out/split.json`. The LLM is not fine-tuned. The
train split is used only to choose few-shot / calibration examples and to compare prompt
variants. The test split was scored after the configuration was chosen. Model: Claude Sonnet
5.5 via the local Claude Code CLI (`llm.py`, provider `claude_cli`). Reproduce with `eval.py`.

**Ground truth.** Each report's own deficiency table (read exactly by the rule parser) and its
recorded NBI 0–9 ratings.

## 1. Finding extraction

| Test split (12 reports, 61 findings) | Recall | Precision | Severity | Urgency | Quantity | Quotes verified | Invented severity |
|---|---|---|---|---|---|---|---|
| Full report text (table + narrative) | 100% | 100% | 100% | 100% | 100% | 100% | 0 |
| **Narrative only** (table hidden, like real reports) | **100%** | **98.4%** | n/a* | n/a* | **100%** | **100%** | **0** |

\* The narrative does not state severity or urgency. The model correctly left them null
(0 invented), as the design rule "report only what the source says" requires.
The one extra in the narrative run is a split finding ("Railing posts loose" taken out of
"Railing posts loose; section collision-damaged"). Its quote is verified on the page, so it
is not a hallucination.

Dev (12 train reports): zero-shot and few-shot both scored 100%, so the simpler zero-shot
prompt was kept.

Real public reports (no answer key, so this measures quote grounding only): 427 findings from
42 narrative pages of the 9 real reports. **427/427 evidence quotes verified** on the stated page
(rapidfuzz partial ratio ≥ 88).

## 2. Rating from report text (BridgeEQA ±1 metric)

The model reads only the report's words about a component and says which FHWA definition they
match. It never changes a rating.

| | Ratings | Exact | Within ±1 | Mean bias | False alarms (2+ pt gaps) |
|---|---|---|---|---|---|
| Dev (train), baseline prompt | 51 | 62.7% | 82.4% | −0.59 | 9 |
| Dev (train), **calibrated** (train examples) | 51 | 96.1% | 100% | −0.04 | 0 |
| **Test**, baseline prompt | 37 | 78.4% | 91.9% | −0.32 | 3 |
| **Test, calibrated** | **37** | **97.3%** | **100%** | **−0.03** | **0** |

**Sensitivity check.** Calibration alone pulled B-16-061 (100% bottom-flange section loss, "load
path compromised", rated 5) to 4, which is only 1 point off, so the ±1 rule would no longer flag
it. B-16-061 is a train bridge, and from it we added a second flag rule: **the words describe
Poor (≤4) while the rating is Fair or better (≥5)**. Crossing that line changes a bridge's
Poor classification. On the test split this rule adds **0 false alarms**, and it restores the
B-16-061 catch.

**Final rule in production:** flag when (recorded − text-implied ≥ 2) OR (text-implied ≤ 4 AND
recorded ≥ 5). A human reviews every flag, and the rating itself is never changed.

## Limits

- Simulated reports follow one template, so extraction is easier than on varied real reports.
  The real public reports have no answer key; we verify their quotes only.
- 12 test bridges is a small sample. Treat the percentages as indicative.
- Vision on the 10 scanned reports was not evaluated in this run.
