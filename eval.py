"""80/20 evaluation of the AI layer (split by bridge, so no leakage).

We do not train the LLM. The 80% TRAIN split is used only to pick few-shot
examples and choose between prompt variants; the 20% TEST split is scored once.

Ground truth = the report's own deficiency table (parsed exactly by the rule
parser) and the recorded NBI 0-9 ratings.

  python eval.py split              # make out/split.json
  python eval.py extract-dev  N     # compare prompt variants on N train reports
  python eval.py extract-test VAR   # score chosen variant on all test reports
  python eval.py rating             # rating-from-text: exact / +-1 by split
  python eval.py report             # write out/eval_results.md
"""
import json
import random
import re
import sys
import time

import fitz
from rapidfuzz import fuzz

import llm
from config import OUT
from extract_llm import EXTRACT_SYSTEM, PageFindings, db, verify_quote

SEED = 42
RES = OUT / "eval_results.json"


def load_reports():
    reps = json.loads((OUT / "reports.json").read_text(encoding="utf-8"))
    return [r for r in reps if r["source"] == "current" and r.get("has_text")]


def make_split():
    reps = load_reports()
    bridges = sorted({(r["bdept"], r["bin"]) for r in reps})
    random.Random(SEED).shuffle(bridges)
    n_test = round(len(bridges) * 0.2)
    test = {f"{b} {i}" for b, i in bridges[:n_test]}
    split = {r["file"]: ("test" if f"{r['bdept']} {r['bin']}" in test else "train") for r in reps}
    (OUT / "split.json").write_text(json.dumps(split, indent=1))
    n = {s: sum(v == s for v in split.values()) for s in ("train", "test")}
    print(f"{len(bridges)} bridges -> {len(bridges) - n_test} train / {n_test} test bridges; reports {n}")
    return split


def get_split():
    p = OUT / "split.json"
    return json.loads(p.read_text()) if p.exists() else make_split()


# ------------------------------------------------------------------ extraction
def norm_el(s):
    s = (s or "").lower().replace("beams/girders", "beam girder").replace("/", " ")
    return re.sub(r"s\b", "", re.sub(r"[^a-z ]", " ", s)).strip()


def norm_qty(s):
    m = re.search(r"([\d,.]+)\s*([a-z]+)", (s or "").lower())
    return (float(m.group(1).replace(",", "")), m.group(2)[:2]) if m else None


def report_text(path):
    d = fitz.open(path)
    return "\n".join(d[i].get_text() for i in range(min(2, len(d))))


def gold_json(rep):
    comp = {"DECK": "deck", "SUPER": "superstructure", "SUB": "substructure", "CHANNEL": "channel",
            "CULVERT": "culvert"}
    return {"findings": [{"component": comp.get(d["component"], "other"), "element": d["element"],
                          "defect": None, "location": None, "quantity": d["qty"],
                          "observed_condition": d["description"], "severity_as_reported": d["severity"],
                          "urgency_as_reported": d["urgency"], "recommended_action_as_reported": None,
                          "evidence_quote": d["description"]} for d in rep["deficiencies"]],
            "missing_information": []}


def extract(text, variant, shots):
    msgs = [{"role": "system", "content": EXTRACT_SYSTEM +
             "\nThe page may contain a DEFICIENCY SUMMARY table flattened to one cell per line "
             "(#, COMPONENT / ELEMENT, DESCRIPTION, QTY, SEVERITY, URGENCY). Extract one finding per "
             "table row; copy severity and urgency exactly as printed."}]
    if variant == "fewshot":
        for rep in shots:
            msgs += [{"role": "user", "content": "Report text:\n" + report_text(rep["path"])[:7000]},
                     {"role": "assistant", "content": json.dumps(gold_json(rep))}]
    msgs.append({"role": "user", "content": "Report text:\n" + text[:7000]})
    return llm.chat(msgs, PageFindings, max_tokens=4000)


def score(rep, pred, text):
    gold = rep["deficiencies"]
    # Global best-first matching: a pair matches on description OR element name.
    pairs = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            s_el = fuzz.token_set_ratio(norm_el(g["element"]), norm_el(p.element or ""))
            s_desc = fuzz.token_set_ratio(g["description"].lower(), (p.observed_condition or "").lower())
            same_qty = norm_qty(p.quantity) == norm_qty(g["qty"])
            pairs.append((max(s_desc, s_el if same_qty else 0), gi, pi))
    used_g, used_p, matched = set(), set(), []
    for s, gi, pi in sorted(pairs, reverse=True):
        if s >= 70 and gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            matched.append((gold[gi], pred[pi]))
    m = len(matched)
    return {
        "gold": len(gold), "pred": len(pred), "matched": m,
        "invented_severity": sum(bool(p.severity_as_reported) for p in pred) if "SEVERITY" not in text else 0,
        "unmatched_pred": [p.observed_condition for i, p in enumerate(pred) if i not in used_p],
        "missed_gold": [g["description"] for i, g in enumerate(gold) if i not in used_g],
        "severity_ok": sum((p.severity_as_reported or "").strip().lower() == g["severity"].lower() for g, p in matched),
        "urgency_ok": sum((p.urgency_as_reported or "").strip().lower() == g["urgency"].lower() for g, p in matched),
        "qty_ok": sum(norm_qty(p.quantity) == norm_qty(g["qty"]) for g, p in matched),
        "quotes_verified": sum(verify_quote(p.evidence_quote, text) >= 88 for p in pred),
    }


def run_extract(files, variant, shots, tag):
    reps = {r["file"]: r for r in load_reports()}
    results = json.loads(RES.read_text()) if RES.exists() else {}
    results.setdefault(tag, {})
    for f in files:
        if f in results[tag]:
            continue
        rep = reps[f]
        # "narrative": hide the deficiency table, give only the free-text REMARKS
        # (like real public reports). Severity/urgency are not stated there.
        text = rep.get("remarks", "") if variant == "narrative" else report_text(rep["path"])
        t0 = time.time()
        out = extract(text, "zeroshot" if variant == "narrative" else variant, shots)
        if out["data"] is None:
            results[tag][f] = {"error": out["error"][:200], "gold": len(rep["deficiencies"])}
        else:
            results[tag][f] = score(rep, out["data"].findings, text) | {"secs": round(time.time() - t0, 1)}
        RES.write_text(json.dumps(results, indent=1))
        print(f"  {tag} {f[:34]}: {results[tag][f]}", file=sys.stderr)
    return results[tag]


def summarize(rows):
    rows = [r for r in rows.values()]
    ok = [r for r in rows if "error" not in r]
    G = sum(r["gold"] for r in rows)
    P = sum(r["pred"] for r in ok)
    M = sum(r["matched"] for r in ok)
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    return {"reports": len(rows), "errors": len(rows) - len(ok), "gold_findings": G,
            "recall": pct(M, G), "precision": pct(M, P),
            "severity_acc": pct(sum(r["severity_ok"] for r in ok), M),
            "urgency_acc": pct(sum(r["urgency_ok"] for r in ok), M),
            "quantity_acc": pct(sum(r["qty_ok"] for r in ok), M),
            "quotes_verified": pct(sum(r["quotes_verified"] for r in ok), P),
            "invented_severity": sum(r.get("invented_severity", 0) for r in ok)}


def shots_from_train(split, k=1):
    reps = [r for r in load_reports() if split[r["file"]] == "train" and 4 <= len(r["deficiencies"]) <= 6]
    random.Random(SEED).shuffle(reps)
    return reps[:k]


# ------------------------------------------------------------------ rating from text
def rating_eval(split):
    con = db()
    rows = con.execute("SELECT report, item, recorded, implied FROM rating_checks").fetchall()
    out = {}
    for s in ("train", "test"):
        r = [x for x in rows if split.get(x[0]) == s and x[2].isdigit()]
        n = len(r)
        exact = sum(int(x[2]) == x[3] for x in r)
        pm1 = sum(abs(int(x[2]) - x[3]) <= 1 for x in r)
        gaps = [(x[0], x[1], x[2], x[3]) for x in r if abs(int(x[2]) - x[3]) >= 2]
        out[s] = {"n": n, "exact": f"{100 * exact / n:.1f}%" if n else "-",
                  "within_1": f"{100 * pm1 / n:.1f}%" if n else "-", "gaps_2plus": gaps}
    return out


if __name__ == "__main__" and sys.argv[1] not in ("rating-dev", "rating-test"):
    cmd = sys.argv[1]
    if cmd == "split":
        make_split()
        sys.exit()
    split = get_split()
    if cmd == "extract-dev":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
        shots = shots_from_train(split)
        pool = [f for f, s in split.items() if s == "train" and f not in {x["file"] for x in shots}]
        random.Random(SEED + 1).shuffle(pool)
        dev = pool[:n]
        for v in ("zeroshot", "fewshot"):
            res = run_extract(dev, v, shots, f"dev_{v}")
            print(v, summarize({k: res[k] for k in dev}))
    elif cmd == "extract-test":
        v = sys.argv[2]
        shots = shots_from_train(split)
        test = [f for f, s in split.items() if s == "test"]
        res = run_extract(test, v, shots, f"test_{v}")
        print("TEST", v, summarize({k: res[k] for k in test}))
    elif cmd == "rating":
        print(json.dumps(rating_eval(split), indent=1))


# ------------------------------------------------------------------ rating calibration (train -> test)
from extract_llm import COMP_WORDS, RatingCheck  # noqa: E402
from vocab import ITEM_SCOPE, ratings_text  # noqa: E402


def item_text(rep, item):
    text = rep.get("remarks", "") + " " + " ".join(x["text"] for x in rep["recommendations"])
    sents = [s for s in re.split(r"(?<=[.;])\s+", text) if any(w.lower() in s.lower() for w in COMP_WORDS[item])]
    return " ".join(sents)


def calib_examples(split, k=8):
    """Train-only examples: (component text, recorded rating) - how inspectors use the scale."""
    pool = []
    for r in load_reports():
        if split[r["file"]] != "train":
            continue
        for item, rr in r["ratings"].items():
            t = item_text(r, item)
            if rr["value"].isdigit() and t:
                pool.append((item, t[:500], int(rr["value"])))
    random.Random(SEED).shuffle(pool)
    by = {}
    for ex in pool:  # spread over ratings 3..7
        by.setdefault(ex[2], []).append(ex)
    out = []
    while len(out) < k and any(by.values()):
        for v in sorted(by):
            if by[v] and len(out) < k:
                out.append(by[v].pop())
    return out


def rate(item, text, variant, examples):
    sysmsg = ("You compare an inspection report's words with the FHWA condition rating scale. Judge only "
              "from the text; quote the decisive words exactly. Return JSON only.\n\nFHWA General Condition "
              "Ratings:\n" + ratings_text())
    if variant == "calibrated":
        sysmsg += ("\n\nCalibration: MassDOT inspectors rate the WHOLE component. An explicit overall statement "
                   "('Overall the deck is in satisfactory condition') is the inspector's judgement; localized "
                   "defects with modest quantities usually stay within one point of it. Go lower only when the "
                   "text describes loss of capacity: section loss through a primary member, perforation, "
                   "undermining of a footing, load path compromised, voids, or posting/closure needs.\n"
                   "Examples from other MassDOT reports (text -> recorded rating):\n"
                   + "\n".join(f"- item {i}: \"{t}\" -> {v}" for i, t, v in examples))
    msgs = [{"role": "system", "content": sysmsg},
            {"role": "user", "content": f"NBI item {item} covers: {ITEM_SCOPE[item]}.\nReport text:\n{text[:4000]}\n\n"
                                        "Which rating (0-9) does the TEXT describe?"}]
    return llm.chat(msgs, RatingCheck, max_tokens=800)


def run_rating(files, variant, examples, tag):
    reps = {r["file"]: r for r in load_reports()}
    results = json.loads(RES.read_text()) if RES.exists() else {}
    results.setdefault(tag, {})
    for f in files:
        rep = reps[f]
        for item, rr in rep["ratings"].items():
            key = f"{f}|{item}"
            t = item_text(rep, item)
            if key in results[tag] or not rr["value"].isdigit() or not t:
                continue
            out = rate(item, t, variant, examples)
            if out["data"]:
                results[tag][key] = {"recorded": int(rr["value"]), "implied": out["data"].implied_rating}
                RES.write_text(json.dumps(results, indent=1))
    rows = list(results[tag].values())
    n = len(rows)
    return {"n": n, "exact": f"{100 * sum(r['recorded'] == r['implied'] for r in rows) / n:.1f}%",
            "within_1": f"{100 * sum(abs(r['recorded'] - r['implied']) <= 1 for r in rows) / n:.1f}%",
            "gaps_2plus": [k for k, r in results[tag].items() if abs(r['recorded'] - r['implied']) >= 2],
            "mean_bias": round(sum(r['implied'] - r['recorded'] for r in rows) / n, 2)}


if __name__ == "__main__" and sys.argv[1] in ("rating-dev", "rating-test"):
    split = get_split()
    ex = calib_examples(split)
    ex_files = set()
    if sys.argv[1] == "rating-dev":
        dev = [f for f, s in split.items() if s == "train"]
        random.Random(SEED + 2).shuffle(dev)
        dev = dev[:15]
        for v in ("baseline", "calibrated"):
            print(v, json.dumps(run_rating(dev, v, ex, f"rdev_{v}")))
    else:
        v = sys.argv[2]
        test = [f for f, s in split.items() if s == "test"]
        print("TEST", v, json.dumps(run_rating(test, v, ex, f"rtest_{v}")))
