"""Question loop: the model picks tools, Python runs them, max 4 steps.

Native tool calling first; if the model/endpoint doesn't return tool calls,
fall back to a JSON router ({"tool": ..., "args": {...}}). Any finding id the
final answer cites that no tool returned is dropped, so invented findings
can't be displayed.
"""
import json
import re
from typing import Optional

from pydantic import BaseModel

import llm
from tools import TOOL_SPECS, TOOLS

MAX_STEPS = 4

SYSTEM = """You are BridgeWatch, an assistant for MassDOT bridge engineers and town public-works staff.
Answer ONLY from tool results. Call tools to get facts; never invent bridges, findings, dates or numbers.
Cite finding ids like [F012] or work order ids like [WO-B-002041] for every claim.
Say "no matching <element> work order found in this dataset" rather than "unaddressed" or "no work was done".
A related work order (same bridge, different repair) is not a matching one; never present it as a response.
Keep each claim's source label (SIMULATED report, SIMULATED work order, DERIVED NBI) next to the claim.
Use condition labels exactly as printed (e.g. 4 POOR, 3 SERIOUS); never label a number yourself.
NBI Item 90 dates are month/year only (e.g. September 2024); never add a day.
Never say a bridge is safe or unsafe and never assign a rating; you summarize evidence for a human.
Sources are separate. What an inspection REPORT says comes only from get_report_evidence or
get_report_findings; cite it as (file.pdf p.N). NBI history (get_bridge_history) is a DERIVED inventory
record: label it "NBI" and never present it as what a report says. If report retrieval returns
not_found, say so first, then (optionally) give NBI values labelled as NBI.
Bridge ids can be given as B-16-061, B-16-061 4RM or A13025-0FJ-MUN-NBI. Keep the final answer under 150 words."""

CITE_RE = re.compile(r"([\w\-.]+\.pdf)\W{0,4}(?:p\.|pp\.|page)\s*(\d+)", re.I)


class Route(BaseModel):
    tool: Optional[str] = None
    args: dict = {}
    answer: Optional[str] = None


def _run_tool(name, args):
    fn = TOOLS.get(name)
    if not fn:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**{k: v for k, v in (args or {}).items() if v not in (None, "")})
    except TypeError as e:
        return {"error": f"bad arguments: {e}"}


def _ids(obj, acc, file=None):
    """Collect ids and (file, page) pairs that tools actually returned."""
    if isinstance(obj, dict):
        file = obj.get("file") or obj.get("report") or file
        if file and isinstance(obj.get("page"), int):
            acc.add((str(file).lower(), obj["page"]))
        for k, v in obj.items():
            if k in ("finding_id", "work_order_id", "bridge_id") and isinstance(v, str):
                acc.add(v)
            _ids(v, acc, file)
    elif isinstance(obj, list):
        for x in obj:
            _ids(x, acc, file)
    return acc


def ask(question: str, on_step=None) -> dict:
    """Returns {"answer", "steps": [{"tool","args","n_rows","result"}], "cited": [...], "dropped": [...]}"""
    if not llm.available():
        return {"answer": "Offline mode: no model connected. Use the queue and bridge pages.",
                "steps": [], "cited": [], "dropped": []}
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    steps, seen = [], set()
    native = llm.PROVIDER != "claude_cli"  # claude CLI: use the JSON router
    for _ in range(MAX_STEPS):
        if native:
            try:
                r = llm._client().chat.completions.create(
                    model=llm.MODEL, messages=msgs, tools=TOOL_SPECS, temperature=0,
                    max_tokens=1500, extra_body={"think": False} if "11434" in llm.BASE_URL else None)
                m = r.choices[0].message
            except Exception:  # noqa: BLE001  endpoint without tool support
                native = False
                continue
            if not m.tool_calls:
                answer = llm._clean(m.content)
                break
            msgs.append({"role": "assistant", "content": m.content or "",
                         "tool_calls": [tc.model_dump() for tc in m.tool_calls]})
            for tc in m.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                res = _run_tool(tc.function.name, args)
                _ids(res, seen)
                step = {"tool": tc.function.name, "args": args,
                        "n_rows": len(res) if isinstance(res, list) else 1, "result": res}
                steps.append(step)
                if on_step:
                    on_step(step)
                msgs.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(res, default=str)[:12000]})
        else:  # JSON router fallback
            names = ", ".join(t["function"]["name"] + str(list(t["function"]["parameters"]["properties"]))
                              for t in TOOL_SPECS)
            out = llm.chat(msgs + [{"role": "user", "content":
                    f"Reply JSON only: either {{\"tool\": name, \"args\": {{...}}}} to call one of [{names}], "
                    "or {\"answer\": \"...\"} when you can answer from the results so far."}], Route)
            route = out["data"]
            if route is None or route.answer or not route.tool:
                answer = route.answer if route else "I could not answer from the data."
                break
            res = _run_tool(route.tool, route.args)
            _ids(res, seen)
            step = {"tool": route.tool, "args": route.args,
                    "n_rows": len(res) if isinstance(res, list) else 1, "result": res}
            steps.append(step)
            if on_step:
                on_step(step)
            msgs.append({"role": "user", "content": f"Result of {route.tool}: "
                         + json.dumps(res, default=str)[:12000]})
    else:
        out = llm.chat(msgs + [{"role": "user", "content": "Write the final answer now from the results."}])
        answer = out["text"] or "I could not answer within 4 steps."

    cited = list(dict.fromkeys(re.findall(r"\[((?:F\d{3})|(?:WO-[A-Z]-\d+)|(?:P:[^\]]+))\]", answer)))
    dropped = [c for c in cited if c not in seen]
    for c in dropped:
        answer = answer.replace(f"[{c}]", "[unverified id removed]")
    # Report citations must match a (file, page) a tool actually returned.
    page_cites = []
    for m in CITE_RE.finditer(answer):
        pair = (m.group(1).lower(), int(m.group(2)))
        if pair in seen:
            page_cites.append(f"{m.group(1)} p.{m.group(2)}")
        else:
            dropped.append(m.group(0))
            answer = answer.replace(m.group(0), "[unverified report citation removed]")
    return {"answer": answer, "steps": steps, "cited": [c for c in cited if c in seen],
            "page_cites": page_cites, "dropped": dropped}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Which Western Mass bridges have findings with no matching work order?"
    res = ask(q, on_step=lambda s: print(f"-> {s['tool']}({s['args']}) {s['n_rows']} rows"))
    print(res["answer"])
    print("cited:", res["cited"], "dropped:", res["dropped"])
