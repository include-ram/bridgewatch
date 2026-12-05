"""Measured timings and memory for the QA report. Run in a fresh process:
    python tests/perf_qa.py
Uses a temporary output dir and local Ollama settings (no external services)."""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp(prefix="bw_perf_"))
for n in ("findings.json", "reports.json", "bridgewatch.sqlite", "split.json"):
    if (ROOT / "out" / n).exists():
        shutil.copy2(ROOT / "out" / n, tmp / n)
os.environ.update(BRIDGEWATCH_OUT=str(tmp), LLM_PROVIDER="openai_compatible",
                  LLM_BASE_URL="http://localhost:11434/v1", LLM_MODEL="qwen3.5:9b", LLM_API_KEY="ollama")
sys.path.insert(0, str(ROOT))
import psutil  # noqa: E402

P = psutil.Process()
res = []


def t(label, fn, n=1):
    times = []
    out = None
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000)
    res.append((label, times))
    return out


t("import app modules (config, tools, report_index, llm)", lambda: __import__("tools") and __import__("report_index") and __import__("llm"))
import llm  # noqa: E402
import report_index as R  # noqa: E402
import tools as T  # noqa: E402

t("load bridges CSV (cold, first call)", lambda: T._bridges())
t("load rating history CSV (cold)", lambda: T._history())
t("load work orders CSV (cold)", lambda: T._wo())
t("bridge lookup find_bridges(town='Ashfield') warm x5", lambda: T.find_bridges(town="Ashfield"), 5)
t("resolve('A13025-0FJ-MUN-NBI') warm x5", lambda: T.resolve("A13025-0FJ-MUN-NBI"), 5)
t("get_bridge_history('A130010KBDOTNBI') warm x5", lambda: T.get_bridge_history("A130010KBDOTNBI"), 5)
t("report index BUILD over 109 PDFs (first, no cache)", lambda: R.index.__wrapped__(rebuild=True))
R.index.cache_clear()
t("report index load from cache file", lambda: R.index())
t("get_report_evidence('A-13-025') first call", lambda: T.get_report_evidence("A-13-025"))
t("get_report_evidence('A-13-025') repeat x5", lambda: T.get_report_evidence("A-13-025"), 5)
t("report page text (A-13-025 p.1) x5", lambda: R.page_text("ashfield_A-13-025_burton_hill_rd_2025.pdf", 1), 5)
t("cached extraction lookup get_report_findings('A-13-025') x5",
  lambda: T.get_report_findings(bridge_id="A-13-025", limit=200), 5)
import extract  # noqa: E402
t("rule extraction of all 100 simulated PDFs (extract.run)", lambda: extract.run())
t("Ollama endpoint ping (/v1/models) x3", lambda: llm.available(force=True), 3)
print("Ollama status:", llm.status())

from streamlit.testing.v1 import AppTest  # noqa: E402
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
t("app script first render (cold, AppTest)", lambda: at.run())
t("app script re-render (warm) x3", lambda: at.run(), 3)

print(f"\n{'operation':62s} {'first ms':>10s} {'median warm ms':>15s}")
for label, ts in res:
    warm = sorted(ts[1:])[len(ts[1:]) // 2] if len(ts) > 1 else None
    print(f"{label:62s} {ts[0]:10.1f} {('%.1f' % warm) if warm is not None else '-':>15s}")
mi = P.memory_info()
print(f"\nprocess RSS now: {mi.rss / 1e6:.0f} MB; peak working set: {getattr(mi, 'peak_wset', 0) / 1e6:.0f} MB")
shutil.rmtree(tmp, ignore_errors=True)
