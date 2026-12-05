"""Test isolation: app-created data goes to a temp copy of out/; model = local Ollama only.

Set before any app module is imported, so config.OUT and llm settings pick it up.
The original dataset (Grokathon/data/bridges) is only read.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_tmp = Path(tempfile.mkdtemp(prefix="bw_qa_out_"))
for name in ("findings.json", "reports.json", "bridgewatch.sqlite", "report_index.json", "split.json"):
    src = ROOT / "out" / name
    if src.exists():
        shutil.copy2(src, _tmp / name)
os.environ["BRIDGEWATCH_OUT"] = str(_tmp)
# QA constraint: no external model services. Local Ollama + qwen3.5:9b only.
os.environ["LLM_PROVIDER"] = "openai_compatible"
os.environ["LLM_BASE_URL"] = "http://localhost:11434/v1"
os.environ["LLM_MODEL"] = "qwen3.5:9b"
os.environ["LLM_API_KEY"] = "ollama"

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def out_dir():
    return _tmp
