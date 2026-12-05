"""Paths and constants shared by every module."""
import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Load XAI_API_KEY etc. from a local .env (never committed).
_env = ROOT / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"'))
DATA = ROOT.parent / "Grokathon" / "data" / "bridges"
DOCS = DATA / "docs"
# BRIDGEWATCH_OUT lets tests use a separate copy of app-created data.
OUT = Path(os.environ.get("BRIDGEWATCH_OUT", ROOT / "out"))
OUT.mkdir(exist_ok=True)

REPORT_DIRS = {
    "current": DOCS / "SIMULATED_inspection_reports",
    "prior": DOCS / "SIMULATED_inspection_reports_prior",
    "scanned": DOCS / "SIMULATED_scanned",
    "public": DOCS / "PUBLIC_inspection_reports",
}

# "Today" for the demo. All follow-up deadlines are measured against this.
AS_OF = date(2026, 12, 5)

# Report legend: Immediate = act now; ASAP = within weeks; Prioritize = next
# maintenance cycle; Schedule = routine. Converted to days for the overdue check.
# Immediate/Critical: MassDOT Bridge Inspection Handbook 4.7.3 - follow-up "no later
# than one month after the report of Critical Deficiency".
URGENCY_DAYS = {"Immediate": 30, "ASAP": 60, "Prioritize": 365, "Schedule": None}
CRITICAL_FOLLOWUP_DAYS = 30

# Urgency the legend implies for each severity. A mismatch is a QA flag.
EXPECTED_URGENCY = {
    "Critical": "Immediate",
    "Severe": "ASAP",
    "Moderate": "Prioritize",
    "Minor": "Schedule",
}
URGENCY_RANK = {"Immediate": 0, "ASAP": 1, "Prioritize": 2, "Schedule": 3}
SEVERITY_RANK = {"Critical": 0, "Severe": 1, "Moderate": 2, "Minor": 3}

# Inspectors agree within +/-1 NBI point (BridgeEQA, FHWA studies), so only a
# gap of 2 or more is treated as a real disagreement.
RATING_TOLERANCE = 1

COMPONENTS = {"58": "Deck", "59": "Superstructure", "60": "Substructure",
              "61": "Channel", "62": "Culvert"}
NBI_COLS = {"58": "DECK_COND_058", "59": "SUPERSTRUCTURE_COND_059",
            "60": "SUBSTRUCTURE_COND_060", "61": "CHANNEL_COND_061",
            "62": "CULVERT_COND_062"}
