"""Cross-check BridgeWatch bridge data against the official FHWA NBI files (MA 2025, MA 2024).

Download first (public FHWA files):
  https://www.fhwa.dot.gov/bridge/nbi/2025/delimited/MA25.txt
  https://www.fhwa.dot.gov/bridge/nbi/2024/delimited/MA24.txt
Run:  python tests/nbi_crosscheck.py <folder with MA25.txt, MA24.txt> <bridgewatch folder>
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OFF = Path(sys.argv[1])            # downloaded official files
APP = Path(sys.argv[2])            # bridgewatch folder
DATA = APP.parent / "Grokathon" / "data" / "bridges"
sys.path.insert(0, str(APP))


def load_nbi(p):
    d = pd.read_csv(p, dtype=str, quotechar="'", low_memory=False)
    for c in d.columns:
        d[c] = d[c].str.strip()
    return d


off25, off24 = load_nbi(OFF / "MA25.txt"), load_nbi(OFF / "MA24.txt")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
print("== 1. official MA25.txt vs dataset stretch/PUBLIC_nbi_massachusetts_full_2025.txt")
print("   identical bytes:", sha(OFF / "MA25.txt") == sha(DATA / "stretch" / "PUBLIC_nbi_massachusetts_full_2025.txt"))
print(f"   official 2025 records: {len(off25)}, 2024 records: {len(off24)}")

app = pd.read_csv(DATA / "DERIVED_bridges.csv", dtype=str, low_memory=False)
for c in app.columns:
    app[c] = app[c].astype(str).str.strip().replace("nan", "")
print("\n== 2. DERIVED_bridges.csv (200 bridges) vs official 2025, all shared NBI fields")
o = off25.set_index("STRUCTURE_NUMBER_008")
missing = [s for s in app.STRUCTURE_NUMBER_008 if s not in o.index]
print("   bridges not found in official 2025:", missing or "none")
shared = [c for c in app.columns if c in off25.columns and c != "STRUCTURE_NUMBER_008"]


def norm(v):
    v = "" if pd.isna(v) else str(v).strip()
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return v


mism = {}
for _, r in app.iterrows():
    if r.STRUCTURE_NUMBER_008 not in o.index:
        continue
    orow = o.loc[r.STRUCTURE_NUMBER_008]
    for c in shared:
        if norm(r[c]) != norm(orow[c]):
            mism.setdefault(c, []).append((r.STRUCTURE_NUMBER_008, r[c], orow[c]))
print(f"   fields compared: {len(shared)} x {200 - len(missing)} bridges = {len(shared) * (200 - len(missing))} values")
print("   fields with any difference:", {k: len(v) for k, v in mism.items()} or "none")
for k, v in list(mism.items())[:6]:
    print(f"     {k}: e.g. {v[:3]}")
key = ["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CHANNEL_COND_061",
       "CULVERT_COND_062", "ADT_029", "OWNER_022", "OPEN_CLOSED_POSTED_041", "DATE_OF_INSPECT_090",
       "LAT_016", "LONG_017", "YEAR_BUILT_027", "DETOUR_KILOS_019"]
print("   key fields (ratings, ADT, owner, Item 41, Item 90, lat/long, year built, detour) all match:",
      not any(k in mism for k in key))

print("\n== 3. DERIVED_rating_history.csv year 2024 vs official MA24 (ratings 58-62)")
h = pd.read_csv(DATA / "DERIVED_rating_history.csv", dtype=str, low_memory=False)
h24 = h[h.NBI_YEAR == "2024"]
o24 = off24.set_index("STRUCTURE_NUMBER_008")
rc = ["DECK_COND_058", "SUPERSTRUCTURE_COND_059", "SUBSTRUCTURE_COND_060", "CHANNEL_COND_061", "CULVERT_COND_062"]
n = bad = nf = 0
ex = []
for _, r in h24.iterrows():
    sn = str(r.STRUCTURE_NUMBER_008).strip()
    if sn not in o24.index:
        nf += 1
        continue
    for c in rc:
        n += 1
        if norm(r[c]) != norm(o24.loc[sn][c]):
            bad += 1
            ex.append((sn, c, r[c], o24.loc[sn][c]))
print(f"   2024 history rows: {len(h24)}; matched to official 2024: {len(h24) - nf}; rating values compared: {n}; differences: {bad}")
print("   examples:", ex[:5] or "none")

print("\n== 4. What the app displays vs official 2025 (tools + evidence panel)")
import evidence as EV  # noqa: E402
import tools as T  # noqa: E402
for sn in ["A130010KBDOTNBI", "A130230FLMUNNBI", "A130250FJMUNNBI", "B160614RMDOTNBI", "C200040F1MUNNBI"]:
    off = o.loc[sn]
    fb = next(x for x in T.find_bridges(query=sn[:9]) if x["bridge_id"] == sn)
    shown = (fb["deck"], fb["super"], fb["sub"])
    offv = (off.DECK_COND_058, off.SUPERSTRUCTURE_COND_059, off.SUBSTRUCTURE_COND_060)
    hist25 = {x["year"]: x for x in T.get_bridge_history(sn)}.get("2025")
    h25 = (hist25["deck"], hist25["super"], hist25["sub"]) if hist25 else None
    rec = EV.nbi_record(sn)["table_row"]["fields"]
    print(f"   {sn}: app tool {shown} | app history 2025 {h25} | official 2025 {offv} | "
          f"ADT app {fb['adt']} vs official {off.ADT_029} | evidence-panel Item 90 '{rec['DATE_OF_INSPECT_090']}' "
          f"vs official '{off.DATE_OF_INSPECT_090}' -> {'MATCH' if shown == offv and (h25 in (None, offv)) and fb['adt'] == off.ADT_029 else 'DIFF'}")
