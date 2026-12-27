"""Units that were noted as done but are in no stored part (lost at the restart, or without any usable picture). usage: lost.py [forget JOB...]"""
import sys, glob, os; import pandas as pd; from pathlib import Path
F = Path("/tmp/claude-0/s/794284144744/scratchpad/v6/f/parts")
for d in sorted(F.iterdir()):
    p = sorted(d.glob("*.csv")); have = set(); n = 0
    for f in p: t = pd.read_csv(f, keep_default_na=False); have |= set(t.unit); n += len(t)
    u = [x for x in (d / "units.txt").read_text().split("\n") if x] if (d / "units.txt").exists() else []; miss = [x for x in u if x not in have]
    print(f"{d.name:20} parts {len(p):3} pictures {n:6} units noted {len(u):4} without a stored picture {len(miss):3}", [ (u.index(x)) for x in miss][:14], "last part", round((__import__('time').time()-os.path.getmtime(p[-1]))/60) if p else "-", "min ago")
    if len(sys.argv) > 2 and sys.argv[1] == "forget" and d.name in sys.argv[2:]: (d / "units.txt").write_text("".join(x + "\n" for x in u if x in have)); print("   forgotten:", len(miss))
