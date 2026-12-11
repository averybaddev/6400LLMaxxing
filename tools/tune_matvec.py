#!/usr/bin/env python3
"""Sweep matvec launch shapes (threads per row, rows per group, workgroup size) per matrix kind using `ours profile`.
All kinds take the same candidate in one run (they're separate stages, timed separately). Prints the best per kind."""
import itertools, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
ROWS = {"q4k2560_0": [4096, 1024], "q4k4096_1": [2560], "q4k9728_1": [2560], "q4k2560_2": [9728], "q6k2560_0": [1024, 151936], "q6k9728_1": [2560]}
best = {}
for tpr, nr, wg in itertools.product([4, 8, 16, 32, 64], [1, 2, 4], [128, 256, 512]):
    per = wg // tpr * nr
    keys = [k for k, rows in ROWS.items() if all(r % per == 0 for r in rows) and per > 0]
    if not keys: continue
    env = dict(os.environ, OURS_CFG=";".join(f"{k}={tpr},{nr},{wg}" for k in keys))
    out = subprocess.run([f"{ROOT}/build/native/engines/ours/ours", "profile", MODEL, "16"], capture_output=True, text=True, env=env).stdout
    t = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == "us":
            for k in keys:  # a stage label like q4k2560_0+q4k2560_0+q6k2560_0 counts toward every kind in it
                if k in parts[0]: t[k] = t.get(k, 0) + float(parts[1])
    for k in keys:
        if k in t and (k not in best or t[k] < best[k][0]): best[k] = (t[k], (tpr, nr, wg))
    print(tpr, nr, wg, {k: round(v) for k, v in t.items()}, flush=True)
print("BEST:", {k: (round(v[0]), v[1]) for k, v in best.items()})
