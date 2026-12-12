#!/usr/bin/env python3
"""Sweep matvec launch shapes per matrix kind for one model with `ours profile`, and write models/tune/<model>.cfg.
Every kind takes the same candidate in one run (separate stages, timed separately).
  tools/tune_matvec.py <model.gguf> [--write]"""
import itertools, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OURS = f"{ROOT}/build/native/engines/ours/ours"
MODEL = sys.argv[1]
NAME = os.path.basename(MODEL).rsplit(".", 1)[0] + (".q8" if os.environ.get("OURS_Q8", "1") != "0" else "")  # int8 path has its own table
env0 = dict(os.environ, OURS_TUNE_DIR="/nonexistent")  # tune from defaults, not from an older table
kinds = {}
for line in subprocess.run([OURS, "profile", MODEL, "16"], capture_output=True, text=True, env=dict(env0, OURS_LIST_KINDS="1")).stdout.splitlines():
    k, *r = line.split(); kinds[k] = [int(x) for x in r]
print("kinds:", kinds, flush=True)
best = {}
for tpr, nr, wg, rb, ks in itertools.product([4, 8, 16, 32, 64], [1, 2, 4], [128, 256, 512], [1, 2], [1, 2]):
    per = wg // tpr * nr * rb
    # K split only for the add-into-residual kinds (mode 1), and only where K/ks is whole 256-blocks
    # ragged row counts are fine (the engine rounds the launch up), but skip shapes that would waste over 1/8 of a group
    # (tiny matrices, e.g. Qwen3.5 DeltaNet beta/alpha with 16-48 rows, are one group whatever the shape: ignored)
    keys = [k for k, rows in kinds.items() if all(r % per == 0 or r >= 8 * per or r < 256 for r in rows)
            and (ks == 1 or (k.endswith("_1") and int(k[3:k.index("_")]) % (256 * ks) == 0))]
    if not keys: continue
    env = dict(env0, OURS_CFG=";".join(f"{k}={tpr},{nr},{wg},{ks},{rb}" for k in keys))
    try:
        out = subprocess.run([OURS, "profile", MODEL, "16"], capture_output=True, text=True, env=env, timeout=90).stdout
    except subprocess.TimeoutExpired:
        print("timeout", tpr, nr, wg, ks, rb, flush=True); continue
    t = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == "us":
            for k in keys:  # a stage label like q4k2560_0+q4k2560_0+q6k2560_0 counts toward every kind in it
                if k in parts[0].split("+"): t[k] = t.get(k, 0) + float(parts[1]) * parts[0].split("+").count(k) / len(parts[0].split("+"))
                if ks > 1 and parts[0] == "add_partials": t[k] = t.get(k, 0) + float(parts[1]) / len(keys)  # shared cost, split evenly
    for k in keys:
        if k in t and (k not in best or t[k] < best[k][0]): best[k] = (t[k], (tpr, nr, wg, ks, rb))
    print(tpr, nr, wg, ks, rb, {k: round(v) for k, v in t.items()}, flush=True)
print("BEST:", {k: (round(v[0]), v[1]) for k, v in best.items()})
if "--write" in sys.argv:
    os.makedirs(f"{ROOT}/models/tune", exist_ok=True)
    path = f"{ROOT}/models/tune/{NAME}.cfg"  # keep verify-pass lines (tools/tune_verify.py)
    vlines = [l for l in open(path).read().splitlines() if "_n" in l or l.startswith("# verify")] if os.path.exists(path) else []
    with open(path, "w") as f:
        f.write(f"# Launch shapes for {NAME} on the RX 6400, written by tools/tune_matvec.py\n")
        f.write("# key = <type><K>_<mode: 0 norm-in, 1 add-out, 2 norm-in dual silu>; value = threads/row, rows/group, workgroup, K split, row blocks\n")
        for k, (_, c) in sorted(best.items()): f.write(f"{k}=" + ",".join(map(str, c)) + "\n")
        if vlines: f.write("\n".join(vlines) + "\n")
    print("wrote", f"models/tune/{NAME}.cfg")
