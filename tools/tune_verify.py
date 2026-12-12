#!/usr/bin/env python3
"""Sweep batched-matvec launch shapes (speculative-decoding verify pass) per matrix kind and token count with
`ours vbench`, and write them into models/tune/<model>.q8.cfg as <kind>_n<T> lines (the decode lines are kept).
  tools/tune_verify.py <model.gguf> [--write]"""
import itertools, os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OURS = f"{ROOT}/build/native/engines/ours/ours"
MODEL = sys.argv[1]
NAME = os.path.basename(MODEL).rsplit(".", 1)[0] + ".q8"
kinds = [l.split()[0] for l in subprocess.run([OURS, "profile", MODEL, "16"], capture_output=True, text=True,
                                              env=dict(os.environ, OURS_LIST_KINDS="1")).stdout.splitlines()]
best = {}
for T in range(2, 9):
    for tpr, nr, wg in itertools.product([4, 8, 16, 32], [1, 2, 4], [256, 512]):
        keys = [f"{k}_n{T}" for k in kinds]  # K split is chosen by the engine (LDS budget)
        env = dict(os.environ, OURS_VPROF="1", OURS_CFG=";".join(f"{k}={tpr},{nr},{wg},1,1" for k in keys))
        try: out = subprocess.run([OURS, "vbench", MODEL, "200", str(T)], capture_output=True, text=True, env=env, timeout=120).stdout
        except subprocess.TimeoutExpired: print("timeout", T, tpr, nr, wg, flush=True); continue
        t = {}
        for line in out.splitlines():
            m = re.match(r"\s+(\S+)\s+([\d.]+) us", line)
            if not m: continue
            parts = m.group(1).split("+")
            for k in keys:  # a stage of several kinds counts toward each in proportion
                if k in parts: t[k] = t.get(k, 0) + float(m.group(2)) * parts.count(k) / len(parts)
        for k, v in t.items():
            if k not in best or v < best[k][0]: best[k] = (v, (tpr, nr, wg, 1, 1))
        print(T, tpr, nr, wg, {k: round(v) for k, v in t.items()}, flush=True)
print("BEST:", {k: (round(v[0]), v[1]) for k, v in sorted(best.items())})
if "--write" in sys.argv:
    path = f"{ROOT}/models/tune/{NAME}.cfg"
    keep = [l for l in open(path).read().splitlines() if "_n" not in l and not l.startswith("# verify")] if os.path.exists(path) else []
    with open(path, "w") as f:
        f.write("\n".join(keep) + "\n# verify pass (tools/tune_verify.py): <kind>_n<tokens> = threads/row, rows/group, workgroup, K split (engine raises it for LDS), row blocks\n")
        for k, (_, c) in sorted(best.items()): f.write(f"{k}=" + ",".join(map(str, c)) + "\n")
    print("wrote", path)
