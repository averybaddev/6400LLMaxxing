#!/usr/bin/env python3
"""Benchmark runner for the RX 6400 (Step 1). One process per repetition, cooldown before each,
GPU telemetry sampled every 100 ms, one JSON file per repetition plus a summary.

  tools/bench.py llamacpp --model M.gguf --tag q4_0-fa1 --workloads pp512,tg128 -- -fa 1 -ub 512
  tools/bench.py summary results/raw/<session>
"""
import argparse, glob, json, os, platform, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEV = Path("/sys/class/drm/card1/device")  # the RX 6400 on this server
HW = Path(glob.glob(str(DEV / "hwmon/hwmon*"))[0])
LLAMA_BIN = ROOT / "native/engines/llamacpp/build/bin"


def rd(p, default=None):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return default


def gpu_now():
    return {"t": time.time(), "power_w": int(rd(HW / "power1_average", 0)) / 1e6,
            "edge_c": int(rd(HW / "temp1_input", 0)) / 1000, "junction_c": int(rd(HW / "temp2_input", 0)) / 1000,
            "sclk_mhz": int(rd(HW / "freq1_input", 0)) // 1_000_000, "mclk_mhz": int(rd(HW / "freq2_input", 0)) // 1_000_000,
            "busy_pct": int(rd(DEV / "gpu_busy_percent", 0)), "vram_used_mib": int(rd(DEV / "mem_info_vram_used", 0)) >> 20}


def system_state():
    mem = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines())
    return {"host": platform.node(), "kernel": platform.release(),
            "perf_level": rd(DEV / "power_dpm_force_performance_level"), "power_cap_w": int(rd(HW / "power1_cap", 0)) / 1e6,
            "vram_total_mib": int(rd(DEV / "mem_info_vram_total", 0)) >> 20,
            "vram_free_mib": (int(rd(DEV / "mem_info_vram_total", 0)) - int(rd(DEV / "mem_info_vram_used", 0))) >> 20,
            "ram_available_mib": int(mem["MemAvailable"].split()[0]) >> 10,
            "mesa": subprocess.run(["sh", "-c", "vulkaninfo --summary 2>/dev/null | grep -A3 'RX 6400' | grep driverInfo"],
                                   capture_output=True, text=True).stdout.split("=")[-1].strip(),
            "gpu": gpu_now()}


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.samples = []; self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.samples.append(gpu_now()); self.stop.wait(0.1)


def cooldown(target_c, max_wait=300):
    """Wait until the GPU is idle and back at the session's starting temperature (+1 C)."""
    t0 = time.time()
    while time.time() - t0 < max_wait:
        g = gpu_now()
        if g["edge_c"] <= target_c + 1 and g["busy_pct"] < 5:
            return time.time() - t0
        time.sleep(2)
    return -1  # timed out; recorded so the run can be judged


def busy_stats(samples):
    # Only samples where the GPU is working: excludes model load and process start-up.
    busy = [s for s in samples if s["busy_pct"] >= 50] or samples
    return {"power_w_mean": statistics.mean(s["power_w"] for s in busy),
            "sclk_mhz_mean": statistics.mean(s["sclk_mhz"] for s in busy), "sclk_mhz_min": min(s["sclk_mhz"] for s in busy),
            "edge_c_max": max(s["edge_c"] for s in busy), "junction_c_max": max(s["junction_c"] for s in busy),
            "vram_used_mib_peak": max(s["vram_used_mib"] for s in samples), "n_busy_samples": len(busy)}


def run_llamacpp(model, workload, extra):
    kind, n = workload[:2], int(workload[2:])
    args = [str(LLAMA_BIN / "llama-bench"), "-m", model, "-ngl", "99", "-r", "1", "-o", "json",
            "-p", str(n) if kind == "pp" else "0", "-n", str(n) if kind == "tg" else "0", *extra]
    env = dict(os.environ, GGML_VK_VISIBLE_DEVICES="0")
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, text=True, env=env)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"llama-bench failed: {p.stderr[-2000:]}")
    r = [e for e in json.loads(p.stdout) if e["n_prompt" if kind == "pp" else "n_gen"] == n][0]
    return {"tok_s": r["avg_ts"], "seconds": r["avg_ns"] / 1e9, "tokens": n, "process_wall_s": wall,
            "engine_info": {k: r.get(k) for k in ("build_commit", "build_number", "backends", "n_batch", "n_ubatch",
                                                  "type_k", "type_v", "flash_attn", "model_type", "model_size")}}


def run_ours(model, workload, extra):
    kind, n = workload[:2], int(workload[2:])
    t0 = time.time()
    # pp: batched prefill of n tokens from position 0 (one warm-up run inside, then one timed run), like llama-bench -p n
    args = ["pp", model, str(n), "1"] if kind == "pp" else ["bench", model, "1", str(n)]
    env = dict(os.environ, OURS_CTX=os.environ.get("OURS_CTX", str(max(4096, n + 64))))  # env wins (8B: 2048 fits VRAM)
    p = subprocess.run([str(ROOT / "build/native/engines/ours/ours"), *args, *extra], capture_output=True, text=True, env=env)
    if p.returncode != 0: raise RuntimeError(f"ours failed: {p.stderr[-2000:]}")
    r = json.loads(p.stdout.strip().splitlines()[-1])
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"tok_s": r["tok_s"], "seconds": r["seconds"], "tokens": n, "process_wall_s": time.time() - t0,
            "engine_info": {"build_commit": commit, "dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip())}}


def cmd_llamacpp(a):
    session = a.session or time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "results/raw" / session; out.mkdir(parents=True, exist_ok=True)
    state = system_state()
    (out / "session.json").write_text(json.dumps(state, indent=1))
    start_c = a.start_temp or state["gpu"]["edge_c"]
    sha = (ROOT / "models").glob("*.sha256")
    model_sha = next((l.split()[0] for f in sha for l in f.read_text().splitlines() if l.endswith(Path(a.model).name)), None)
    for wl in a.workloads.split(","):
        for rep in range(a.reps):
            waited = cooldown(start_c)
            s = Sampler(); s.start()
            res = (run_ours if a.cmd == "ours" else run_llamacpp)(a.model, wl, a.extra)
            s.stop.set(); s.join()
            rec = {"engine": "ours-vulkan" if a.cmd == "ours" else "llamacpp-vulkan", "tag": a.tag, "model": Path(a.model).name, "model_sha256": model_sha,
                   "workload": wl, "rep": rep, "extra_args": a.extra, "cooldown_s": round(waited, 1),
                   "start_gpu": s.samples[0] if s.samples else None, **res, "telemetry": busy_stats(s.samples)}
            rec["energy_j_per_tok"] = rec["telemetry"]["power_w_mean"] / res["tok_s"]
            (out / f"{a.tag}_{wl}_r{rep}.json").write_text(json.dumps(rec, indent=1))
            print(f"{a.tag} {wl} r{rep}: {res['tok_s']:.2f} tok/s  {rec['telemetry']['power_w_mean']:.1f} W  "
                  f"sclk {rec['telemetry']['sclk_mhz_mean']:.0f}  {rec['telemetry']['edge_c_max']:.0f}C  wait {waited:.0f}s", flush=True)
    summarize(out)


def summarize(out):
    groups = {}
    for f in sorted(Path(out).glob("*_r*.json")):
        r = json.loads(f.read_text()); groups.setdefault((r["tag"], r["workload"]), []).append(r)
    rows = []
    for (tag, wl), rs in sorted(groups.items()):
        v = [r["tok_s"] for r in rs]
        rows.append({"tag": tag, "workload": wl, "n": len(v), "median_tok_s": statistics.median(v), "min": min(v), "max": max(v),
                     "power_w": statistics.median(r["telemetry"]["power_w_mean"] for r in rs),
                     "j_per_tok": statistics.median(r["energy_j_per_tok"] for r in rs),
                     "vram_peak_mib": max(r["telemetry"]["vram_used_mib_peak"] for r in rs)})
    Path(out, "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['tag']:<24} {r['workload']:<8} n={r['n']} median {r['median_tok_s']:8.2f} tok/s "
              f"[{r['min']:.2f}-{r['max']:.2f}]  {r['power_w']:.1f} W  {r['j_per_tok']:.3f} J/tok  VRAM {r['vram_peak_mib']} MiB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for eng in ("llamacpp", "ours"):
        l = sub.add_parser(eng); l.add_argument("--model", required=True); l.add_argument("--tag", required=True)
        l.add_argument("--workloads", default="pp512,pp2048,pp8192,tg128,tg512"); l.add_argument("--reps", type=int, default=5)
        l.add_argument("--session"); l.add_argument("--start-temp", type=float); l.add_argument("extra", nargs="*")
    s = sub.add_parser("summary"); s.add_argument("dir")
    a = ap.parse_args()
    summarize(a.dir) if a.cmd == "summary" else cmd_llamacpp(a)
