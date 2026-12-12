#!/usr/bin/env python3
"""Speculative-decoding benchmark (Step 4): greedy (or, with --temp, sampled: top_p 0.9, seed = rep + 1) generation on real prompts (token-id files in tools/prompts),
our engine (`ours gen`, spec modes) against llama-server (its speculative types), same tokens, 5 reps, cooldown first.

  tools/spec_bench.py --model M.gguf --draft D.gguf --session NAME [--prompts code_edit,summarize,story] [--n 512]
Writes results/raw/<session>/<engine>-<config>-<prompt>-r<rep>.json and prints a median table.
"""
import argparse, json, os, socket, statistics, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import ROOT, LLAMA_BIN, Sampler, busy_stats, cooldown, gpu_now, system_state

OURS = ROOT / "build/native/engines/ours/ours"


def ours_configs(draft):
    return {"plain": ["0"], "ngram": ["1"], "draft": ["2"], "ngram+draft": ["3"]}


def llama_configs(draft):
    d = ["-md", draft, "-ngld", "99", "--spec-type", "draft-simple"]
    return {"plain": [], "ngram-simple": ["--spec-type", "ngram-simple"], "ngram-mod": ["--spec-type", "ngram-mod"],
            "draft": d, "draft-n8": d + ["--spec-draft-n-max", "8"]}


def run_ours(a, cfg, prompt, rep, out):
    env = dict(os.environ, OURS_CTX="3072", OURS_DRAFT_MODEL=a.draft)
    if a.temp: env.update(OURS_TEMP=str(a.temp), OURS_TOP_P="0.9", OURS_SEED=str(rep + 1))
    s = Sampler(); s.start()
    p = subprocess.run([str(OURS), "gen", a.model, str(ROOT / f"tools/prompts/{prompt}.tok"), str(a.n), *cfg], capture_output=True, text=True, env=env)
    s.stop.set(); s.join()
    if p.returncode: raise RuntimeError(p.stderr[-2000:])
    r = json.loads(p.stdout.strip().splitlines()[-1])
    return {"tok_s": r["tok_s"], "n_gen": r["n_gen"], "drafted": r["drafted"], "accepted": r["accepted"], "gpu": busy_stats(s.samples)}


class Server:
    def __init__(self, a, extra):
        sk = socket.socket(); sk.bind(("127.0.0.1", 0)); self.port = sk.getsockname()[1]; sk.close()
        args = [str(LLAMA_BIN / "llama-server"), "-m", a.model, "-ngl", "99", "-fa", "on", "-c", "3072", "-np", "1",
                "--host", "127.0.0.1", "--port", str(self.port), *extra]
        self.p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  env=dict(os.environ, GGML_VK_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=str(LLAMA_BIN)))
        for _ in range(240):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)).get("status") == "ok": return
            except Exception: pass
            if self.p.poll() is not None: raise RuntimeError("llama-server exited")
            time.sleep(0.5)
        raise RuntimeError("llama-server did not start")

    def gen(self, toks, n, temp=0, seed=1):
        smp = {"temperature": temp, "top_p": 0.9, "top_k": 0, "min_p": 0, "seed": seed} if temp else {"temperature": 0, "top_k": 1}
        body = json.dumps({"prompt": toks, "n_predict": n, "cache_prompt": False, **smp}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", body, {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=600))

    def close(self):
        self.p.terminate(); self.p.wait(30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--draft", required=True); ap.add_argument("--session", required=True)
    ap.add_argument("--prompts", default="code_edit,summarize,story"); ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--engines", default="ours,llamacpp")
    ap.add_argument("--configs", help="only these config names (comma-separated)")
    ap.add_argument("--temp", type=float, default=0, help="> 0: sampled generation")
    a = ap.parse_args()
    out = ROOT / "results/raw" / a.session; out.mkdir(parents=True, exist_ok=True)
    state = system_state(); (out / "system.json").write_text(json.dumps(state, indent=1))
    start_c = state["gpu"]["edge_c"]
    prompts = a.prompts.split(",")
    rows = {}
    if "ours" in a.engines:
        for cname, cfg in ours_configs(a.draft).items():
            if a.configs and cname not in a.configs.split(","): continue
            for pr in prompts:
                for rep in range(a.reps):
                    w = cooldown(start_c)
                    r = run_ours(a, cfg, pr, rep, out); r.update(engine="ours", config=cname, prompt=pr, rep=rep, cooldown_s=round(w, 1))
                    (out / f"ours-{cname}-{pr}-r{rep}.json").write_text(json.dumps(r, indent=1))
                    rows.setdefault(("ours", cname, pr), []).append(r)
                    print(json.dumps({k: r[k] for k in ("engine", "config", "prompt", "rep", "tok_s", "n_gen", "accepted")}), flush=True)
    if "llamacpp" in a.engines:
        for cname, extra in llama_configs(a.draft).items():
            if a.configs and cname not in a.configs.split(","): continue
            for pr in prompts:
                toks = [int(x) for x in (ROOT / f"tools/prompts/{pr}.tok").read_text().split()]
                for rep in range(a.reps):
                    # a fresh server per repetition: ngram-mod / ngram-cache learn from earlier requests, and repeating the
                    # same prompt would let them replay the previous answer
                    srv = Server(a, extra)
                    try:
                        srv.gen(toks[:16], 8)  # warm-up (an unrelated short request)
                        w = cooldown(start_c)
                        s = Sampler(); s.start(); j = srv.gen(toks, a.n, a.temp, rep + 1); s.stop.set(); s.join()
                        t = j["timings"]
                        r = {"engine": "llamacpp", "config": cname, "prompt": pr, "rep": rep, "tok_s": t["predicted_per_second"],
                             "n_gen": t["predicted_n"], "drafted": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0),
                             "cooldown_s": round(w, 1), "gpu": busy_stats(s.samples)}
                        (out / f"llamacpp-{cname}-{pr}-r{rep}.json").write_text(json.dumps(r, indent=1))
                        rows.setdefault(("llamacpp", cname, pr), []).append(r)
                        print(json.dumps({k: r[k] for k in ("engine", "config", "prompt", "rep", "tok_s", "n_gen", "accepted")}), flush=True)
                    finally:
                        srv.close()
    summary = []
    for (eng, cname, pr), rs in rows.items():
        ts = sorted(r["tok_s"] for r in rs)
        summary.append({"engine": eng, "config": cname, "prompt": pr, "tok_s_median": statistics.median(ts), "min": ts[0], "max": ts[-1],
                        "n_gen_median": statistics.median(r["n_gen"] for r in rs), "accepted_median": statistics.median(r["accepted"] for r in rs)})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for s in summary: print(f"{s['engine']:9} {s['config']:12} {s['prompt']:10} {s['tok_s_median']:7.2f} ({s['min']:.2f}-{s['max']:.2f})  n {s['n_gen_median']}")


if __name__ == "__main__":
    main()
