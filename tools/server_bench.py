#!/usr/bin/env python3
"""End-to-end server benchmark (Step 5): ours-server vs llama-server through the OpenAI chat API.
Per repetition a fresh server: cold start (launch -> /health ok), then a 4-turn chat (a ~600-token document in turn 1,
follow-up questions after), streamed, greedy, 200 tokens max per turn. Per turn: time to first token (TTFT) and decode
rate (tokens after the first / time after the first).
  tools/server_bench.py --model M.gguf --draft D.gguf --session NAME [--reps 5]
  tools/server_bench.py --sustained 600 --model M.gguf --session NAME   (10 minutes of back-to-back generation per engine)
"""
import argparse, json, os, socket, statistics, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import ROOT, LLAMA_BIN, Sampler, busy_stats, cooldown, system_state

DOC = (ROOT / "tools/prompts/summarize.txt").read_text().split("Read this text:\n\n")[1].split("\n\nFor each paragraph")[0]
TURNS = ["Here is a text:\n\n" + DOC + "\n\nSummarize it in three sentences.",
         "Which two industries does the text name as central?",
         "Rewrite your first answer for a ten-year-old.",
         "List every country the text mentions, with one fact about each from the text."]


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def start(engine, a, cfg):
    port = free_port()
    if engine == "ours":
        args = [str(ROOT / "build/native/engines/ours/ours-server"), "serve", a.model, "--port", str(port), *cfg]
        env = dict(os.environ, OURS_CTX="4096")
    else:
        args = [str(LLAMA_BIN / "llama-server"), "-m", a.model, "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1",
                "--host", "127.0.0.1", "--port", str(port), *cfg]
        env = dict(os.environ, GGML_VK_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=str(LLAMA_BIN))
    t0 = time.time()
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    while time.time() - t0 < 180:
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)).get("status") == "ok":
                return p, port, time.time() - t0
        except Exception: pass
        if p.poll() is not None: raise RuntimeError(f"{engine} server exited")
        time.sleep(0.05)
    p.terminate(); raise RuntimeError("server did not start")


def chat(port, messages, max_tokens):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}, "cache_prompt": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; text = ""; usage = {}; n = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            j = json.loads(line[6:])
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices", []):
                d = c.get("delta", {}).get("content")
                if d:
                    now = time.time(); first = first or now; last = now; text += d; n += 1
    toks = usage.get("completion_tokens", n)
    return {"ttft_s": first - t0 if first else None, "decode_tok_s": (toks - 1) / (last - first) if first and last > first else None,
            "completion_tokens": toks, "prompt_tokens": usage.get("prompt_tokens"), "text": text}


CONFIGS = {"ours": {"plain": ["--spec", "0"], "ngram": ["--spec", "1"], "ngram+draft": None},
           "llamacpp": {"plain": [], "ngram-simple": ["--spec-type", "ngram-simple"], "ngram-mod": ["--spec-type", "ngram-mod"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--draft"); ap.add_argument("--session", required=True)
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--sustained", type=int, default=0)
    ap.add_argument("--configs", help="only these config names (comma-separated)"); ap.add_argument("--engines", default="ours,llamacpp")
    a = ap.parse_args()
    out = ROOT / "results/raw" / a.session; out.mkdir(parents=True, exist_ok=True)
    state = system_state(); (out / "system.json").write_text(json.dumps(state, indent=1)); start_c = state["gpu"]["edge_c"]
    if a.sustained:  # back-to-back long generations, tok/s per request and GPU telemetry over the whole run
        for engine, cfg in (("ours", ["--spec", "0"]), ("llamacpp", [])):
            cooldown(start_c)
            p, port, _ = start(engine, a, cfg); s = Sampler(); s.start(); t0 = time.time(); series = []
            try:
                while time.time() - t0 < a.sustained:
                    r = chat(port, [{"role": "user", "content": "Write a long, detailed story about a city built on a glacier."}], 1500)
                    series.append({"t": round(time.time() - t0, 1), "tok_s": r["decode_tok_s"], "tokens": r["completion_tokens"]})
                    print(engine, series[-1], flush=True)
            finally:
                s.stop.set(); s.join(); p.terminate(); p.wait(30)
            rec = {"engine": engine, "series": series, "gpu": busy_stats(s.samples),
                   "telemetry": [{k: x[k] for k in ("t", "power_w", "edge_c", "junction_c", "sclk_mhz")} for x in s.samples[::10]]}
            (out / f"sustained-{engine}.json").write_text(json.dumps(rec, indent=1))
        return
    rows = []
    for engine, cfgs in CONFIGS.items():
        if engine not in a.engines.split(","): continue
        for cname, cfg in cfgs.items():
            if a.configs and cname not in a.configs.split(","): continue
            if cfg is None:
                if not a.draft: continue
                cfg = ["--draft", a.draft]
            for rep in range(a.reps):
                w = cooldown(start_c)
                p, port, cold = start(engine, a, cfg)
                try:
                    msgs, turns = [], []
                    for i, u in enumerate(TURNS):
                        msgs.append({"role": "user", "content": u})
                        r = chat(port, msgs, 200)
                        msgs.append({"role": "assistant", "content": r.pop("text")})
                        turns.append(r)
                finally:
                    p.terminate(); p.wait(30)
                rec = {"engine": engine, "config": cname, "rep": rep, "cold_start_s": cold, "cooldown_s": w, "turns": turns}
                (out / f"{engine}-{cname}-r{rep}.json").write_text(json.dumps(rec, indent=1)); rows.append(rec)
                print(json.dumps({"engine": engine, "config": cname, "rep": rep, "cold": round(cold, 2),
                                  "ttft": [round(t["ttft_s"], 3) for t in turns], "tok_s": [round(t["decode_tok_s"] or 0, 1) for t in turns]}), flush=True)
    summary = []
    for engine, cfgs in CONFIGS.items():
        for cname in cfgs:
            rs = [r for r in rows if r["engine"] == engine and r["config"] == cname]
            if not rs: continue
            med = lambda xs: statistics.median(xs)
            summary.append({"engine": engine, "config": cname, "cold_start_s": med([r["cold_start_s"] for r in rs]),
                            "ttft_s": [med([r["turns"][i]["ttft_s"] for r in rs]) for i in range(len(TURNS))],
                            "decode_tok_s": [med([r["turns"][i]["decode_tok_s"] for r in rs]) for i in range(len(TURNS))],
                            "completion_tokens": [med([r["turns"][i]["completion_tokens"] for r in rs]) for i in range(len(TURNS))]})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for s in summary:
        print(f"{s['engine']:9} {s['config']:12} cold {s['cold_start_s']:.2f}s  ttft {[round(x, 3) for x in s['ttft_s']]}  tok/s {[round(x, 1) for x in s['decode_tok_s']]}")


if __name__ == "__main__":
    main()
