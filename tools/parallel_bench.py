#!/usr/bin/env python3
"""Concurrent requests (site lane: several users at once): ours-server --parallel N vs llama-server -np N -kvu.
N different chat prompts sent at the same time, streamed, max_tokens each. Reports aggregate throughput (all tokens /
wall time), per-request decode rate and time to first token. Greedy runs also send each prompt alone afterwards and count
how many concurrent answers match their solo answer (same engine: batching should not change the text).
  tools/parallel_bench.py --engine ours --model M.gguf -n 4 [--max-tokens 200] [--temp 0] [--ctx 8192] [--kv8]
"""
import argparse, json, os, socket, subprocess, sys, threading, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import ROOT, LLAMA_BIN

QUESTIONS = ["Explain how a refrigerator keeps food cold.", "Write a short poem about autumn rain.",
             "What are three tips for learning a new language?", "Describe the water cycle step by step.",
             "Why is the sky blue? Answer in a paragraph.", "Give a recipe for simple pancakes.",
             "Summarize the plot of Romeo and Juliet.", "What does a compiler do?"]


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def start(a, n):
    port = free_port()
    if a.engine == "ours":
        args = [str(ROOT / "build/native/engines/ours/ours-server"), "serve", a.model, "--port", str(port), "--parallel", str(n)]
        env = dict(os.environ, OURS_CTX=str(a.ctx), **({"OURS_KV8": "1"} if a.kv8 else {}))
    else:
        args = [str(LLAMA_BIN / "llama-server"), "-m", a.model, "-ngl", "99", "-fa", "on", "-c", str(a.ctx * n), "-np", str(n), "-kvu",
                "--host", "127.0.0.1", "--port", str(port)] + (["-ctk", "q8_0", "-ctv", "q8_0"] if a.kv8 else [])
        env = dict(os.environ, GGML_VK_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=str(LLAMA_BIN))
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=open(f"/tmp/parallel_bench_{a.engine}.log", "w"), env=env)
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)).get("status") == "ok": return p, port
        except Exception: pass
        if p.poll() is not None: raise RuntimeError(f"{a.engine} server exited (see /tmp/parallel_bench_{a.engine}.log)")
        time.sleep(0.1)
    p.terminate(); raise RuntimeError("server did not start")


def chat(port, q, a, out):
    body = json.dumps({"messages": [{"role": "user", "content": q}], "max_tokens": a.max_tokens, "temperature": a.temp, "seed": 1,
                       "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; text = ""; usage = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            j = json.loads(line[6:])
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices", []):
                d = c.get("delta", {}); d = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if d: now = time.time(); first = first or now; last = now; text += d
    n = usage.get("completion_tokens", 0)
    out.update(text=text, n=n, ttft=(first or t0) - t0, rate=(n - 1) / (last - first) if first and last > first else 0, t0=t0, t1=last or t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["ours", "llama"], required=True); ap.add_argument("--model", required=True)
    ap.add_argument("-n", type=int, default=4); ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0); ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--kv8", action="store_true")
    a = ap.parse_args()
    p, port = start(a, a.n)
    try:
        chat(port, "Say hi.", a, {})  # warm-up
        res = [dict() for _ in range(a.n)]
        th = [threading.Thread(target=chat, args=(port, QUESTIONS[i % len(QUESTIONS)], a, res[i])) for i in range(a.n)]
        t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
        tot = sum(r["n"] for r in res)
        out = {"engine": a.engine, "model": Path(a.model).stem, "n": a.n, "total_tokens": tot, "wall_s": round(wall, 2),
               "aggregate_tok_s": round(tot / wall, 1), "per_request_tok_s": [round(r["rate"], 1) for r in res],
               "ttft_s": [round(r["ttft"], 2) for r in res]}
        if a.temp == 0:  # each prompt alone: same text?
            same = 0; div = []
            for i in range(a.n):
                solo = {}; chat(port, QUESTIONS[i % len(QUESTIONS)], a, solo); same += solo["text"] == res[i]["text"]
                x, y = solo["text"], res[i]["text"]; k = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
                div.append(f"{k}/{len(x)}")
            out["same_as_solo"] = f"{same}/{a.n}"; out["first_diff_char"] = div
        print(json.dumps(out))
    finally:
        p.terminate(); p.wait()


if __name__ == "__main__":
    main()
