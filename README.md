# 6400LLMaxxing: an LLM inference engine hard-coded for the AMD Radeon RX 6400

Vulkan compute engine for one GPU (Navi 24, 4 GB, 127 GB/s), measured against llama.cpp Vulkan at equal quality.
**Results: [`results/FINAL_REPORT.md`](results/FINAL_REPORT.md)** (plan: `PLAN.md`, step reports in `results/`).

Faster than llama.cpp at equal quality on every test model for generation: +9% (Qwen3-4B Q4_K_M) to 2.8x (1-bit
Bonsai-27B). Prompt processing is faster on every test model: +8% (Gemma 4 E4B) to +46% (same-day llama.cpp; Gemma 4 E2B +14%). With
speculative decoding: up to 87 tok/s on summarization (llama.cpp's best mode: 52). Qwen3-8B Q3_K_S runs fully on the
card at 33 tok/s (llama.cpp: 28).

Jump to: [Requirements](#requirements) · [Quick start](#quick-start) · [Supported models](#supported-models) ·
[Command-line tools](#command-line-tools) · [Settings](#settings) · server manual: [`docs/SERVER.md`](docs/SERVER.md)

## Requirements
- An AMD Radeon RX 6400 (Navi 24, 4 GB). The engine looks for a Vulkan device named "RX 6400" and stops if there is
  none; shaders and launch shapes are tuned for this card only.
- Linux with Mesa's RADV Vulkan driver (tested: Vulkan 1.4), the Vulkan SDK or `glslc` (shaderc), CMake 3.20+, a C++17
  compiler.
- For the server and the llama.cpp baseline: a llama.cpp checkout in `native/engines/llamacpp/src` (tested: `cc063c9`),
  built by `native/engines/llamacpp/build.sh`. The server uses it for the tokenizer, chat templates, images and HTTP;
  the engine itself does not use llama.cpp.

## Quick start
```
git clone https://github.com/averybaddev/6400LLMaxxing && cd 6400LLMaxxing
# 1. llama.cpp (only needed for the server and the baseline)
git clone https://github.com/ggml-org/llama.cpp native/engines/llamacpp/src && git -C native/engines/llamacpp/src checkout cc063c9
native/engines/llamacpp/build.sh
# 2. this engine
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
# 3. serve a model (OpenAI-compatible API on port 8090)
OURS_CTX=8192 OURS_KV8=1 build/native/engines/ours/ours-server serve ~/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --port 8090
curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":100}'
```
Without a built llama.cpp, CMake says so and builds only `ours` (benchmarks and checks, no server).

## Results at a glance
Setup: RX 6400 at stock voltage, 43 W cap. Baseline: llama.cpp `cc063c9` Vulkan with its best settings (flash attention,
ub 512). Speed numbers are the median of 5 runs, each after a cooldown. Quality is measured on wikitext-2 (25,500
positions), as KL divergence against F16 logits. Full method and raw data: [`results/FINAL_REPORT.md`](results/FINAL_REPORT.md).

### Main model: Qwen3-4B-Instruct-2507 Q4_K_M
| | llama.cpp | **ours** | gain |
|---|---|---|---|
| Generation tg128 / tg512, tok/s | 43.01 / 42.47 | **46.90 / 46.36** | +9.0% / +9.2% |
| Generation with 4000 tokens in context | 34.28 (q8_0 KV 34.88) | **38.06** (int8 KV **40.22**) | +11.0% (int8 vs q8_0: +15.3%) |
| Prompt pp512 / pp2048 / pp8192, tok/s | 549.9 / 478.2 / 315.3 | **635.4 / 565.3 / 379.6** | +15.5 / +18.2 / +20.4% |
| Energy, generation / prompt, J/token | 0.90-0.93 / 0.074 | **0.86-0.90 / 0.063** | -4% / -15% |
| 10 minutes of non-stop generation | 40.85 tok/s | **43.94 tok/s** | +7.6%, neither throttles |
| Quality vs F16: PPL / mean KLD / same top-1 | 10.878 / 0.02553 / 92.46% | **10.884 / 0.02534 / 92.47%** | equal |
| Memory bandwidth used while generating | 85% | **92%** | of the measured 127 GB/s |

### Every test model (tok/s, llama.cpp -> ours)
| Model | weights | generation tg128 | prompt pp512 | quality check |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Q4_K_M | 43.0 -> **46.9** | 550 -> **635** | KLD vs F16 0.02534 (llama.cpp 0.02553) |
| Qwen3Guard-Gen-4B | Q4_K_M | 43.0 -> **46.9** | 550 -> **635** | |
| Llama-3.2-3B-Instruct | Q4_K_M | 54.0 -> **58.6** | 730 -> **809** | |
| Shieldstral-1.0-3B | Q4_K_M | 48.6 -> **55.3** | 674 -> **774** | KLD vs llama.cpp 0.0008 |
| Qwen3-8B | Q3_K_S | 28.0 -> **33.1** | 262 -> **286** | KLD vs F16 0.15816 (llama.cpp 0.15815) |
| Bonsai-8B | Q1_0 | 32.7 -> **87.5** | 289 -> **411** | KLD vs llama.cpp 0.00027 |
| Ternary-Bonsai-8B | Q2_0 | 48.8 -> **54.3** | 317 -> **409** | KLD vs llama.cpp 0.00021 |
| Ministral-3-14B (speed-test quant) | Q1_0 | 18.7 -> **45.6** | 166 -> **240** | speed only |
| Bonsai-27B (Qwen3.5 hybrid) | Q1_0 | 9.58 -> **27.0** | 78.0 -> **117** | KLD vs llama.cpp 0.00013, top-1 100% |
| Qwen3.5-0.8B (hybrid) | Q4_K_M | 131.1 -> **189.4** | 3105 -> **3636** | KLD vs llama.cpp 0.0006 |

`tools/check_all.sh` compares logits with llama.cpp on every model and every path (decode, prefill, verify, int8 KV).
Bonsai-27B keeps full speed up to a 3072-token context with the f16 KV cache, or 6144 with the int8 one. llama.cpp needs
`-ub 64` for its prefill (ub 512 resets the GPU).

### Prompt speed, 2026-12-17 (prompt kernels for head dims 256 / 512 and DeltaNet)
Same day, same card, tok/s. Ours: `ours pp`, median of 7 after a warm-up (Gemma int8 KV, ctx 4096). llama.cpp:
`llama-bench -fa 1 -p 512,2048 -n 0 -r 5` on the RX 6400 only (Gemma `-ctk q8_0 -ctv q8_0`), the baseline build `cc063c9`
and a newer one (`cd959bae9`).

| | llama.cpp cc063c9 / newer | ours before | **ours now** |
|---|---|---|---|
| Gemma 4 E2B pp512 | 3328 / 3225 | 3007 | **3778** (+14% vs llama.cpp) |
| Gemma 4 E2B pp2048 | 3332 / 3262 | 2396 | **3576** (+7%) |
| Gemma 4 E4B pp512 | 1013 / 995 | 999 | **1092** (+8%) |
| Gemma 4 E4B pp2048 | 1008 / 998 | 903 | **1062** (+5%) |
| Qwen3.5-0.8B pp512 | 3112 / 2822 | 2933 | **3636** (+17%) |
| Qwen3.5-0.8B pp2048 | 3031 / 2761 | 2521 | **3405** (+12%) |

What changed: prompt attention is one flash-style dispatch per layer (`attn_pf`: the GQA group shares every K/V read,
keys on a fixed 64-key grid, so a prompt cut into pieces still gives bit-identical logits) instead of the decode kernel
over 16-row pieces; the DeltaNet recurrence runs barrier-free on 256 one-wave workgroups (`gdn_scan`, its per-token norms
and gates done once in `gdn_prep`); the conv is token-parallel; Gemma's post-norms also write the next GEMM's int8 rows.
Bonsai-27B pp512 114 -> 117. Decode speed unchanged. Quality: `tools/check_all.sh` sums of mean KL 0.2052 before and after
(105 lines, only prefill lines move, both ways), multitest and pfsplit exact; `results/quality/check_all_2026-12-17_speed.txt`.
A 4-token piece after a 3000-token prompt is ~2 ms slower than before (E2B 29.7 vs 27.9 ms); 16 tokens and up are faster.

### Speculative decoding (Qwen3-4B, 512 tokens)
Greedy decoding gives exactly the same output as plain decoding (up to float near-ties). With sampling, the output keeps
the sampler's distribution: a draft token x is accepted with probability p(x). tok/s:

| | code edit (1095-token prompt) | summarize (284) | story (34) |
|---|---|---|---|
| llama.cpp plain, greedy | 39.3 | 41.3 | 41.8 |
| llama.cpp best speculative type, greedy | 193.8 (`ngram-simple`) | 51.6 (`ngram-simple`) | 41.8 (none helps) |
| **ours, n-gram + Qwen3-0.6B draft, greedy** | **200.6** (n-gram only 203.4) | **86.8** | **53.0** |
| llama.cpp best, sampled (temp 0.7, top_p 0.9) | 164.19 (`ngram-simple`) | 49.78 (`ngram-simple`) | 40.29 (plain) |
| **ours best, sampled** | **191.65** (n-gram) | **83.11** (n-gram + draft) | **50.37** (draft) |

The policy drafts only when that pays off, so text that drafts badly runs at plain speed rather than slower. llama.cpp's
draft model makes the story 31% slower.

n-gram speculation on the other models (ours only, plain -> speculative, tok/s, 256 tokens, greedy):

| Model | code edit | summarize | story |
|---|---|---|---|
| Qwen3.5-0.8B | 183 -> 410 | 186 -> 341 | 186 -> 225 |
| Bonsai-8B (Q1_0) | 77 -> 88 | 83 -> 149 | |
| Ternary-Bonsai-8B (Q2_0) | 49.8 -> 57.3 | 52.7 -> 61.7 | |
| Bonsai-27B (Q1_0) | 25.9 -> 28.4 | 26.3 -> 31.9 | 26.4 -> 26.9 |

### Server (OpenAI chat API, 4-turn chat with a document in turn 1, streamed)
| | cold start | time to first token, turn 1 / 2 / 3 / 4 | generation tok/s per turn |
|---|---|---|---|
| llama-server | 2.15 s | 0.569 / 0.102 / 0.103 / 0.106 s | 41.9 / 43.4 / 42.7 / 41.3 |
| ours-server, plain | **1.91 s** | **0.498** / 0.111 / 0.112 / 0.114 s | **45.5 / 47.0 / 46.2 / 44.7** |
| ours-server, n-gram (default) | 2.16 s | **0.493** / 0.111 / 0.112 / 0.114 s | **62.2** / 44.6 / 48.5 / **55.8** |

### Several users at once (server `--parallel`, chat, 200 tokens each, total tok/s)
| | 1 user | 4 users | 5 users |
|---|---|---|---|
| Bonsai-8B, llama-server (`-np 4 -kvu`, q8 KV) | 31.6 | 51.1 | |
| Bonsai-8B, ours-server (int8 KV) | **86.0** | **141.3** | **152.0** |
| Llama-3.2-3B, llama-server | 53.2 | 70.4 | 100.0 |
| Llama-3.2-3B, ours-server | **61.8** | **152.7** | **172.6** |

### Gemma 4 (Q4_0 QAT, int8 KV, tok/s; llama.cpp Vulkan with q8_0 KV + flash attention)
| | prompt 512 | decode @512 | decode @4096 | server 1 / 4 / 5 users |
|---|---|---|---|---|
| E2B, llama.cpp | 3354 | 62.4 | 59.4 | 61.9 / 128.4 / 135.7 |
| E2B, ours | **3778** | **70.0** | **64.4** | **72.6 / 195.7 / 232.5** |
| E4B, llama.cpp | 1016 | 35.0 | 33.6 | 34.4 / 75.9 |
| E4B, ours | **1092** | **38.3** | **37.2** | **38.9 / 103.4** |

Quality vs llama.cpp (same GGUF): E2B mean KL 0.001 over 84 positions and 0.0025 over 1604 (sliding window active), E4B
0.0007, top-1 98-100%; our greedy continuations match llama.cpp's token for token (one near-tie on E2B).
Prompts skip the work of the KV-sharing layers for all rows but the last (as llama.cpp does).

**MTP drafting** (server `--mtp <drafter.gguf>`, Gemma 4's own drafter; greedy chat answers, 400 tokens, one user, tok/s):

| | code edit | summarize | story |
|---|---|---|---|
| E2B, llama.cpp plain / with MTP (`--spec-draft-n-max 2`, its best) | 60 / 89 | 61 / 107 | 61 / 81 |
| **E2B, ours plain / with MTP** | 66 / **126** | 68 / **172** | 68 / **116** |
| E4B, ours plain / with MTP | 37 / 92 | 38 / 84 | 38 / 60 |

Since 2026-12-17 greedy output is bit for bit plain decoding (draft checks run on the decode step's matvec settings),
which costs up to ~14% here (before: E2B 129 / 200 / 127, E4B 98-122 / 87-111 / 60-63); sampled requests keep the faster
settings.

Sampled (temperature 1): E2B 60 -> 124 / 139 / 102. The drafter reads the target's KV cache; its drafts match llama.cpp's
token for token where both engines have the same text, and every emitted token is the target's own pick
(`ours tfcheck`: mismatches only at near-ties, as with n-gram drafts).

### Phi-4 mini (Q4_K_M, int8 KV, tok/s; llama.cpp Vulkan with q8_0 KV + flash attention)
| | prompt 512 | decode @512 | decode @4096 | server 1 / 4 users |
|---|---|---|---|---|
| llama.cpp | 591 | 43.0 | 38.5 | 42.2 / 97.1 |
| ours | **675** | **47.0** | **42.4** | **46.7 / 122.6** |

Quality: instruct mean KL 0.0008 vs llama.cpp Vulkan, top-1 100%. The reasoning model is numerically touchy: ours vs llama.cpp
Vulkan mean KL ~0.015, while llama.cpp's own CPU vs Vulkan differ by 0.076 (its greedy text diverges at token 19).

## Supported models
Weights: Q4_K, Q5_K, Q6_K, Q3_K, Q1_0, Q2_0, Q4_0 (GGUF; F16 only for Gemma 4's
small per-layer projection, stored as Q8_0); architectures qwen3, llama, mistral3 (head dim 128), qwen35 (Qwen3.5 hybrid:
Gated DeltaNet + gated attention, head dim 256; n-gram speculative decoding and int8 KV, no draft model for it yet), and
gemma4 E2B / E4B (head dims 256 sliding window / 512, shared KV layers, per-layer inputs with their table in system RAM,
soft-capped logits; no MoE 26B-A4B), phi3 (Phi-4 mini: fused Q5_K qkv and gate | up, RoPE on 96 of 128 dims, LongRoPE).
Tested GGUFs: the models in the tables above. Per-model launch shapes live in `models/tune/` (a model without a file
there runs with defaults).

## Command-line tools
`gen`, `bench` and the checks take prompts as token ids: a text file of numbers separated by spaces (`.tok`, examples
in `tools/prompts/`). Make one with the server running:
`curl -s localhost:8090/tokenize -d '{"content":"your text"}' | python3 -c 'import json,sys; print(*json.load(sys.stdin)["tokens"])' > p.tok`
```
build/native/engines/ours/ours gen <model.gguf> <prompt.tok> 512 1     # greedy, n-gram speculation (token ids in)
build/native/engines/ours/ours pp|bench|check|kld ...                   # benchmarks and quality gates (see ours.cpp main)
build/native/engines/ours/ours-server serve <model.gguf> --port 8090    # OpenAI-compatible server: docs/SERVER.md
```

## Settings
`OURS_CTX` (context per user, default 4096), `OURS_KV8=1` (int8 KV cache, half the memory), `OURS_DRAFT_MODEL` (draft
model for `gen` spec 2/3), `OURS_TEMP` / `OURS_TOP_P` / `OURS_TOP_K` / `OURS_MIN_P` / `OURS_SEED` (sampling for `gen`,
default greedy). Other `OURS_*` variables in `ours.cpp` are for testing and tuning (e.g. `OURS_EXACT=1` with `check`:
verify passes in the exact form, Gemma rows bit for bit decode; `OURS_LDUMP=file`: logits rows; `ours pfsplit <model> <n>
<piece>`: a prompt in pieces gives the same last logits, and the time of a short last piece; `OURS_NOSHARED=1`: no drafts in shared passes).

## Tools and results
`tools/bench.py` (harness: cooldown, 5 reps, telemetry), `tools/spec_bench.py`, `tools/server_bench.py`, `tools/parallel_bench.py`,
`tools/quality.py` (wikitext KLD gate), `tools/check_all.sh` (all models, all paths vs llama.cpp; `OURS_BIN=` another build),
`tools/tune_matvec.py` / `tools/tune_verify.py` (per-model launch shapes in `models/tune/`). What is in `results/`:
[`results/README.md`](results/README.md).

## License
MIT, see [`LICENSE`](LICENSE). Use it freely; keep the copyright notice.
