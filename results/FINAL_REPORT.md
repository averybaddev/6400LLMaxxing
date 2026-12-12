# Final report: an LLM engine hard-coded for the RX 6400, against llama.cpp Vulkan

Hardware: AMD Radeon RX 6400 (Navi 24, gfx1034, 12 CUs, 4 GB GDDR6 at 127 GB/s measured, 16 MB Infinity Cache, no matrix
units), 43 W cap, stock voltage. Baseline: llama.cpp `cc063c9`, Vulkan, flash attention on, ub 512 (its best settings,
Step 1). Every speed number: 5 runs, each after a cooldown to the starting temperature, median (spread under 1% unless
noted). Quality: wikitext-2 test, 100 chunks of 512, the same 25,500 scored positions, KL divergence against F16 logits.
Step reports: `GPU_FACTS.md`, `STEP1_BASELINE.md`, `STEP2_PROGRESS.md` (generation), `STEP3_PROGRESS.md` (prompt
processing), `STEP4_PROGRESS.md` (speculative decoding, 3-bit weights, int8 KV, 8B). Raw per-run JSON in `results/raw/`.

## Verdict against the plan's definition of "better" (equal or better quality, repeatable over 5 runs)

| Criterion | Result |
|---|---|
| Prompt processing | **Better** on all 8 test models: +9% to +45% (Qwen3-4B pp512/2048/8192 +15/+18/+20%) |
| Generation | **Better** on all 8: +9% plain (Qwen3-4B), up to 2.7x (1-bit); with speculative decoding 1.05x (code edit), 1.7x (summarize) and 1.27x (story) llama.cpp's best mode |
| Largest model in 4 GB | **Tie**: both run Qwen3-8B Q3_K_S fully on the card (ours 18% faster); a 14B 1-bit model runs on both (ours 2.4x faster) |
| Quality | **Equal or better** everywhere measured: Qwen3-4B KLD 0.02534 vs 0.02553; Qwen3-8B 0.15816 vs 0.15815 |

## 1. Main model: Qwen3-4B-Instruct-2507 Q4_K_M

| | llama.cpp | **ours** | gain |
|---|---|---|---|
| Generation tg128 / tg512, tok/s | 43.01 / 42.47 | **46.90 / 46.36** | +9.0% / +9.2% |
| Generation, 4000 tokens in context | 34.28 (q8_0 KV 34.88) | **38.06** (int8 KV **40.22**) | +11.0% (int8 vs q8_0: +15.3%) |
| Prompt pp512 / pp2048 / pp8192, tok/s | 549.9 / 478.2 / 315.3 | **635.4 / 565.3 / 379.6** | +15.5 / +18.2 / +20.4% |
| Energy, generation / prompt (pp512), J/token | 0.90-0.93 / 0.074 | **0.86-0.90 / 0.063** | -4% / -15% |
| 10 minutes non-stop generation | 40.85 tok/s, no throttling | **43.94 tok/s**, no throttling | +7.6% |
| Quality vs F16: PPL / mean KLD / same top-1 | 10.878 / 0.02553 / 92.46% | **10.884 / 0.02534 / 92.47%** | equal |
| Quality, speculative verify path | | 10.879 / **0.02536** / 92.46% | equal |
| int8 KV cache vs q8_0 KV | 10.875 / 0.02543 / 92.42% | 10.872 / 0.02566 / 92.46% | equal (+0.9% KLD) |

**Share of the ceilings.** Generation streams the weights once per token: ours 2.49 GB x 46.9 = 117 GB/s, **92%** of the
measured 127 GB/s (llama.cpp 85%). Prompt processing: ours 5.1 TOPS, 40% of the measured int8 dot4 peak (12.85 TOPS;
llama.cpp 4.4 TOPS, 34%). On Qwen3-8B Q3_K_S: ours 93% of bandwidth, llama.cpp 77%.

### Speculative decoding (512 tokens, greedy, exact)
| tok/s | code edit (1095-token prompt) | summarize (284) | story (34) |
|---|---|---|---|
| llama.cpp plain | 39.3 | 41.3 | 41.8 |
| llama.cpp best speculative type (fresh server per run) | 193.8 (`ngram-simple`) | 51.6 (`ngram-simple`) | 41.8 (none helps) |
| ours plain | 42.7 | 44.6 | 45.2 |
| **ours, n-gram + Qwen3-0.6B draft (adaptive)** | **200.6** (n-gram only: 203.4) | **86.8** | **53.0** |

Drafts are kept only where they equal the model's own greedy choice, so output equals plain greedy decoding (up to float
near-ties). The policy tracks acceptance per draft source and the measured cost of each verify size, and drafts only when
that pays: text that drafts badly runs at plain speed instead of slower (llama.cpp's draft model costs 31% on the story).

### Speculative decoding with sampling (extra, after the report: temperature 0.7, top_p 0.9, 512 tokens, 3 runs)
Drafts are deterministic proposals, so a draft token x is accepted with probability p(x) and a rejection draws from p
without x: the output has exactly the sampler's distribution (`ours samptest` checks the rule). llama.cpp with top_k 0,
min_p 0, same seeds. tok/s, median:

| | code_edit | summarize | story |
|---|---|---|---|
| llama.cpp plain | 37.92 | 39.71 | 40.29 |
| llama.cpp ngram-simple | 164.19 | 49.78 | 40.25 |
| llama.cpp draft (0.6B) | 54.52 | 45.32 | 28.90 |
| ours plain | 42.05 | 43.71 | 43.21 |
| ours n-gram | **191.65** | 80.09 | 43.28 |
| ours draft (0.6B) | 92.60 | 71.41 | **50.37** |
| ours n-gram + draft | 189.82 | **83.11** | 49.50 |

### Server (`ours-server` vs `llama-server`, OpenAI chat API, 4-turn chat with a document in turn 1, streamed)
| | cold start | time to first token, turn 1 / 2 / 3 / 4 | decode tok/s per turn |
|---|---|---|---|
| llama-server (plain; its n-gram types gave the same) | 2.15 s | 0.569 / 0.102 / 0.103 / 0.106 s | 41.9 / 43.4 / 42.7 / 41.3 |
| ours-server, plain | **1.91 s** | **0.498** / 0.111 / 0.112 / 0.114 s | **45.5 / 47.0 / 46.2 / 44.7** |
| ours-server, n-gram (default) | 2.16 s | **0.493** / 0.111 / 0.112 / 0.114 s | **62.2** / 44.6 / 48.5 / **55.8** |

Both servers reuse the KV cache across turns. Our follow-up turns are ~9 ms slower to the first token (prefill of a short
new turn has a fixed per-layer cost we have not optimised). Raw data: `results/raw/step5-server*`, `step5-sustained`.

## 2. Every test model

Generation tg128 and prompt pp512, tok/s (llama.cpp -> ours); quality: logits vs llama.cpp on the same file match on all
paths (`tools/check_all.sh`: decode, prefill, verify 4/8, int8 KV; top-1 97-100% over 67-72 positions).

| Model | weights | tg128 | pp512 | notes |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Q4_K_M | 43.0 -> **46.9** | 550 -> **635** | |
| Qwen3Guard-Gen-4B | Q4_K_M | 43.0 -> **46.9** | 550 -> **635** | |
| Llama-3.2-3B-Instruct | Q4_K_M | 54.0 -> **58.6** | 730 -> **809** | |
| Shieldstral-1.0-3B | Q4_K_M | 48.6 -> **55.3** | 674 -> **774** | classifier; KLD vs llama.cpp 0.0008 |
| Qwen3-8B | Q3_K_S | 28.0 -> **33.1** | 262 -> **286** | vs F16: KLD 0.15816 vs 0.15815 |
| Bonsai-8B | Q1_0 | 32.7 -> **87.5** | 289 -> **411** | KLD vs llama.cpp 0.00027 |
| Ternary-Bonsai-8B | Q2_0 | 48.8 -> **54.3** | 317 -> **409** | KLD vs llama.cpp 0.00021 |
| Ministral-3-14B (speed test quant) | Q1_0 | 18.7 -> **45.6** | 166 -> **240** | quality not meaningful (made for speed only) |
| Bonsai-27B (Qwen3.5 hybrid, extra) | Q1_0 | 9.58 -> **27.0** | 78.0 -> **114** | KLD vs llama.cpp 0.00013, top-1 100%; full speed up to ctx 3072 (f16 KV) or 6144 (int8 KV) |
| Qwen3.5-0.8B (hybrid, extra) | Q4_K_M* | 131.1 -> **189.4** | 3105 -> 2966 | KLD 0.0006; *re-quantized from Q8_0 for testing |

Qwen3.5 (extra, after the report): 3 of 4 layers are Gated DeltaNet (linear attention with a 128x128 state per head),
every 4th is gated attention with head dim 256 and partial RoPE. New kernels: `gdn_conv` (causal conv + SiLU), `gdn_step`
(the delta rule, state kept in registers across the micro-batch, plus the gated RMS norm), `attn_dec` (head dim 256, any
GQA ratio); `qk_rope` / `attn_merge` / the KV cache took a head-dim parameter. llama.cpp's 27B prefill needs `-ub 64`
(512 resets the GPU); its tg is far below bandwidth, ours reads the 3.4 GB of weights at ~100 GB/s.
Speculative decoding on Qwen3.5 (n-gram drafts, greedy output identical): a verify pass reads the DeltaNet state without
writing it and keeps each layer's conv input and beta/alpha; `commit(n)` then replays the n accepted rows into the state.
256 tokens, one run, tok/s plain -> n-gram: 0.8B code_edit 183 -> 410, summarize 186 -> 341, story 186 -> 225;
27B 26.1 -> 27.8, 26.5 -> 30.4, 26.6 -> 27.2. The 27B gains little: a 1-bit model's extra verify tokens are compute-bound
on this card (~10-15 ms each vs 38 ms per decode step), its replies (with thinking) repeat little of the prompt, and a
0.8B draft model does not fit next to it in 4 GB.
int8 KV now also for head dim 256 (scales per 32 dims, as for 128): Bonsai-27B keeps full speed (pp512 114, tg128 27.0)
up to ctx 6144 (f16 KV: 3072; 7168+ spills). Re-check of the 4B int8 KV after tonight's attention changes, wikitext
KLD vs F16: 0.025666 (was 0.025660); f16 KV 0.025407.
1-bit verify kernel (extra): with several rows per thread, each int8 input slice is read from LDS once for all rows (and
both gate/up matrices). Verify of 4 / 8 tokens: Bonsai-8B 62.6 / 124.8 -> 24.0 / 36.4 ms (decode 12.3), Bonsai-27B
82.8 / 232 -> 69.1 / 129.6 ms (decode 38.0). n-gram speculation, 256 tokens: Bonsai-8B summarize 83 -> 149 tok/s,
code_edit 77 -> 88; Bonsai-27B summarize 26.3 -> 31.9, code_edit 25.9 -> 28.4. Decode keeps the old path (1% faster there). Q2_0 (Ternary-Bonsai-8B) took the same path plus verify tuning: T=4 38.3 -> 27.2 ms,
T=8 69.4 -> 42.0 ms; n-gram speculation code_edit 49.8 -> 57.3, summarize 52.7 -> 61.7 tok/s.

## 3. Where the gains came from
1. **One model, one GPU** (Step 2): fused kernels per matrix shape (norm into matvec input, residual add, gate/up + SiLU),
   launch shapes tuned per shape (`models/tune/*.cfg`), the whole token in one submit with GPU-side argmax, flash-decoding
   attention. Weights repacked at load (lossless) into streams that load in 16-byte pieces.
2. **int8 activations + `dot4`** everywhere (decode, prefill, verify), quantized once per stage, like llama.cpp's q8_1 but
   fused. The low-bit formats (Q1_0, Q2_0) gain most: llama.cpp dequantizes them to floats.
3. **Prefill GEMM** (Step 3): LDS tiles laid out conflict-free (the compiler had silently dropped a padding column: 3x),
   next K step's loads in flight during the math, Q6_K scales as floats (32-bit integer multiplies are quarter rate);
   one GPU submission per layer (the kernel resets the GPU on jobs over ~2 s).
4. **Speculative decoding** (Step 4): a verify pass that reads each weight once for up to 8 tokens (25.7 ms for 4 tokens
   vs 22.1 for one), n-gram and draft-model drafts with an adaptive policy.
5. **Q3_K, int8 KV, embeddings in system RAM** (Step 4): Qwen3-8B fits in 3.4 GB of VRAM.

## 4. Things that did not work (kept for the record)
- Verify passes over 8 tokens: ALU-bound on this card (16 tokens: 70 ms vs 33 for 8); kept as an option, off by default.
- Attention sharing K/V reads across verify tokens with subgroup reductions: slower than one workgroup per token; the
  prefill kernel with a key split won instead.
- A -50 mV undervolt left by an earlier session made results nondeterministic (rare NaN chunks); everything here is at 0 mV.

## 5. Open items / next steps
- Long-context decode (done after the report, extra 1): the decode attention kernel now reads V with 16-byte loads and sums rows
  with a 16-lane clustered add, and short contexts use fewer, longer splits (at least 96 positions each). Attention at 4000
  tokens: f16 KV 5.38 -> 5.04 ms per token (now at the memory-bandwidth limit, ~117 GB/s), int8 KV 5.05 -> 3.71 ms. Short
  contexts got cheaper too (attention + merge at 128 tokens: 0.54 -> 0.47 ms). tg128 46.77 -> 46.96; all 9 models pass
  `tools/check_all.sh` (now also int8-KV decode and 2-token verify).
- Qwen3.5: a head-dim-256 prefill attention kernel, a Qwen3.5 draft model (state snapshot).
- ROCm/HIP comparison (planned for after Vulkan): not done.
- Q5_K and IQ formats are not supported (Q3_K_M mixes in Q5_K).
