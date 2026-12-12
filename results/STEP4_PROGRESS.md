# Step 4: speculative decoding, 3-bit weights, int8 KV cache, an 8B model in 4 GB

All numbers: RX 6400 at stock voltage (0 mV), 5 repetitions with cooldown, median [min-max]. llama.cpp = the baseline
build (cc063c9, Vulkan, flash attention on, ub 512). Raw data: `results/raw/step4-8b`, `results/raw/step4-spec`.

## 1. Speculative decoding

Greedy decoding stays exact: drafted tokens are kept only where they equal the model's own greedy pick, so the output is
what plain decoding gives (identical on the code-edit prompt; on others it can split at a float near-tie, as batched and
single-token arithmetic round differently, same as in llama.cpp).

**Verify pass.** A batched matvec runs T tokens per weight read (`matvec_*` kernels with spec constant NC). Each
32-weight chunk is decoded once into registers (nibbles, scale products) and applied to every token; inputs are
quantized once per layer (`quant_rows`) and copied into LDS. Launch shapes per matrix kind and token count are tuned
(`tools/tune_verify.py`; fewer threads per row win as T grows: more lanes read the same input word, an LDS broadcast).
Attention: the flash-decoding kernel with one workgroup row per token (the prefill kernel left most CUs idle).

| verify pass, ctx 200 | T=1 (decode) | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M, ms | 22.1 | 22.9 | 24.0 | 25.7 | 27.4 | 29.4 | 31.4 | 33.3 |
| Qwen3-8B Q3_K_S, ms | 30.9 | 32.6 | 36.8 | 40.0 | 43.7 | 49.0 | 53.4 | 57.5 |

First untuned version: 32 / 58 / 129 ms for T = 2 / 4 / 8 (every token re-decoded the weights and re-quantized its input
in every workgroup).

**Drafts.**
- n-gram prompt lookup (free): the tokens that followed the latest earlier occurrence of the last 4, 3 or 2 tokens.
- Draft model: Qwen3-0.6B Q6_K in the same process (second engine, own KV cache, catches up on accepted tokens with its
  own batched pass), 4.8 ms per token.
- Policy: per source a running acceptance rate, per T a running pass cost (calibrated once at start); each step picks the
  draft length with the best expected tokens per second, or a plain step. A source that stops paying is skipped and
  re-tried later, so text that drafts badly runs at plain speed instead of slower.

**Results** (512 tokens, greedy, same token ids for both engines; llama-server with its speculative types):

| Qwen3-4B Q4_K_M, tok/s | code edit (1095-token prompt) | summarize (284) | story (34) |
|---|---|---|---|
| llama.cpp plain | 39.3 | 41.3 | 41.8 |
| llama.cpp `ngram-simple` | **193.8** [193.8-193.8] (476 accepted) | 51.6 (152) | 41.8 (0) |
| llama.cpp `ngram-mod` (fresh server per run) | 144.0 (455) | 42.3 (72) | 41.8 (0) |
| llama.cpp draft model (`draft-simple`, Qwen3-0.6B Q6_K, n-max 3) | 54.5 (382) | 45.0 (334) | 29.0 (237) |
| llama.cpp draft model, n-max 8 | 42.6 (450) | 24.5 (389) | 12.3 (276) |
| ours plain | 42.65 | 44.61 | 45.23 |
| ours n-gram | **203.35** [200.65-203.63] (439) | 82.61 (259) | 45.54 (7) |
| ours draft model | 97.94 (440) | 74.12 (351) | 52.59 (179) |
| ours n-gram + draft model (each step takes the source with the better expected rate) | 200.56 [199.23-204.55] (441) | **86.77** [83.13-87.64] (335) | **52.96** [52.13-53.76] (180) |

Best per engine: code edit llama.cpp 193.8 vs **ours 203.4 (+5%)**; summarize 51.6 vs **86.8 (+68%)**; story 41.8
(plain: every llama.cpp speculative type is equal or slower) vs **53.0 (+27%)**. Plain decoding: ours 42.7-45.2 vs
39.3-41.8 (+8%). n-gram + draft model is within 2% of the best mode on every prompt, so it is the server default
when a draft model is given. (`results/raw/step4-spec3`: ours; `step4-spec2`: llama.cpp n-gram types and draft model
with a fresh server per run; `step4-spec`: llama.cpp plain / draft-n8.)

How the code-edit gap closed (180 -> 203): 55 of 70 verify passes accepted all 7 drafted tokens, so the pass cost at
1100-1600 tokens of context mattered. Attention there gave each token its own workgroup row (9.7 ms of a 40.5 ms pass);
running the prefill attention kernel (one key per lane, 4 tokens x 4 heads per wave) with the keys split 16 ways cut it to
4.4 ms. Longer drafts do not pay on this card: a 16-token pass costs 70 ms (ALU-bound at ~21 instructions per 32-weight
chunk per token), vs 33 ms for 8.

Fairness notes: same token ids (`tools/prompts/*.tok`), greedy, 512 tokens, stop at end-of-turn, cooldown before each run.
llama.cpp's `ngram-mod` keeps an n-gram memory across requests: with the same prompt repeated it replays the previous
answer (205 / 143 / 84 tok/s on runs 2-5); it now gets a fresh server per run, as does every llama.cpp config.
llama.cpp's draft model loses speed here because each draft token costs a full decode step of the 0.6B model (about as
slow as on our side) and its draft length is fixed; ours drafts only when the running acceptance pays for it.

**Quality** (wikitext-2, 100 x 512, KLD vs F16): verify path (`OURS_VERIFY=4`, every logit from batched passes)
PPL 10.879, mean KLD **0.02536**, same top-1 92.46% (llama.cpp 10.878 / 0.02553 / 92.46%).

## 2. Q3_K weights and Qwen3-8B on the card

- Q3_K repacked like Q6_K: per 128-position unit three 16-byte loads (high-bit mask, 2-bit planes of both halves),
  packed 6-bit scales + d in one 16-byte header: 112 B per 256 weights (file: 110). Matvec, GEMM (q - 4 as int8 bytes,
  the Q6_K math path) and embedding lookup.
- Untied token embeddings stay in system RAM (one row per token, read over PCIe), as llama.cpp does: 260 MiB of VRAM saved.
- Qwen3-8B Q3_K_S: 3386 MiB of weights in VRAM; with a 2304-token f16 KV cache the process peaks at 3.9 GB.

| Qwen3-8B Q3_K_S | llama.cpp f16 KV | llama.cpp q8_0 KV | **ours f16 KV** | **ours int8 KV** |
|---|---|---|---|---|
| tg128 tok/s | 27.98 [27.96-28.00] | 27.58 | **33.11** [33.11-33.13] (+18%) | 33.09 |
| tg512 tok/s | 27.70 | 27.34 | **32.84** (+19%) | 32.84 |
| pp512 tok/s | 261.9 | 260.6 | **285.8** (+9%) | 285.3 |
| pp2048 tok/s | 244.6 | 242.9 | **271.3** (+11%) | 269.6 |
| J/token (tg128) | 1.51 | 1.53 | **1.26** | 1.26 |

Decode reads 3.55 GB per token in 30.2 ms: 117 GB/s, 92% of the measured 127 GB/s.

Quality against llama.cpp on the same file (KLD base = llama.cpp's own logits): mean KLD 0.00153, same top-1 98.36%, PPL
11.163 vs 11.072 (+0.8%). Section 4: against the F16 reference both engines are equal (KLD 0.15816 vs 0.15815).

## 3. int8 KV cache (`OURS_KV8=1`)

int8 per dimension with an f16 scale per 32 dims (absmax / 127, like llama.cpp's q8_0), scales after the int8 block
(`shaders/kv.glsl`): 136 bytes per head and position instead of 256. Written in `qk_rope` (clustered max/or across the
32 lanes of a group), read by both attention kernels through one load helper.

| Qwen3-4B, wikitext vs F16 | PPL | mean KLD | same top-1 |
|---|---|---|---|
| ours f16 KV (prefill path) | 10.884 | 0.02534 | 92.47% |
| ours int8 KV | 10.872 | 0.02566 | 92.46% |
| llama.cpp q8_0 KV | 10.875 | 0.02543 | 92.42% |

Qwen3-8B vs F16 with int8 KV: KLD 0.15756 (f16 KV 0.15816, llama.cpp 0.15815). Speed is unchanged at these contexts; the
KV cache is half the size (Qwen3-8B at 4096 tokens: 306 MiB instead of 576).

## 4. Qwen3-8B Q3_K_S quality against F16

Resolved: not a gap. Scored against an F16 reference (Qwen3-8B BF16, computed with llama.cpp on the RTX 5060 Ti + CPU,
PPL 10.341 on its own; `/mnt/ssd1tb/models/ref-kld/Qwen3-8B-F16-wt2-c512-100.kld`), both engines on the RX 6400:

| Qwen3-8B Q3_K_S vs F16 | PPL | mean KLD | KLD p99 | same top-1 |
|---|---|---|---|---|
| llama.cpp (FA, f16 KV) | 11.1627 | 0.158149 | 1.681 | 83.50% |
| ours (prefill path, f16 KV) | 11.1629 | 0.158157 | 1.692 | 83.56% |
| ours, int8 KV | 11.1421 | 0.157560 | 1.674 | 83.57% |
| ours, verify path (speculative, 4 tokens per pass) | 11.1658 | 0.158060 | 1.698 | 83.60% |

Equal quality. The 0.8% PPL difference against "llama.cpp on the same file" came from that base file: llama.cpp reports
PPL 11.07 while writing a KLD base, but 11.16 when it scores the same tokens against the F16 base (both runs n_seq 4 on
the RX 6400). Our engine gives 11.163 against either file, so the difference is inside llama.cpp's two modes, not ours.
Lesson: compare engines against a common higher-precision reference, not against each other.

## Other fixes in this step
- Q6_K fused gate/up was never implemented (the kernel had no push-constant room for a second matrix): every all-Q6_K
  model (e.g. the Qwen3-0.6B Q6_K draft) produced garbage. gate and up are built back to back, so one offset finds both.
- Readback copies now have explicit compute-to-transfer barriers.
