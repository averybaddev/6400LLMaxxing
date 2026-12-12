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
| ours plain | 42.6 | 44.5 | 45.2 |
| ours n-gram | 179.9 [179.3-182.3] (439) | 81.2 (258) | 45.6 (10) |
| ours draft model | 90.7 (435) | 72.7 (348) | 53.1 (184) |
| ours n-gram, else draft model | 176.2 (440) | **84.2** [83.1-85.6] (333) | **53.1** [52.9-53.9] (182) |

Best per engine: code edit llama.cpp 193.8 vs ours 179.9 (**-7%**: its drafts run up to 16 tokens, ours up to 7, so it
needs half the verify passes); summarize 51.6 vs **84.2 (+63%)**; story 41.8 (plain; every llama.cpp speculative type is
equal or slower) vs **53.1 (+27%)**. Our plain decoding is 6-8% faster than llama.cpp's at these context lengths.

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
11.163 vs 11.072 (+0.8%). That is a larger gap than on the 1-2 bit models (0.0002-0.0003) or Shieldstral (0.0008):
see section 4.

## 3. int8 KV cache (`OURS_KV8=1`)

int8 per dimension with an f16 scale per 32 dims (absmax / 127, like llama.cpp's q8_0), scales after the int8 block
(`shaders/kv.glsl`): 136 bytes per head and position instead of 256. Written in `qk_rope` (clustered max/or across the
32 lanes of a group), read by both attention kernels through one load helper.

| Qwen3-4B, wikitext vs F16 | PPL | mean KLD | same top-1 |
|---|---|---|---|
| ours f16 KV (prefill path) | 10.884 | 0.02534 | 92.47% |
| ours int8 KV | 10.872 | 0.02566 | 92.46% |
| llama.cpp q8_0 KV | 10.875 | 0.02543 | 92.42% |

Qwen3-8B vs llama.cpp same file with int8 KV: KLD 0.00267, PPL ratio 1.0063. Speed is unchanged at these contexts; the
KV cache is half the size (Qwen3-8B at 4096 tokens: 306 MiB instead of 576).

## 4. Open: the Qwen3-8B Q3_K_S gap

QGAP

## Other fixes in this step
- Q6_K fused gate/up was never implemented (the kernel had no push-constant room for a second matrix): every all-Q6_K
  model (e.g. the Qwen3-0.6B Q6_K draft) produced garbage. gate and up are built back to back, so one offset finds both.
- Readback copies now have explicit compute-to-transfer barriers.
