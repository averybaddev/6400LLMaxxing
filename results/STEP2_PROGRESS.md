# Step 2 progress: our engine v1 (generation) — 2026-12-11

Same Q4_K_M weights as llama.cpp, repacked losslessly; Vulkan, RX 6400 only. 5 reps per test, same harness and cooldown rules as the baseline.

| Engine (Qwen3-4B Q4_K_M) | tg128 | tg512 | Power | J/token |
|---|---|---|---|---|
| llama.cpp Vulkan `cc063c9`, FA on | 43.04 | 42.51 | 36.3–37.6 W | 0.84–0.88 |
| **ours v1c** | **45.02 (+4.6%)** | **44.52 (+4.7%)** | 40.3–40.8 W | 0.90–0.92 |

That's 88% of the 127 GB/s measured bandwidth (llama.cpp: 85%). Spread across 5 runs was ≤ 0.05%.

## Correctness
`ours check` against llama.cpp logits on the same GGUF (prompt + 64 greedy tokens, 72 positions): **top-1 identical at every position**, mean KL(llama.cpp ‖ ours) = 0.00025, max 0.0027.
For scale, Q4_K_M vs F16 has a mean KLD of 0.0255, so the engines differ 100× less than quantization does. Our activations are F32 where llama.cpp rounds them to 8-bit.
Checked the same way on three more models: Llama-3.2-3B (top-1 98.6%, KL 0.00012), Qwen3Guard-Gen-4B (98.6%, 0.00039), Shieldstral-1.0-3B (mistral3 + YaRN, 100%, 0.00014).

**Formal quality gate** (`ours kld`, wikitext-2, 100 chunks × 512, 25,500 positions, vs the F16 reference, same positions as llama-perplexity):

| Engine | PPL | PPL ratio | mean KLD | KLD p99 | same top-1 |
|---|---|---|---|---|---|
| llama.cpp Q4_K_M | 10.878 | 1.0295 | 0.0255 | 0.217 | 92.46% |
| **ours Q4_K_M** | **10.875** | **1.0292** | **0.0245** | **0.207** | **92.62%** |

Passed: ours is at least as close to F16 as llama.cpp at identical weights.

## 2026-12-12: undervolt found and removed; fair re-run at stock voltage
Our engine had rare run-to-run differences (about 1 in 3,000 decode steps, sometimes NaN); llama.cpp was perfectly repeatable and a 37 TB VRAM read test was clean.
Cause: the RX 6400 core was undervolted by 50 mV (LACT). With the offset at 0 mV, 29/29 passes of `ours determinism` (512 tokens) were bit-identical, twice.
The llama.cpp baselines above were also taken undervolted, so both engines were re-run at 0 mV (session `step2-0mv`):

| Engine (Qwen3-4B Q4_K_M, 0 mV) | tg128 | tg512 | Power | J/token |
|---|---|---|---|---|
| llama.cpp Vulkan `cc063c9`, FA on | 43.01 | 42.47 | 38.5–39.7 W | 0.90–0.93 |
| **ours v1d** | **44.38 (+3.2%)** | **43.83 (+3.2%)** | 41.8–42.2 W | 0.94–0.96 |

At stock voltage we run close to the 43 W cap, so we lost ~1.5% and llama.cpp lost nothing. That makes power efficiency (int8 + dot4) more valuable than it looked.
v1d also undoes a 0.9 ms/token slowdown from the multi-model work: the per-stage barrier had widened to host+transfer source stages (0.7 ms), and the attention score loop is back to one clustered reduction per position.

### Other models (0 mV, each with its own tuned launch table, session `step2-models`)
Same harness, 5 reps, llama.cpp `cc063c9` FA on. Tok/s, median.

| Model (Q4_K_M) | arch | llama.cpp tg128 / tg512 | ours tg128 / tg512 | gain |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | qwen3 | 43.01 / 42.47 | 44.38 / 43.83 | +3.2% |
| Qwen3Guard-Gen-4B | qwen3 | 43.02 / 42.49 | 44.51 / 43.92 | +3.4% |
| Llama-3.2-3B-Instruct | llama (llama3 RoPE, tied head) | 54.04 / 53.51 | 55.32 / 54.70 | +2.2–2.4% |
| Shieldstral-1.0-3B | mistral3 (YaRN) | 48.61 / 48.14 | 52.51 / 51.99 | +8.0% |

We win on all four. Our energy per token is 2–5% higher (we draw 41–42 W against the 43 W cap, llama.cpp 37–40 W).

## v2: int8 activations + dot4 (default since 2026-12-12)
Each matvec workgroup quantizes its input to int8 per 32 values (absmax/127, like llama.cpp's q8_1) in LDS; Q4_K nibbles and Q6_K 6-bit values meet it in `dotPacked4x8` (v_dot4_i32_i8). Own launch tables (`models/tune/<model>.q8.cfg`). `OURS_Q8=0` keeps the float path.

Quality gate (Qwen3-4B, 100 chunks): PPL 10.879, mean KLD 0.02547 (llama.cpp 0.02553), same top-1 92.51% (llama.cpp 92.46%). Equal to llama.cpp; the float path is a little closer to F16 (0.0245). Deterministic (9/9 passes bit-identical).

| Model (Q4_K_M, 0 mV) | llama.cpp tg128 / tg512 | ours v2 tg128 / tg512 | gain | J/token ours vs llama.cpp |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 43.01 / 42.47 | **46.90 / 46.36** | +9.0 / +9.2% | 0.86–0.90 vs 0.90–0.93 |
| Qwen3Guard-Gen-4B | 43.02 / 42.49 | **46.90 / 46.35** | +9.0 / +9.1% | |
| Llama-3.2-3B-Instruct | 54.04 / 53.51 | **58.60 / 57.97** | +8.4 / +8.3% | |
| Shieldstral-1.0-3B | 48.61 / 48.14 | **55.34 / 54.76** | +13.8 / +13.8% | |

GPU time per token (Qwen3-4B, short context): 21.4–22.0 ms, vs 23.0 for the float path; ideal at 127 GB/s is 19.6 ms.

## 1-bit and 2-bit models (Q1_0, Q2_0), 2026-12-12
New `matvec_lowbit.comp` on the int8 input path: Q1_0 bits spread to bytes with one multiply (`n * 0x00204081 & 0x01010101`) and a dot4; Q2_0 2-bit fields reordered at load so one shift + mask gives 4 consecutive weights. Weights repacked into a bit stream + an f16 scale stream. Ragged row counts (vocab 151669) are handled.
Logits vs llama.cpp on the same file (72 positions): top-1 identical everywhere, mean KL 0.0001-0.0005.
Ministral-14B-Q1_0 is our own requantization of the Q4_K_M file: a valid speed test, but its text is garbage (not trained for 1 bit).

| Model (0 mV, 5 reps) | llama.cpp tg128 / tg512 | ours tg128 / tg512 | speedup | J/token llama.cpp → ours |
|---|---|---|---|---|
| Bonsai-8B Q1_0 (1.10 GiB) | 32.72 / 32.44 | **87.51 / 85.56** | 2.67× | 1.23 → 0.41 |
| Ministral-3-14B Q1_0 (2.2 GiB) | 18.66 / 18.55 | **45.64 / 45.04** | 2.45× | 2.23 → 0.86 |
| Ternary-Bonsai-8B Q2_0 (g64) | 48.82 / 48.15 | **54.25 / 53.53** | +11% | 0.83 → 0.72 |

Quality vs llama.cpp on the same file (wikitext-2, 100 chunks × 512, 25,500 positions; base = llama.cpp's own logits, stored in /mnt/ssd1tb/models/ref-kld):

| Model | PPL llama.cpp | PPL ours | ratio | mean KLD | same top-1 |
|---|---|---|---|---|---|
| Bonsai-8B Q1_0 | 14.461 | 14.474 | 1.0010 | 0.00027 | 99.11% |
| Ternary-Bonsai-8B Q2_0 | 11.755 | 11.764 | 1.0007 | 0.00021 | 99.35% |

The engines differ ~100× less than 4-bit quantization differs from F16 (0.025). The 0.07-0.1% PPL gap is the int8 input rounding (llama.cpp keeps these types' activations in float); it's well inside the ±0.22-0.29 PPL error bar.

The tuned launch shapes matter much more here (untuned: 32 tok/s on Bonsai-8B): with tiny weights, the per-workgroup input load + int8 quantization is a large part of the work, and bigger row blocks spread it.

## Where the time goes (22.1 ms GPU per token at short context; ideal 19.6 ms)
- Matvec stages run at 92–124 GB/s. The biggest single loss is FFN gate+up: 114 GB/s, ~0.9 ms per token.
- Non-matrix stages (RoPE, 2-part attention, argmax, partial-sum folds) cost about 0.5 ms, mostly barrier time.
- Attention at depth: flash-decoding with GQA-shared K/V reads. At context 2048 it takes 2.9 ms per token (bandwidth-bound), and the whole token 25.2 ms.

## What was tried
- Per-shape launch tuning (`tools/tune_matvec.py`): big win; the attention output went from 56 to 104 GB/s.
- 2-way K split for the Q4_K FFN down: 92 → ~110 GB/s.
- Reusing the loaded input across several row blocks per workgroup: no gain. Skipping the norm in gate+up (an invalid run, timing only): saves just 0.25 ms, so per-workgroup setup isn't the main loss.

## Next ideas (ranked)
1. int8 activations + `dot4` in the matvec (as llama.cpp does): 4× less LDS and ALU work. Should cut power and may help occupancy.
2. Prefetch the next matrix into the 16 MB Infinity Cache during the latency-bound attention stages, when DRAM is idle.
3. Fewer stages: fold QK-norm + RoPE into the Q/K matvec epilogue (one workgroup = one head), and the attention merge into fewer barriers.
4. 8-bit KV cache (Step 4), which matters at depth.
