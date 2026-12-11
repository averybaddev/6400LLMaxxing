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
**Still to do:** the full quality gate (KLD vs the F16 reference on the 25.6k wikitext positions) through our own engine. That needs a reader for llama.cpp's `.kld` file.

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
