# Step 1: llama.cpp Vulkan baseline on the RX 6400 (2026-12-11)

llama.cpp `cc063c9` (Vulkan, RADV Mesa 26.2.4), `-ngl 99 -ub 512 -b 2048`, F16 KV cache, perf level `high`, 43 W cap.
5 repetitions per test, each run in its own process after a cooldown to the starting temperature. Spread across runs was ≤ 0.2%.
Raw per-run JSON: `results/raw/step1-baseline/`. Quality: `results/quality/`.

## Speed (median tok/s, best flash-attention setting in bold)

| Model | FA | pp512 | pp2048 | pp8192 | tg128 | tg512 | Peak VRAM |
|---|---|---|---|---|---|---|---|
| Q4_0 (2.38 GB) | on | **683.6** | 573.2 | **353.1** | **44.97** | **44.39** | 3834 MiB (pp8192) |
| Q4_0 | off | 671.2 | **596.5** | (76, not run) | 43.55 | 42.64 | |
| Q4_K_M (2.50 GB) | on | **557.4** | 481.6 | **316.1** | **43.04** | **42.51** | 3950 MiB (pp8192) |
| Q4_K_M | off | 548.8 | **497.9** | | 41.69 | 40.81 | |

Generation draws about 37 W and prompt processing about 40 W, against a 43 W cap: 0.83–0.90 J per generated token, 0.06–0.12 J per prompt token.

## Quality (wikitext-2 test, n_ctx 512, 100 chunks, the same 25.6k scored positions, vs F16)

| Model | Mean KLD | 99% KLD | Top-1 agreement | PPL (F16 = 10.566) | PPL ratio |
|---|---|---|---|---|---|
| Q4_0 | 0.0482 | 0.396 | 89.9% | 10.803 | 1.0225 |
| Q4_K_M | **0.0255** | **0.217** | **92.5%** | 10.878 | 1.0295 |

## Share of the bandwidth ceiling (tg128, weights streamed once per token, 127 GB/s measured)

| Model | Effective GB/s | Share | Ceiling tok/s |
|---|---|---|---|
| Q4_0 | 106.9 | 84% | 53.4 |
| Q4_K_M | 107.5 | 85% | 50.8 |

## Notes
- Bar to beat at equal quality: **Q4_K_M at 557 pp512 / 43.0 tg128** (or Q4_0 numbers, if our format matches Q4_0's KLD of 0.048).
- Generation has ≤ 19% headroom from kernels alone, so the big wins must come from speculative decoding and sub-4-bit weights.
- Prompt processing reaches ~5.5 TOPS on Q4_0, about 43% of the measured int8 `dot4` peak (12.85 TOPS): the most headroom is here.
- Long context: pp8192 needs flash attention (76 → 353 tok/s). tg128 with 4096 tokens already in context falls to 35 tok/s (FA on). A q8_0 KV cache gives pp8192 345 tok/s in a single run, but lowers quality, so it isn't used in the main table.
- Not measured yet: multi-turn chat, 10-minute sustained run, cold start.
