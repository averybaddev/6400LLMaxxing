# Step 3 progress: our engine prompt processing (prefill), 2026-12-12

The prompt goes through in micro-batches of up to 512 tokens. All numbers at stock GPU voltage (0 mV), 5 reps, same harness as Step 1/2.

## Design
- `quant_rows`: activations to int8 once per stage (per-32 scale and scale·sum, like llama.cpp's q8_1), with the RMSNorm or the FFN's silu(gate)·up fused in.
- `gemm` (one variant per weight type: Q4_K, Q6_K, Q1_0, Q2_0): 64×64 output tile per workgroup, K step 128. The weight tile is unpacked to int8 in LDS (Q6_K as q−32, Q1_0 as ±1, Q2_0 as q−1, all signed and carry-free; Q4_K as unsigned nibbles with its min term from the activation sums). Each thread then does 4×4 outputs with `dot4`.
  - The weight tile's rows are 34 dwords apart (`uvec2` storage), so the 16 rows a wave reads land on 32 different LDS banks. The first version lost 3× here: the compiler had silently dropped a `[.][9]` padding column, which left a 16-way bank conflict.
- `attn_prefill`: causal flash attention. One wave = one KV head × 4 consecutive queries (16 rows with 4 heads per KV head) sharing every K/V read; one key per lane for the scores, online softmax with subgroup ops, 2 output dims per lane for P·V. Packed fp16 for partial sums (32-dim score pieces, 64-key P·V pieces), fp32 across them.
- RoPE and the embedding lookup take a batch dimension (same shaders as decode).
- One GPU submission per layer: the kernel resets the GPU when one job runs longer than about 2 s (an 8192-token prompt is far longer than that).
- Only the last row goes through the LM head (as llama-bench does). The `check`/`kld` modes compute all logits in 64-row slices (`OURS_PREFILL`).

## Speed (Qwen3-4B-Instruct-2507 Q4_K_M)

| | llama.cpp `cc063c9` FA on, ub 512 | ours v3b | gain | J/token llama.cpp → ours |
|---|---|---|---|---|
| pp512 | 549.9 | **635.4** | +15.5% | 0.074 → 0.063 |
| pp2048 | 478.2 | **565.3** | +18.2% | 0.087 → 0.074 |
| pp8192 | 315.3 | **379.6** | +20.4% | 0.129 → 0.111 |

## All test models (pp512 / pp2048, tok/s)

| Model | llama.cpp | ours v3b | gain |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 549.9 / 478.2 | **635.4 / 565.3** | +15.5% / +18.2% |
| Qwen3Guard-Gen-4B Q4_K_M | 549.8 / 478.2 | **634.9 / 565.2** | +15.5% / +18.2% |
| Llama-3.2-3B-Instruct Q4_K_M | 729.5 / 653.6 | **809.3 / 738.5** | +10.9% / +13.0% |
| Shieldstral-1.0-3B Q4_K_M | 673.5 / 596.5 | **773.6 / 698.2** | +14.9% / +17.0% |
| Bonsai-8B Q1_0 | 289.0 / 267.9 | **411.4 / 380.2** | +42.4% / +41.9% |
| Ternary-Bonsai-8B Q2_0 | 317.3 / 290.8 | **408.9 / 378.0** | +28.9% / +30.0% |
| Ministral-3-14B Q1_0 (speed test) | 165.9 / 158.0 | **240.4 / 228.7** | +44.9% / +44.7% |

v3b over v3: the next K step's global loads are issued before the current step's math (+9%), the Q6_K tile load is spread over all threads, and Q6_K scales are pre-multiplied floats (32-bit integer multiplies are quarter rate): Q6_K GEMM −20%.

## Quality
- Wikitext-2 gate through prefill, final v3b (100 chunks × 512, 25,500 positions): PPL 10.884 (llama.cpp 10.878), mean KLD 0.02534 (llama.cpp 0.02553), same top-1 92.47% (llama.cpp 92.46%). The whole gate now takes 2 minutes instead of 20.
- Long context, vs llama.cpp logits on a 2,977-token wikitext passage (last 417 positions): mean KL 0.000625 with fp16 attention, 0.000613 with fp32, 0.000638 for our decode path. Same top-1 at 98.8–99.3% of positions.
- Prefill matches llama.cpp on all 7 test models (72-position check, top-1 98.6–100%).
- Shieldstral (a safety classifier: wikitext perplexity is meaningless for it, llama.cpp itself reports 8e11) vs llama.cpp on the same file, 25,500 positions: mean KLD 0.00077; our float decode path gives the same (0.00073), so int8 isn't the cause.

## Where the time goes (pp512)
GEMMs ~86%, attention ~6%, the rest small. The Q4_K GEMM reaches about 35% of the dot4 peak. Its inner loop is ~60% `dot4`; the rest is the per-32 float scaling, which this layout can't avoid.

## Next ideas
- Attention is still the main cost at 8192: larger query tiles per wave.
