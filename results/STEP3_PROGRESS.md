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

| | llama.cpp `cc063c9` FA on, ub 512 | ours | gain | J/token llama.cpp → ours |
|---|---|---|---|---|
| pp512 | 549.9 | **582.6** | +6.0% | 0.074 → 0.067 |
| pp2048 | 478.2 | **524.8** | +9.7% | 0.087 → 0.078 |
| pp8192 | 315.3 | **362.4** | +14.9% | 0.129 → 0.116 |

## Quality
- Wikitext-2 gate through prefill (100 chunks × 512, 25,500 positions): PPL 10.878, mean KLD 0.02538 (llama.cpp 0.02553), same top-1 92.43% (llama.cpp 92.46%). The whole gate now takes 2 minutes instead of 20.
- Long context, vs llama.cpp logits on a 2,977-token wikitext passage (last 417 positions): mean KL 0.000625 with fp16 attention, 0.000613 with fp32, 0.000638 for our decode path. Same top-1 at 98.8–99.3% of positions.
- Prefill matches llama.cpp on all 7 test models (72-position check, top-1 98.6–100%).

## Where the time goes (pp512)
GEMMs ~86%, attention ~6%, the rest small. The Q4_K GEMM reaches about 35% of the dot4 peak. Its inner loop is ~60% `dot4`; the rest is the per-32 float scaling, which this layout can't avoid.

## Next ideas
- Overlap the next K step's global loads with the current compute (13% gap between full and compute-only at pp512).
- Q6_K GEMM tile load (slower than Q4_K for the same shape).
- Attention is still the main cost at 8192: larger query tiles per wave.
