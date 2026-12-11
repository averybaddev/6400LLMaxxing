# Step 2 design: our generation path (Qwen3-4B, RX 6400, Vulkan)

## Goal and bar
Beat llama.cpp Vulkan generation **at equal quality**: Q4_K_M runs tg128 at **43.0 tok/s**, using 85% of the 127 GB/s we measured.
- Target: **≥ 47 tok/s** (93% of bandwidth). Stretch: 50 tok/s.
- The hard limit for this file size is 50.8 tok/s. Going past it is Step 4 (speculative decoding, fewer bits).

## Model facts (from the GGUF)
36 layers, hidden size 2560, FFN 9728, 32 query heads and 8 KV heads of dimension 128 (GQA 4:1), QK-norm, RoPE base 5e6, vocabulary 151,936.
**The embeddings are tied:** the LM head reuses `token_embd` (Q6_K, 319 MB), which is **13% of the bytes read per token**.
Q4_K_M mixes types: most matrices are Q4_K; half the layers have `attn_v` and `ffn_down` in Q6_K.

## Decision 1: weights are the same as Q4_K_M, repacked losslessly
v1 loads the Q4_K_M GGUF and **repacks the same quantized values** into our own GPU layout at load time.
Because the weights are identical, quality matches by construction; the quality gate still checks it.
New quantization formats wait until Step 4.
- The repack splits each 256-weight block into one stream of 4-bit and 6-bit values and one stream of scales, interleaved so that each wave makes fully coalesced 16-byte loads and every byte is read exactly once.
- Scales are pre-decoded to f16 pairs (scale, min) where that doesn't add bytes per token, or kept packed if it does: measure both.

## Decision 2: about 5 fused dispatches per layer
| # | Kernel | Fuses |
|---|---|---|
| 1 | `attn_in` | RMSNorm (each workgroup recomputes it from the 10 KB input, which stays in cache) → Q, K and V matvec in one dispatch → QK-norm → RoPE → write K/V into the cache. Each workgroup owns whole heads, so the norm and rotation run in registers. |
| 2 | `attn` | Split-K "flash decoding" over the KV cache (GQA: 4 query heads share each K/V read), then the merge step. |
| 3 | `attn_out` | O-projection matvec + residual add |
| 4 | `ffn_in` | RMSNorm → gate and up matvec → SiLU(gate)·up |
| 5 | `ffn_out` | Down-projection matvec + residual add |
| end | `head` | Final norm → LM head matvec → argmax (greedy) on the GPU |

That is about 182 dispatches per token instead of roughly 400; dispatch and barrier gaps should be ≤ 3% of the time per token.

## Decision 3: the CPU is off the hot path
- The argmax kernel writes the next token id to the GPU, and the next step's embedding lookup reads it there. Generating N tokens means replaying the same pre-recorded command buffer; positions sit in a small GPU buffer (ReBAR) that is advanced on the GPU.
- The CPU only reads back the 4-byte token id, one step behind, for streaming. It never blocks the GPU.

## Decision 4: tune the matvec for gfx1034
- Wave64 won the ALU tests in Step 0; per-kernel re-check. Workgroup size and rows per workgroup are chosen per matrix shape with spec constants (2560→4096, 2560→1024, 4096→2560, 2560→9728, 9728→2560, 2560→151936).
- Weight-only dequant to f32 FMA vs. activation→int8 + `dot4`: measure both. The ALU budget is about 14 flops per weight at 127 GB/s, so either should keep up; the goal is latency hiding.
- Grid sized to keep all 12 CUs busy on the small matrices (K/V are only 1.5 MB each and would otherwise starve the GPU).

## Decision 5: the KV cache at depth
At F16 the KV cache costs 147 KB per token, so reading it at depth 4096 means **600 MB per generated token**. That's why llama.cpp drops to 35 tok/s there.
v1 uses an F16 KV cache to match the baseline. Step 4 tries 8-bit and 4-bit KV, under the quality gate.

## Correctness ladder (each stage must pass before speed work)
1. Unit check of each kernel against a numpy reference (dequant, norm, RoPE, attention) using real tensors from the GGUF.
2. Whole model: logits match llama.cpp on the same GGUF within tolerance (top-1 identical, max |Δ| small) for a prompt and 128 greedy tokens.
3. Quality gate: KLD vs. the F16 reference on the same 25.6k positions (100 wikitext-2 chunks), scored via the decode path (about 20 min). Needs a reader for llama.cpp's `.kld` file. **Pass = mean KLD ≈ 0.0255 (Q4_K_M).**
4. Speed: `tools/bench.py` with the same rules as the baseline (tg128 and tg512, 5 runs, cooldown).

## Code layout
`native/engines/ours/`: C++17 + raw Vulkan (same style as `native/micro`), GLSL compiled by glslc at build time, model dimensions baked in as spec constants. The C ABI from PLAN.md (`engine_create/load/prefill/decode_step/...`). For v1, prefill runs token by token through the decode path; fast prefill is Step 3. Token ids come in from outside; the tokenizer arrives with the server (Step 5).

## Order of work
1. GGUF loader + repack + upload. 2. Kernels in the order of the table, each unit-checked. 3. Whole-token command buffer + logits match. 4. Quality gate. 5. Profile per kernel (timestamps), tune the matvec until the target is reached.

Not a fit for parallel agents: steps 1–5 build on each other. Parallel work comes later (tokenizer, server, extra benchmark workloads, Step 4 pieces).
