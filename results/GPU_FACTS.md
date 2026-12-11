# RX 6400 measured facts (Step 0, 2026-12-11)

Source: `results/gpu_facts.json` (`native/micro/vkmicro`, Vulkan, Mesa RADV 26.2.4). Perf level `high`, power cap 43 W, sclk 2320 MHz, mclk 1000 MHz (16 Gbps GDDR6). The gpu2 lane (llama-server) was loaded but idle.

| Item | Spec | Measured |
|---|---|---|
| VRAM read | 128 GB/s | **127.0 GB/s** (99%) |
| VRAM write / copy (read+write) | | 123 / 100–106 GB/s |
| L2 (working set ≤ 1 MB) | | ~1.15 TB/s (wave64) |
| Infinity Cache (2–16 MB) | 16 MB | **461 GB/s**, flat up to 16 MB, then falls straight to VRAM speed |
| FP32 FMA | 3.56 TFLOPS | 3.21 (wave64), 2.66 (wave32) |
| FP16 packed FMA | 7.1 TFLOPS | **7.06** (wave64), 5.17 (wave32) |
| int8 `dot4` (`v_dot4_i32_i8`) | 14.25 TOPS | **12.8** (wave64), 10.7 (wave32): present and accelerated |
| int4 `dot8` | | not reachable from Vulkan/SPIR-V (only 4x8 packed is exposed) |
| LDS per workgroup | 64 KB | 64 KB; wave32 and wave64 both selectable |
| Matrix units | none | none (no `VK_KHR_cooperative_matrix` on RADV for this chip) |
| VRAM total / free | 4 GB | 4080 MiB; **4020 MiB free with nothing loaded** (no display on this card); 1805 MiB beside the idle gpu2 lane |
| ROCm/HIP | | not installed, not tested yet |

Consequences:
- Decode ceiling stays at 127 GB/s of weight streaming: Qwen3-4B Q4 (~2.4 GB) → ~53 tok/s max.
- Activations plus up to ~16 MB of the KV cache can live in Infinity Cache at 3.6× VRAM speed.
- Prefill: int8 `dot4` gives ~1.8× packed FP16, so an int8-activation prefill path is worth building.
- For these ALU loops wave64 beats wave32; re-check per kernel.

Measurement traps already hit (kept here so they aren't repeated):
- Results that use only some vector lanes let the compiler delete the other chains, so every lane must feed the output.
- A repeat loop inside the shader makes each wave re-read its own slice from cache, so cache sweeps use one dispatch per pass.
