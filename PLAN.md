# Local LLM Engine for One GPU — AMD Radeon RX 6400 (Xubuntu AI server)

## 0. Goal

Build an LLM inference engine for **my Xubuntu AI server's Radeon RX 6400, and nothing else**, then prove, fairly, how much faster it is than the standard engines.

1. **Benchmark** the standard engines on this GPU at their best settings.
2. Build **our own engine, hard-coded for this exact GPU**, and beat them at equal quality.
3. Expose it as a local server I can actually use: an OpenAI-compatible HTTP API, so existing chat front-ends work.

**Only one target: this RX 6400 in this machine.** Hard-coding for the exact chip (Navi 24, gfx1034, RDNA2) is encouraged. No runtime feature detection, no fallbacks for other GPUs, no Windows or macOS.

---

## 1. Hardware constraints

Values marked *(check)* are from spec sheets. Measure the real figures in step 0, and fill in the blanks.

| Item | Value | Consequence |
|---|---|---|
| GPU | Radeon RX 6400, Navi 24 (gfx1034), RDNA2, 12 compute units, about 2.3 GHz boost *(check)* | Single target; tune everything for it. |
| VRAM | **4 GB** GDDR6, 64-bit bus, about **128 GB/s** theoretical *(check)* | Bandwidth caps generation speed. 4 GB caps model size, and the desktop takes a slice if a display is attached (measure free VRAM). |
| On-chip cache | 16 MB Infinity Cache *(check)*; 64 KB shared memory (LDS) per workgroup | Keep activations, and if possible part of the KV cache, inside the 16 MB. Size tiles for the LDS. |
| Compute | About 3.6 TFLOPS FP32 and about 7 TFLOPS FP16 (packed) *(check)* | Prompt processing is compute-bound. **Check whether the int8/int4 dot-product instructions (`v_dot4_i32_i8`, `v_dot8_i32_i4`) exist on gfx1034.** If they do, an int8 prompt-processing path could double throughput. |
| Matrix units | **None.** RDNA2 has no WMMA (that arrived with RDNA3) | Everything is hand-written dot-product and FMA kernels. |
| Host link | PCIe 4.0 x4 | Only matters for loading weights and for any CPU↔GPU traffic per token, so avoid that traffic. |
| ROCm | gfx1034 is **not officially supported**; usually works with `HSA_OVERRIDE_GFX_VERSION=10.3.0` | Fragile. Vulkan compute is the safer primary path; decide in step 0 by measuring both. |
| Host | Xubuntu; CPU: 5600X, RAM: 32 GB | Weights load from system RAM; the CPU can run a draft model or tokenizer. |

### Rough generation-speed ceilings (from memory bandwidth)
- 4B model at 4-bit, about 2.4 GB of weights: about **53 tok/s** at 128 GB/s.
- 4B at 3-bit, about 1.8 GB: about **70 tok/s**.
- 8B at 3-bit, about 3.3 GB: about **38 tok/s**, if it fits next to the KV cache in 4 GB.
- Only **speculative decoding** or **fewer bits per weight** can go past these. Faster kernels cannot.

### Model targets
- **Main: Qwen3-4B-Instruct-2507 at 4-bit**, the same model as my phone project, so results compare across devices.
- Drafts: Qwen3-0.6B / 1.7B.
- Stretch: Qwen3-8B at 3-bit (or about 3.5 bits) within 4 GB of VRAM. No baseline does that on this card.
- Specialising for 1–2 chosen models is allowed and encouraged.

---

## 2. Development setup

- The Claude Code session runs **on the server itself**: local folder, local GPU.
- A new GitHub repo, created by me, cloned on the server.
- Toolchain: CMake, Ninja, Vulkan SDK (glslc or slangc, `vulkaninfo`), Mesa RADV driver; ROCm/HIP only if step 0 shows it works on gfx1034. Ask me before installing anything system-wide (sudo); I'll run those commands myself.
- **Watch the server's memory during builds.** Cap heavy builds, for example `systemd-run --user --scope -p MemoryMax=…`, a limited `-j`, and one link at a time. On a previous project an unbounded LTO build OOM-killed the desktop session.
- **Watch disk space.** Model weights, Python venvs (PyTorch pulls several GB) and SDK zips add up fast. Delete installers after extracting, and tell me what's taking space before it becomes a problem.
- Python scripts handle model conversion, quality checks (perplexity and KL-divergence) and plotting.

---

## 3. Repo layout (proposed)

```
/native
  /common            shared C ABI, tokenizer, timing, GPU telemetry probes
  /engines
    /llamacpp        llama.cpp (Vulkan build, plus ROCm/HIP build if it works)
    /others          any other baselines that run on this GPU
    /ours            OUR ENGINE (Vulkan compute, or HIP if step 0 says so)
  /bench             command-line benchmark runner (same harness for every engine)
  /micro             microbenchmarks (bandwidth, kernel throughput)
  /server            OpenAI-compatible HTTP server on top of our engine
/tools               Python: model conversion, quality evaluation, plots
/models              manifests only (no weights in git)
/results             benchmark JSON (committed) + generated charts
PLAN.md
```

### Common engine interface (C ABI)
```
engine_create(config) -> handle
engine_load(handle, model_path)
engine_prefill(handle, tokens[], n) -> stats
engine_decode_step(handle) -> token, stats
engine_reset(handle)              // clear KV cache
engine_get_stats(handle)          // VRAM peak, timings, backend info
engine_destroy(handle)
```
Every engine, ours and the baselines, sits behind this interface, so the harness treats them all the same way.

---

## 4. Baseline engines (configure each at its best)

1. **llama.cpp Vulkan backend.** The most likely strongest baseline on this card. Tune it: flash attention on and off, batch and micro-batch sizes, KV cache type.
2. **llama.cpp ROCm/HIP backend**, if it runs on gfx1034 with the override.
3. Optional, if they run on this card: MLC LLM (Vulkan), and anything else that targets RDNA2.

Record the exact build commit, flags and quantization for every engine. Use the closest matching quantization across formats.

---

## 5. Benchmark rules

**Workloads**
- `pp512`, `pp2048`, `pp8192`: prompt processing (prefill) speed.
- `tg128`, `tg512`: token generation (decode) speed.
- Multi-turn chat: 5 turns that reuse the existing context.
- Sustained run: 10 minutes of continuous generation, recording tok/s over time.
- Cold start: time from process launch to first token, including model load.

**Metrics:** time to first token, prompt tok/s, generation tok/s, sustained tok/s, peak VRAM, board power (amdgpu hwmon `power1_average`) and energy per token, GPU clock and temperature throughout.

**Quality gate:** perplexity on wikitext-2 (test split) plus KL-divergence against a full-precision (F16/BF16) reference, for **every** engine and model. Speed results are always shown next to quality; an engine can't win just by cutting precision.
- Make the reference once with `llama-perplexity --kl-divergence-base` (n_ctx 512, a fixed number of chunks), and score every engine on **the same tokens and the same scored positions**. For engines that don't expose per-position logits, write a small tool that reproduces llama.cpp's statistics (mean KLD, top-1 agreement, PPL ratio).

**Fairness**
- Same tokenizer for counting tokens, same prompts, same context length, greedy sampling.

**Repeatable conditions**
- Fixed GPU power profile: record `power_dpm_force_performance_level` and the power cap, and use the same for every engine.
- Cool down to the starting GPU temperature and clock before each repetition; log both throughout.
- At least 5 runs per test; report the median and min–max.
- Log free VRAM and RAM at the start of each session.

**Output:** one JSON file per repetition (system state, engine, model, quantization, workload, metrics), plus a summary per run.

---

## 6. Our engine: where the gains come from (priority order)

1. **Specialise for one model and one GPU.**
   - Fixed shapes and fully fused kernels (for example RMSNorm, matmul and rotary embedding together), compiled ahead of time for the exact matrix sizes.
   - Workgroup sizes, wave32/wave64 choice and LDS tiling picked for gfx1034's 12 compute units; no runtime dispatch.
   - One command buffer per token, recorded once and replayed, so the CPU never sits on the hot path.
2. **Generation close to the bandwidth ceiling.** Weight layouts designed so they stream through memory in one coalesced pass; aim for at least 85% of measured VRAM bandwidth. Use the 16 MB Infinity Cache for activations and the hot part of the KV cache.
3. **Fast prompt processing.** FP16 packed math, plus int8 activations with dot-product instructions if gfx1034 has them (measure in step 0), and flash-attention-style tiling for long contexts.
4. **Speculative decoding** (gets past the bandwidth ceiling):
   - prompt lookup / n-gram drafting (free);
   - a small draft model (Qwen3-0.6B) on the GPU, or on the host CPU if that's faster overall;
   - EAGLE-style draft heads, if the time is worth it.
5. **Below 4 bits plus a compressed KV cache.** 3-bit or about 3.5-bit vector/trellis quantization (QTIP-style) with custom unpacking kernels, and the KV cache at 8-bit or 4-bit. This is what fits an 8B model in 4 GB of VRAM. Checked by the quality gate.
6. **Usable server.** An OpenAI-compatible `/v1/chat/completions` endpoint with streaming, so existing front-ends work with our engine.

---

## 7. Phases

### Step 0: Groundwork and GPU facts (do first)
- Repo skeleton, CMake toolchain, Vulkan device query (`vulkaninfo`), and a check of whether ROCm/HIP works on gfx1034 with the override.
- **Bandwidth microbenchmark:** VRAM read, write and copy, plus a working-set sweep to find the Infinity Cache knee. Measure free VRAM with and without the desktop running.
- **Compute microbenchmark:** FP32, packed FP16, and the int8/int4 dot-product instructions, if present.
- Output: `results/gpu_facts.json` and a short report with real ceilings to replace the *(check)* values above.

### Step 1: Baselines and harness
- Benchmark runner for llama.cpp Vulkan (and ROCm if it works), with cooldown gating and 5 repetitions.
- Quality gate scripts and the F16 reference.
- First comparison table for the main 4B model.

### Step 2: Our engine v1 (generation)
- Hand-tuned generation for the main model, close to the bandwidth ceiling, at matched quality.

### Step 3: Our engine v2 (prompt processing)
- Fast prefill kernels (FP16 / int8 dot products), long-context attention.

### Step 4: Our engine v3 (speculative decoding and below 4 bits)
- Speculative decoding, 3-bit weights, compressed KV cache, and the 8B model within 4 GB of VRAM.

### Step 5: Server and report
- OpenAI-compatible server on our engine.
- Final report: our engine against every baseline, quality next to speed, and the share of the bandwidth ceiling each engine reaches.

---

## 8. Definition of "better"
Our engine counts as better only if, **at equal or better quality**, it beats the best baseline (usually llama.cpp Vulkan at its best settings) on:
- time to first token or prompt tok/s, **and/or**
- generation tok/s (with speculative decoding counted), **and/or**
- the largest model that runs within 4 GB of VRAM,

with results that repeat across at least 5 runs.
