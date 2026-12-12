# 6400LLMaxxing: an LLM inference engine hard-coded for the AMD Radeon RX 6400

Vulkan compute engine for one GPU (Navi 24, 4 GB, 127 GB/s), measured against llama.cpp Vulkan at equal quality.
**Results: [`results/FINAL_REPORT.md`](results/FINAL_REPORT.md)** (plan: `PLAN.md`, step reports in `results/`).

Faster than llama.cpp on every test model at equal quality: generation +9% (Qwen3-4B Q4_K_M) to 2.7x (1-bit), prompt
processing +9% to +45%, speculative decoding up to 87 tok/s on summarization (llama.cpp 52); Qwen3-8B Q3_K_S runs fully on
the card at 33 tok/s (llama.cpp 28).

## Build
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
native/engines/llamacpp/build.sh   # the baseline (and libllama for ours-server's tokenizer)
```
Needs the Vulkan SDK (glslc) and Mesa RADV. Supported weights: Q4_K, Q6_K, Q3_K, Q1_0, Q2_0 (GGUF); architectures qwen3,
llama, mistral3 (head dim 128), and qwen35 (Qwen3.5 hybrid: Gated DeltaNet + gated attention, head dim 256; n-gram
speculative decoding, no int8 KV or draft model for it yet).

## Run
```
build/native/engines/ours/ours gen <model.gguf> <prompt.tok> 512 1     # greedy, n-gram speculation (token ids in)
build/native/engines/ours/ours pp|bench|check|kld ...                   # benchmarks and quality gates (see ours.cpp main)
build/native/engines/ours/ours-server serve <model.gguf> --port 8090    # OpenAI-compatible server: docs/SERVER.md
```
Environment: `OURS_CTX` (context, default 4096), `OURS_KV8=1` (int8 KV cache), `OURS_DRAFT_MODEL` (draft model for `gen` spec 2/3).

## Tools
`tools/bench.py` (harness: cooldown, 5 reps, telemetry), `tools/spec_bench.py`, `tools/server_bench.py`,
`tools/quality.py` (wikitext KLD gate), `tools/check_all.sh` (all models, all paths vs llama.cpp),
`tools/tune_matvec.py` / `tools/tune_verify.py` (per-model launch shapes in `models/tune/`).
