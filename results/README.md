# Results

Start with [`FINAL_REPORT.md`](FINAL_REPORT.md): every number, how it was measured, and what each one means.

| File or folder | What it holds |
|---|---|
| `FINAL_REPORT.md` | The summary of all steps, with method and conclusions |
| `GPU_FACTS.md`, `gpu_facts.json` | Step 0: the card's measured bandwidth, compute and limits (`native/micro/vkmicro`) |
| `STEP1_BASELINE.md` | Step 1: llama.cpp Vulkan with its best settings, the bar to beat |
| `STEP2_PROGRESS.md` ... `STEP4_PROGRESS.md` | Lab notes of each step: generation, prompt processing, speculative decoding, low-bit weights |
| `quality/` | Logit checks against llama.cpp and wikitext KL-divergence runs (logs and JSON) |
| `tuning/` | Logs of the per-model launch-shape searches (the chosen shapes are in `models/tune/`) |
| `raw/<session>/` | One JSON file per benchmark run, written by `tools/bench.py`, `spec_bench.py` and `server_bench.py`; the reports name the session they used |
