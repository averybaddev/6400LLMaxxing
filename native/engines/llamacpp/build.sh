#!/bin/sh
# Baseline: upstream llama.cpp, Vulkan only, tuned for this CPU. Memory-capped build (an unbounded build once OOM-killed the desktop).
set -e
cd "$(dirname "$0")"
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
systemd-run --user --scope -q -p MemoryMax=10G cmake --build build -j6 --target llama-bench llama-perplexity llama-cli llama-server llama-quantize
git -C src log -1 --format='%H %cd' > build/COMMIT
# Reference logits dumper used to check our engine
g++ -O2 -std=c++17 -Wno-deprecated-declarations dump_logits.cpp -Isrc/include -Isrc/ggml/include -Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/build/bin" -o build/bin/dump_logits
