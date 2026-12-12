#!/bin/bash
# tg128/tg512, 5 reps, llama.cpp (FA on) vs ours, for every extra model. Usage: tools/bench_models.sh <session> [tag-suffix]
set -e; cd "$(dirname "$0")/.."; S=$1; X=${2:-}
for m in /mnt/ssd1tb/models/Qwen3Guard-Gen-4B/Qwen3Guard-Gen-4B.Q4_K_M.gguf \
         /mnt/ssd1tb/models/Shieldstral-1.0-3B/Shieldstral-1.0-3B-Q4_K_M.gguf \
         /mnt/ssd1tb/models/Llama-3.2-3B-Instruct/Llama-3.2-3B-Instruct-Q4_K_M.gguf; do
  t=$(basename $m .gguf | tr 'A-Z' 'a-z' | cut -c1-14)
  python3 tools/bench.py llamacpp --model $m --tag "$t-llamacpp$X" --session $S --workloads tg128,tg512 -- -fa 1 -ub 512 | tail -2
  python3 tools/bench.py ours --model $m --tag "$t-ours$X" --session $S --workloads tg128,tg512 | tail -2
done
