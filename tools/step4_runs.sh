#!/bin/bash
# Step 4 measurement queue (run after tuning): speculative decoding vs llama-server, Qwen3-8B Q3_K_S speed, quality gates.
set -x
cd "$(dirname "$0")/.."
M4=~/models/Qwen3-4B-Instruct-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
M8=/mnt/ssd1tb/models/Qwen3-8B-unsloth/Qwen3-8B-Q3_K_S.gguf
D=/mnt/ssd1tb/models/Qwen3-0.6B-unsloth/Qwen3-0.6B-Q6_K.gguf
OURS=build/native/engines/ours/ours
LB=native/engines/llamacpp/build/bin
REF4=~/models/ref/qwen3-4b-2507-f16-wt2-c512-100.kld
# 1. quality: verify path and int8 KV on Qwen3-4B (vs F16)
OURS_VERIFY=4 $OURS kld $M4 $REF4 100 > results/quality/ours-v4verify-q4_k_m.json 2> results/quality/ours-v4verify-q4_k_m.log
OURS_KV8=1 OURS_PREFILL=1 $OURS kld $M4 $REF4 100 > results/quality/ours-v4kv8-q4_k_m.json 2> results/quality/ours-v4kv8-q4_k_m.log
GGML_VK_VISIBLE_DEVICES=0 $LB/llama-perplexity -m $M4 -ngl 99 -c 512 -fa on -ctk q8_0 -ctv q8_0 --kl-divergence-base $REF4 --kl-divergence > results/quality/q4_k_m-kvq8.log 2>&1
# 2. Qwen3-8B Q3_K_S: llama.cpp base logits on the same file, then ours against it
B8=/mnt/ssd1tb/models/ref-kld/Qwen3-8B-Q3_K_S-llamacpp-wt2-c512-100.kld
[ -f $B8 ] || GGML_VK_VISIBLE_DEVICES=0 $LB/llama-perplexity -m $M8 -ngl 99 -c 512 -fa on --chunks 100 -f ~/models/datasets/dl/wikitext-2-raw/wiki.test.raw --kl-divergence-base $B8 > ${B8%.kld}.log 2>&1
OURS_CTX=2048 OURS_PREFILL=1 $OURS kld $M8 $B8 100 > results/quality/ours-v4-Qwen3-8B-Q3_K_S-vs-llamacpp.json 2> results/quality/ours-v4-Qwen3-8B-Q3_K_S-vs-llamacpp.log
OURS_CTX=2048 OURS_KV8=1 OURS_PREFILL=1 $OURS kld $M8 $B8 100 > results/quality/ours-v4kv8-Qwen3-8B-Q3_K_S-vs-llamacpp.json 2> results/quality/ours-v4kv8-Qwen3-8B-Q3_K_S-vs-llamacpp.log
# 3. speed, Qwen3-8B Q3_K_S (ctx 2048 so the f16 cache fits)
python3 tools/bench.py llamacpp --model $M8 --tag 8b-q3ks-fa1 --workloads pp512,pp2048,tg128,tg512 --session step4-8b -- -fa 1 -ub 512
python3 tools/bench.py llamacpp --model $M8 --tag 8b-q3ks-fa1-kvq8 --workloads pp512,pp2048,tg128,tg512 --session step4-8b -- -fa 1 -ub 512 -ctk q8_0 -ctv q8_0
OURS_CTX=2304 python3 tools/bench.py ours --model $M8 --tag 8b-q3ks --workloads pp512,pp2048,tg128,tg512 --session step4-8b
OURS_CTX=2304 OURS_KV8=1 python3 tools/bench.py ours --model $M8 --tag 8b-q3ks-kv8 --workloads pp512,pp2048,tg128,tg512 --session step4-8b
python3 tools/bench.py summary results/raw/step4-8b
# 4. speculative decoding, Qwen3-4B, real prompts
python3 tools/spec_bench.py --model $M4 --draft $D --session step4-spec
