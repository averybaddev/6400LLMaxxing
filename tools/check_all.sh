#!/bin/bash
# Regression check on every test model: logits vs llama.cpp (72-ish positions) through decode, prefill and verify passes.
cd "$(dirname "$0")/.."
O=${OURS_BIN:-build/native/engines/ours/ours}; R=~/models/ref  # OURS_BIN: another build
MODES=("" "OURS_KV8=1" "OURS_PREFILL=72" "OURS_VERIFY=2" "OURS_VERIFY=4" "OURS_VERIFY=8" "OURS_KV8=1 OURS_VERIFY=4")
check() {  # model ref [env...]
  local m=$1 r=$2; shift 2
  for mode in "${MODES[@]}"; do
    printf "%-38s %-26s " "$(basename $m .gguf)" "${mode:-decode}"
    env "$@" $mode $O check $m $r 2>/dev/null | tail -1
  done
}
check ~/models/Qwen3-4B-Instruct-2507/Qwen3-4B-Instruct-2507-Q4_K_M.gguf $R/ref_logits_q4km.bin
check /mnt/ssd1tb/models/Qwen3Guard-Gen-4B/Qwen3Guard-Gen-4B.Q4_K_M.gguf $R/ref_Qwen3Guard-Gen-4B.Q4_K_M.bin
check /mnt/ssd1tb/models/Llama-3.2-3B-Instruct/Llama-3.2-3B-Instruct-Q4_K_M.gguf $R/ref_Llama-3.2-3B-Instruct-Q4_K_M.bin
check /mnt/ssd1tb/models/Shieldstral-1.0-3B/Shieldstral-1.0-3B-Q4_K_M.gguf $R/ref_Shieldstral-1.0-3B-Q4_K_M.bin
check /mnt/ssd1tb/models/Bonsai-8B-GGUF/Bonsai-8B-Q1_0.gguf $R/ref_Bonsai-8B-Q1_0.bin
check /mnt/ssd1tb/models/Ternary-Bonsai-8B-Q2_0-upstream/Ternary-Bonsai-8B-Q2_0_g64.gguf $R/ref_Ternary-Bonsai-8B-Q2_0_g64.bin
check /mnt/ssd1tb/models/test-quants/Ministral-3-14B-Q1_0-speedtest.gguf $R/ref_Ministral-3-14B-Q1_0-speedtest.bin OURS_CTX=2048
check /mnt/ssd1tb/models/Qwen3-8B-unsloth/Qwen3-8B-Q3_K_S.gguf $R/ref_Qwen3-8B-Q3_K_S.bin OURS_CTX=2048
check /mnt/ssd1tb/models/Qwen3-0.6B-unsloth/Qwen3-0.6B-Q6_K.gguf $R/ref_Qwen3-0.6B-Q6_K.bin
# Qwen3.5 hybrid (Gated DeltaNet): verify passes keep the state and commit() replays the accepted rows
MODES=("" "OURS_KV8=1" "OURS_PREFILL=72" "OURS_PREFILL=40" "OURS_VERIFY=2" "OURS_VERIFY=4" "OURS_VERIFY=8" "OURS_KV8=1 OURS_VERIFY=4")
check /mnt/ssd1tb/models/Qwen3.5-0.8B-unsloth/Qwen3.5-0.8B-Q4_K_M-requant.gguf $R/ref_Qwen3.5-0.8B-Q4_K_M-requant.bin
check /mnt/ssd1tb/models/Bonsai-27B-GGUF/Bonsai-27B-Q1_0.gguf $R/ref_Bonsai-27B-Q1_0.bin OURS_CTX=2048
# Gemma 4 (E2B / E4B, Q4_0): no GEMM rows in OURS_PREFILL beyond one micro-batch; sliding window needs > 512 positions (ref_gemma-4-E2B_long)
MODES=("" "OURS_KV8=1" "OURS_PREFILL=84" "OURS_VERIFY=4" "OURS_VERIFY=16" "OURS_KV8=1 OURS_VERIFY=8")
check ~/models/Gemma4-E2B-QAT/gemma-4-E2B_q4_0-it.gguf $R/ref_gemma-4-E2B_q4_0.bin
check ~/models/Gemma4-E4B-QAT/gemma-4-E4B_q4_0-it.gguf $R/ref_gemma-4-E4B_q4_0.bin
# Phi-4 mini (phi3: fused Q5_K qkv, fused gate|up, RoPE on 96 of 128 dims, LongRoPE short factors at ctx 4096). The reasoning
# model is touchy: llama.cpp's own CPU and Vulkan logits differ by mean KL ~0.08 there, ours vs Vulkan ~0.015.
MODES=("" "OURS_KV8=1" "OURS_PREFILL=82" "OURS_VERIFY=4" "OURS_VERIFY=8")
check /mnt/ssd1tb/models/Phi-4-mini-instruct/Phi-4-mini-instruct-Q4_K_M.gguf $R/ref_Phi-4-mini-instruct-Q4_K_M.bin
check /mnt/ssd1tb/models/Phi-4-mini-reasoning/Phi-4-mini-reasoning-Q4_K_M.gguf $R/ref_Phi-4-mini-reasoning-Q4_K_M.bin
# multi-slot passes (server --parallel): each slot's logits as when it runs alone, scattered KV pages
for m in /mnt/ssd1tb/models/Bonsai-8B-GGUF/Bonsai-8B-Q1_0.gguf /mnt/ssd1tb/models/Llama-3.2-3B-Instruct/Llama-3.2-3B-Instruct-Q4_K_M.gguf; do
  printf "%-38s %-26s " "$(basename $m .gguf)" "multitest KV8"; OURS_KV8=1 OURS_CTX=2048 $O multitest $m 2>/dev/null | head -1
done
for m in E2B E4B; do  # Gemma: real text (it amplifies rounding on synthetic tokens)
  printf "%-38s %-26s " "gemma-4-$m" "multitest KV8"; OURS_KV8=1 OURS_CTX=2048 $O multitest ~/models/Gemma4-$m-QAT/gemma-4-${m}_q4_0-it.gguf $R/ref_gemma-4-E2B_long.bin 2>/dev/null | head -1
done
