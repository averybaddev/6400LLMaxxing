# ours-server: OpenAI-compatible server on the RX 6400 engine

```
OURS_CTX=4096 build/native/engines/ours/ours-server serve <model.gguf> [--port 8090] [--host 127.0.0.1]
              [--spec 1] [--draft Qwen3-0.6B-Q6_K.gguf] [--alias name] [--parallel 1] [--kv-pool tokens]
              [--temp 0.8 --top-p 0.95 --top-k 40 --min-p 0.05 --seed -1] [--reasoning-format deepseek|auto|none]
```

- `--spec`: 0 plain decoding, 1 n-gram prompt lookup, 2 draft model, 3 both (each step uses whichever source the
  running acceptance rates say pays more). Default: 1, or 3 when `--draft` (a model with the same tokenizer) is given.
  In chat (short turns after a long first prompt) mode 1 measured best (`results/raw/step5-server3`): the draft model
  first has to catch up on the prompt; mode 3 pays off on long free-form answers. Speculation is exact: greedy output is what plain greedy
  decoding gives. Gemma 4: bit for bit (temperature 0: draft checks and shared passes run every row on the decode step's
  matvec settings, without FMA contraction), so the same request gives the same answer whatever the drafting, other users
  or prompt cache; costs ~15% of the one-user MTP speed at temperature 0 only. Other models: up to float rounding near ties.
- `--mtp drafter.gguf` (Gemma 4 E2B / E4B): the model's MTP drafter (`gemma4-assistant` GGUF, e.g.
  `gemma-4-E2B-it-qat-MTP-Q4_0.gguf`) as one more draft source next to the n-gram drafts (with `--spec 1` or `3`). It
  attends the target's own KV cache, so it needs no prompt of its own: up to 4 tokens per step (`OURS_MTP_N`), all at
  one position, as llama.cpp's `draft-mtp`. Gemma 4 E2B, one user, 400
  tokens: 68 -> 129 / 200 / 127 tok/s (code edit / summarize / story), llama.cpp Vulkan with its MTP: 89 / 107 / 81.
- Context: `OURS_CTX` (default 4096). `OURS_KV8=1`: int8 KV cache (half the memory; needed for Qwen3-8B at 4096).
- Binds 127.0.0.1 by default.
- `--parallel N` (default 1, max 16): N generations at once (llama-server `-np N -kvu`). Each may use the whole context
  (`OURS_CTX`); all share one KV pool of 256-token pages, `--kv-pool` tokens (default N x context, capped by free VRAM,
  at least one full context). Their decode steps run as one batched pass (each weight read once for all of them):
  Bonsai-8B 86 tok/s alone, 141 tok/s in total for 4 users, 152 for 5 (llama-server Vulkan: 31 / 51). Prompts are
  processed in arrival order; while one is, the generating users keep about a third of the GPU (prompt pieces of 128
  tokens). While one generation runs, its drafts get verify passes of their own; while several run, a few n-gram / MTP
  draft tokens per slot ride along in the shared pass (up to 8 rows), when the cost model says they pay. `--draft` needs `--parallel 1`;
  Qwen3.5 always runs one at a time.
- Prompt cache: a request goes to the idle slot holding the longest prefix of its prompt (multi-turn chats only prefill
  the new turn), reported as `usage.prompt_tokens_details.cached_tokens`. Idle slots' caches give way (least recently
  used first) when the pool runs short; a request that finds no room waits for a running one to end.
- `--cache-ram MiB` (default 8192, `-1` no limit, `0` off; llama-server's `-cram`): a sequence whose slot goes to another
  prompt, or whose pages are taken, is kept in host RAM (KV pages; Qwen3.5 its recurrent state); a later prompt that
  continues it more than its slot's cache does gets it back instead of a prefill (Qwen3-4B: a chat's next turn after 3
  other chats in 2 slots, 0.83 s instead of 2.84 s).

Images (Gemma 4 only): `--mmproj <file.gguf>` (the model's vision file), `--mmproj-threads 6`, `--image-min-tokens N`,
`--image-max-tokens N` (as llama-server; default llama.cpp's per-model budget, Gemma 4: 280 tokens per image of up to 1120).
Chat content parts `{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}` (base64 data URLs only) are
encoded by llama.cpp's mtmd on the CPU (the card's memory stays with the text model; as llama-server with
`--no-mmproj-offload`), then enter the model as embedding rows. Encoded images are cached by hash (16), and the prompt cache
treats the same image as the same tokens. `/props` reports `modalities.vision`. At the same image budget the prompts match
llama-server's token for token.

Options also: `--reasoning-format deepseek|none` (default deepseek: a `<think>` block goes to `reasoning_content`, as
llama-server does).

Endpoints: `GET /health`, `GET /v1/models`, `GET /props` (`total_slots`, `model_path`, `n_ctx`, sampling defaults, chat
template), `POST /tokenize`, `POST /detokenize`, `POST /v1/chat/completions`, `POST /v1/completions` (llama-server's fields), `POST /completion` (llama-server's own: prompt as a string or token ids,
`n_predict`, `cache_prompt`, `ignore_eos`; its response shape and `timings`; the site's lane load test uses it).
Chat requests also take `tools` / `tool_choice` / `parallel_tool_calls` (tool calls parsed as llama-server does),
`chat_template_kwargs` (e.g. `enable_thinking`) and `reasoning_effort`.
Request fields: `messages` / `prompt`, `max_tokens` (or `max_completion_tokens`), `temperature` (0 = greedy; > 0 sampled;
both use speculative decoding, exact for sampling), `top_p`, `top_k`, `min_p`, `seed` (defaults: the command line, else the GGUF's `general.sampling.*` recommendations, else
llama-server's 0.8 / 0.95 / 40 / 0.05, as llama-server picks them), `stop` (string or list), `stream`,
`stream_options.include_usage`. Responses carry OpenAI `usage` plus llama.cpp-style `timings`
(`prompt_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`).

Tokenizer and chat template come from libllama (vocabulary only; built from the baseline checkout in
`native/engines/llamacpp`), so prompts tokenize exactly as in llama-server. The chat template is the model's own Jinja template, rendered by llama.cpp's common library as in llama-server.

```
curl -s 127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```
