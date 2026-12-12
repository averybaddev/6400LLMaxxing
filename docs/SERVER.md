# ours-server: OpenAI-compatible server on the RX 6400 engine

```
OURS_CTX=4096 build/native/engines/ours/ours-server serve <model.gguf> [--port 8090] [--host 127.0.0.1]
              [--spec 1] [--draft Qwen3-0.6B-Q6_K.gguf] [--alias name]
```

- `--spec`: 0 plain decoding, 1 n-gram prompt lookup, 2 draft model, 3 both (each step uses whichever source the
  running acceptance rates say pays more). Default: 1, or 3 when `--draft` (a model with the same tokenizer) is given.
  In chat (short turns after a long first prompt) mode 1 measured best (`results/raw/step5-server3`): the draft model
  first has to catch up on the prompt; mode 3 pays off on long free-form answers. Speculation is exact: greedy output is what plain greedy
  decoding gives (up to float rounding near ties).
- Context: `OURS_CTX` (default 4096). `OURS_KV8=1`: int8 KV cache (half the memory; needed for Qwen3-8B at 4096).
- Binds 127.0.0.1 by default. One generation at a time; a new request reuses the KV cache for the prefix it shares with
  the previous one (multi-turn chats only prefill the new turn), reported as `usage.prompt_tokens_details.cached_tokens`.

Options also: `--reasoning-format deepseek|none` (default deepseek: a `<think>` block goes to `reasoning_content`, as
llama-server does).

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`.
Request fields: `messages` / `prompt`, `max_tokens` (or `max_completion_tokens`), `temperature` (0 = greedy; > 0 sampled;
both use speculative decoding, exact for sampling), `top_p`, `top_k`, `seed`, `stop` (string or list), `stream`,
`stream_options.include_usage`. Responses carry OpenAI `usage` plus llama.cpp-style `timings`
(`prompt_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`).

Tokenizer and chat template come from libllama (vocabulary only; built from the baseline checkout in
`native/engines/llamacpp`), so prompts tokenize exactly as in llama-server. Built-in templates only (chatml, llama3, ...).

```
curl -s 127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```
