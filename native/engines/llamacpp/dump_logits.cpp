// Reference for our engine: llama.cpp logits for a prompt plus greedy continuation, same GGUF, on the RX 6400.
// Usage: dump_logits <model.gguf> <prompt text> <n_gen> <out.bin>
// out.bin: int32 n_tok, int32 n_vocab, int32 tokens[n_tok], float logits[n_tok][n_vocab]  (logits[i] = prediction after tokens[0..i])
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 5) { fprintf(stderr, "usage: dump_logits model prompt n_gen out.bin\n"); return 1; }
  llama_backend_init();
  llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 99;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (!model) return 1;
  llama_context_params cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = 4096;
  llama_context* ctx = llama_init_from_model(model, cp);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);
  std::vector<llama_token> toks(4096);
  int n = llama_tokenize(vocab, argv[2], strlen(argv[2]), toks.data(), toks.size(), false, true);
  if (n < 0) return 1;
  toks.resize(n);
  int n_gen = atoi(argv[3]);
  std::vector<float> logits;
  llama_batch b = llama_batch_init(n, 0, 1);
  for (int i = 0; i < n; i++) { b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
  b.n_tokens = n;
  if (llama_decode(ctx, b)) return 1;
  for (int i = 0; i < n; i++) { float* l = llama_get_logits_ith(ctx, i); logits.insert(logits.end(), l, l + n_vocab); }
  for (int g = 0; g < n_gen; g++) {
    const float* l = &logits[logits.size() - n_vocab];
    int best = 0; for (int v = 1; v < n_vocab; v++) if (l[v] > l[best]) best = v;
    toks.push_back(best);
    b.n_tokens = 1; b.token[0] = best; b.pos[0] = toks.size() - 1; b.logits[0] = 1;
    if (llama_decode(ctx, b)) return 1;
    float* nl = llama_get_logits_ith(ctx, 0); logits.insert(logits.end(), nl, nl + n_vocab);
  }
  // the last row predicts a token we never fed; drop it so n_tok rows match n_tok tokens
  int nt = toks.size(); logits.resize((size_t)nt * n_vocab);
  FILE* f = fopen(argv[4], "wb");
  fwrite(&nt, 4, 1, f); fwrite(&n_vocab, 4, 1, f); fwrite(toks.data(), 4, nt, f); fwrite(logits.data(), 4, logits.size(), f); fclose(f);
  for (int i = n; i < nt; i++) { char buf[64]; int k = llama_token_to_piece(vocab, toks[i], buf, sizeof buf, 0, false); fwrite(buf, 1, k > 0 ? k : 0, stderr); }
  fprintf(stderr, "\n%d prompt + %d generated tokens\n", n, nt - n);
  llama_batch_free(b); llama_free(ctx); llama_model_free(model);
  return 0;
}
