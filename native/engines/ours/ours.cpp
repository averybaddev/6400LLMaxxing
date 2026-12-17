// Our engine v1: llama-family decoders (qwen3, llama, mistral3) from Q4_K/Q6_K/Q1_0/Q2_0 GGUFs, weights repacked losslessly,
// on the RX 6400 only. Vulkan compute, decode path. Dimensions come from the GGUF; tuning per model in models/tune/.
//   ours check <model.gguf> <ref_logits.bin>   compare logits with llama.cpp position by position
//   ours bench <model.gguf> <n_prompt> <n_gen>  greedy decode speed (prompt fed token by token in v1)
#include <atomic>
#include <vulkan/vulkan.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <list>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)
static void die(const char* m) { fprintf(stderr, "%s\n", m); exit(1); }

// ---- Model shape, filled from the GGUF at load ----
constexpr uint32_t GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q8_0 = 8, GGML_Q3_K = 11, GGML_Q4_K = 12, GGML_Q5_K = 13, GGML_Q6_K = 14, GGML_Q1_0 = 41, GGML_Q2_0 = 42;

// ---- Minimal GGUF reader ----
struct Tensor { uint32_t type; std::vector<uint64_t> ne; uint64_t off; };
struct Gguf {
  uint8_t* map = nullptr; size_t size = 0, data = 0; std::map<std::string, Tensor> t;
  std::map<std::string, double> num; std::map<std::string, std::string> strs;  // scalar metadata
  std::map<std::string, std::vector<double>> arr;  // numeric / bool array metadata
  size_t p = 0;
  template <class T> T rd() { T v; memcpy(&v, map + p, sizeof v); p += sizeof v; return v; }
  std::string str() { uint64_t n = rd<uint64_t>(); std::string s((char*)map + p, n); p += n; return s; }
  void skip(uint32_t type) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) { str(); return; }
    if (type == 9) { uint32_t et = rd<uint32_t>(); uint64_t n = rd<uint64_t>(); for (uint64_t i = 0; i < n; i++) skip(et); return; }
    if (type > 12) die("bad GGUF metadata type"); p += sz[type];
  }
  void open(const char* path) {
    int fd = ::open(path, O_RDONLY); if (fd < 0) die("cannot open model");
    struct stat st; fstat(fd, &st); size = st.st_size;
    map = (uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (rd<uint32_t>() != 0x46554747) die("not a GGUF file");
    rd<uint32_t>(); uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>(); uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
      std::string k = str(); uint32_t ty = rd<uint32_t>();
      size_t at = p;
      switch (ty) {
        case 0: num[k] = rd<uint8_t>(); break; case 1: num[k] = rd<int8_t>(); break; case 2: num[k] = rd<uint16_t>(); break;
        case 3: num[k] = rd<int16_t>(); break; case 4: num[k] = rd<uint32_t>(); break; case 5: num[k] = rd<int32_t>(); break;
        case 6: num[k] = rd<float>(); break; case 7: num[k] = rd<uint8_t>(); break; case 8: strs[k] = str(); break;
        case 10: num[k] = (double)rd<uint64_t>(); break; case 11: num[k] = (double)rd<int64_t>(); break; case 12: num[k] = rd<double>(); break;
        case 9: {
          uint32_t et = rd<uint32_t>(); uint64_t n = rd<uint64_t>();
          if (et == 8 || et == 9) { p = at; skip(ty); break; }
          for (uint64_t j = 0; j < n; j++) { size_t q = p; skip(et); double v = 0;
            switch (et) { case 0: case 7: v = map[q]; break; case 1: v = (int8_t)map[q]; break; case 2: v = *(uint16_t*)(map + q); break;
              case 3: v = *(int16_t*)(map + q); break; case 4: v = *(uint32_t*)(map + q); break; case 5: v = *(int32_t*)(map + q); break;
              case 6: v = *(float*)(map + q); break; case 10: v = (double)*(uint64_t*)(map + q); break; case 11: v = (double)*(int64_t*)(map + q); break;
              case 12: v = *(double*)(map + q); break; }
            arr[k].push_back(v); }
          break;
        }
        default: p = at; skip(ty);
      }
      if (k == "general.alignment") align = num[k];
    }
    for (uint64_t i = 0; i < nt; i++) {
      std::string n = str(); Tensor x; uint32_t nd = rd<uint32_t>();
      for (uint32_t d = 0; d < nd; d++) x.ne.push_back(rd<uint64_t>());
      x.type = rd<uint32_t>(); x.off = rd<uint64_t>(); t[n] = x;
    }
    data = (p + align - 1) / align * align;
  }
  const Tensor& get(const std::string& n) { auto it = t.find(n); if (it == t.end()) die(("missing tensor " + n).c_str()); return it->second; }
  const uint8_t* ptr(const Tensor& x) { return map + data + x.off; }
  bool has(const std::string& n) const { return t.count(n) > 0; }
  double getn(const std::string& k, double def = NAN) { auto it = num.find(k); if (it != num.end()) return it->second; if (std::isnan(def)) die(("missing key " + k).c_str()); return def; }
};

static float h2f(uint16_t h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
static uint16_t f2h(float f) { _Float16 x = (_Float16)f; uint16_t h; memcpy(&h, &x, 2); return h; }

// ---- Vulkan ----
static VkDevice dev; static VkPhysicalDevice phys; static VkQueue queue;
struct Buf { VkBuffer b; VkDeviceMemory m; uint8_t* map; uint64_t addr; size_t size; };

enum Mem { DEV, BAR, SYS };  // VRAM only; VRAM mapped through ReBAR (CPU writes fine, reads uncached); cached system RAM
static Buf alloc(size_t size, Mem where) {
  bool host = where != DEV;
  Buf r{}; r.size = size;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = size;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VK(vkCreateBuffer(dev, &bi, nullptr, &r.b));
  VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, r.b, &req);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
  // Host-visible VRAM (ReBAR) lets us memcpy weights straight in; GPU reads are the same VRAM either way.
  VkMemoryPropertyFlags want = where == BAR ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                             : where == SYS ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                                            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++) {
    VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
    bool local = f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vis = f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if ((req.memoryTypeBits & (1u << i)) && (f & want) == want && (where == BAR || (where == DEV ? !vis : !local))) type = i;
  }
  if (type == UINT32_MAX) die("no suitable memory type");
  VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi}; ai.allocationSize = req.size; ai.memoryTypeIndex = type;
  VK(vkAllocateMemory(dev, &ai, nullptr, &r.m)); VK(vkBindBufferMemory(dev, r.b, r.m, 0));
  if (host) VK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, (void**)&r.map));
  VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; da.buffer = r.b;
  r.addr = vkGetBufferDeviceAddress(dev, &da);
  return r;
}

struct PC { uint64_t a[9]; uint32_t u0, u1, u2, u3; float f0, f1; };  // matches common.glsl
static VkPipelineLayout playout;
static std::string spvDir;

static VkPipeline pipe(const std::string& name, std::vector<uint32_t> spec, const std::vector<std::pair<uint32_t, uint32_t>>& ext = {}) {
  std::ifstream f(spvDir + "/" + name + ".spv", std::ios::binary);
  if (!f) die(("missing shader " + name).c_str());
  std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize = code.size(); si.pCode = (uint32_t*)code.data();
  VkShaderModule sm; VK(vkCreateShaderModule(dev, &si, nullptr, &sm));
  std::vector<VkSpecializationMapEntry> me;
  for (uint32_t i = 0; i < spec.size(); i++) me.push_back({i, 4 * i, 4});
  for (auto& [id, v] : ext) { me.push_back({id, (uint32_t)(4 * spec.size()), 4}); spec.push_back(v); }
  VkSpecializationInfo spi{(uint32_t)me.size(), me.data(), spec.size() * 4, spec.data()};
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo ss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; ss.requiredSubgroupSize = 64;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &ss, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
              VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", spec.empty() ? nullptr : &spi};
  ci.layout = playout;
  VkPipeline p; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
  vkDestroyShaderModule(dev, sm, nullptr);
  return p;
}

// ---- Model on the GPU ----
struct Mat { uint32_t type, rows, K; uint64_t a0, a1, a2; };
struct Layer {
  Mat q, k, v, o, gate, up, down; uint64_t attn_norm, ffn_norm, q_norm, k_norm;
  uint32_t li = 0;  // index among the layers of its kind (KV cache slot, or recurrent state slot)
  bool lin = false; Mat qkv, z, beta, alpha, sout; uint64_t conv_w = 0, gp = 0;  // Qwen3.5 linear attention (Gated DeltaNet)
  // Gemma 4: head dim, FFN width, sliding window, own KV (else it reads layer kvsrc's), KV addresses, post-norms, per-layer
  // input gate / projection, output scale
  uint32_t hd = 0, F = 0, kvsrc = 0; bool swa = false, haskv = true; uint64_t kk = 0, vv = 0, post_attn = 0, post_ffn = 0, post_ple = 0;
  Mat igate, iproj; float oscale = 1;
};

struct Engine {
  uint32_t D, F, NL, NH, NKV, HD, NV;  // model shape
  // Qwen3.5 hybrid: every interval-th layer is (gated) attention, the rest Gated DeltaNet with NKH key / NVH value heads of
  // 128, conv over CD = 2 KD + VD channels. NATT layers own a KV cache, NLIN a recurrent state (conv + 128x128 per head).
  // Gemma 4 (E2B / E4B): per-layer inputs of PLD per layer (table ple in system RAM, plproj F16 stored as Q8_0), sliding
  // window SWA on layers of head dim HDS (the others HD), logits soft-capped at softcap. Prompts go through rows passes.
  bool allrows = false;  // prompt passes keep every row's output (check / kld read them all)
  bool gemma = false; uint32_t PLD = 0, SWA = 0, HDS = 0; float softcap = 0; Mat ple, plproj; uint64_t plnorm = 0, rope_s = 0;
  std::vector<float> rope_sw; uint64_t PPLR = 0, PPLE = 0, PT = 0, PGT = 0;
  // MTP drafter (Gemma 4 assistant GGUF, load_mtp): a few narrow layers that attend the target's own KV cache (its last SWA
  // and full layers'), fed the target's token embedding and final-norm hidden state; k greedy tokens, all at one position.
  struct MtL { Mat q, o, gate, up, down; uint64_t attn_norm = 0, q_norm = 0, post_attn = 0, ffn_norm = 0, post_ffn = 0; float oscale = 1; bool swa = false; uint32_t hd = 0; };
  struct Mtp {
    bool on = false; uint32_t D = 0, NH = 0, NKV = 0, F = 0; std::vector<MtL> L; Mat pre, post, head; uint64_t out_norm = 0, rope_a = 0, rope_s = 0;
    Buf w{}, act{}, tok{}; uint64_t XH = 0, X = 0, Q = 0, ATT = 0, T = 0, G = 0, U = 0, LOG = 0;
    std::map<uint32_t, VkCommandBuffer> cbs; VkCommandBuffer setup = VK_NULL_HANDLE;
  } mt;
  // PHN: the target's final-norm rows of its last pass ([VMAX][D], MTP only). npass counts passes that write it; slot s's
  // rows are current while hpass[s] == npass, its last token's row is hrow[s] (-1: unknown, a verify pass).
  // hbase[s]: the first row of slot s's group in the last multi pass (0 otherwise): a kept draft's row is hbase + accepted
  uint64_t PHN = 0, npass = 0; std::vector<uint64_t> hpass; std::vector<int32_t> hrow, hbase;
  bool hybrid = false; uint32_t NROT = 0, NKH = 0, NVH = 0, KD = 0, VD = 0, CD = 0, NATT = 0, NLIN = 0;
  Buf ssm{}, convst{}; uint64_t lqkv = 0, lconv = 0, lz = 0, lba = 0, lout = 0;
  Gguf g; Buf weights, kv, act, host, rb; uint32_t maxctx; std::string name;
  std::vector<Layer> L; Mat embd, head; uint64_t out_norm, rope_a;
  // architecture details: RMS eps, NEOX vs adjacent RoPE pairs, QK norm, per-pair RoPE frequency, RoPE magnitude, BOS
  float eps = 1e-6f, rope_mscale = 1.0f; bool neox = false, qknorm = false; std::vector<float> rope_freq; int bos = -1, eos = -1;
  float* rb_logits = nullptr;  // cached-RAM copy of the logits (check / kld modes)
  uint64_t x, q, k, v, att, ffn, opart, mlpart, partial, logits_a, state_a; float* logits; uint32_t* state; uint64_t vout_a; uint32_t* vout;
  static constexpr uint32_t SPLITS = 16;  // flash-decoding position splits per KV head
  std::map<std::string, VkPipeline> P;
  VkCommandPool pool; VkCommandBuffer cb;
  VkQueryPool qp = VK_NULL_HANDLE; std::vector<std::string> stage; std::string cur;  // profiling: one timestamp per stage

  size_t used = 0, sused = 0; bool sysp = false; Buf sysw{};  // sysp: place into sysw (cached system RAM) instead of VRAM
  // KV cache: f16, or (OURS_KV8=1) int8 with an f16 scale per 32 dims (shaders/kv.glsl). Bytes of K (or V) per layer:
  bool kv8 = getenv("OURS_KV8") && atoi(getenv("OURS_KV8"));
  uint64_t kvbytes() const { return (uint64_t)NKV * NCELL * (kv8 ? HD + HD / 16 : HD * 2); }
  // Slots (server): NSLOT sequences share a pool of NPAGES KV pages of PAGE positions; a slot's page table maps its positions
  // to pool cells (shaders: cell()), pages taken as it grows. One slot (the tools) owns the whole pool, pages in order.
  static constexpr uint32_t PGB = 8, PAGE = 1u << PGB;
  uint32_t NSLOT = 1, NPMAX = 0, NPAGES = 0, NCELL = 0, XO = 0, cur_slot = 0, pool_req = 0;  // pool_req: pool tokens (0: every slot full size, capped by free VRAM)
  std::vector<std::vector<uint32_t>> spg; std::vector<uint32_t> freep; std::vector<bool> ptdirty;
  bool reserve(uint32_t s, uint32_t npos) {  // slot s gets pages for positions < npos; false: context or pool exhausted
    uint32_t need = (npos + PAGE - 1) / PAGE; if (need > NPMAX) return false;
    while (spg[s].size() < need) { if (freep.empty()) return false; spg[s].push_back(freep.back()); freep.pop_back(); ptdirty[s] = true; }
    return true;
  }
  void release(uint32_t s, uint32_t npos) {  // slot s keeps the pages of positions < npos only
    while (spg[s].size() > (npos + PAGE - 1) / PAGE) { freep.push_back(spg[s].back()); spg[s].pop_back(); }
  }
  uint32_t free_pages() const { return freep.size(); }
  std::vector<std::pair<uint32_t, uint32_t>> pgc(bool multi = false) const { return {{20, XO}, {21, NPMAX}, {22, PGB}, {23, multi}}; }
  void put_slot(VkCommandBuffer c, bool fence = true) {  // the current slot and changed page tables, written through the GPU (see feed())
    VkMemoryBarrier wb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    if (fence) vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, nullptr, 0, nullptr);
    size_t so = state_a - host.addr;
    vkCmdUpdateBuffer(c, host.b, so + XO * 4, 4, &cur_slot);
    for (uint32_t s = 0; s < NSLOT; s++) if (ptdirty[s]) {
      std::vector<uint32_t> row(NPMAX, 0); std::copy(spg[s].begin(), spg[s].end(), row.begin());
      vkCmdUpdateBuffer(c, host.b, so + (XO + 49 + s * NPMAX) * 4, NPMAX * 4, row.data()); ptdirty[s] = false;
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    if (fence) vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
  uint64_t place(size_t n) {
    size_t& u = sysp ? sused : used; size_t o = u; u = (u + n + 255) / 256 * 256; return (sysp ? sysw.addr : weights.addr) + o;
  }
  uint8_t* hostp(uint64_t a) { return sysw.size && a >= sysw.addr && a < sysw.addr + sysw.size ? sysw.map + (a - sysw.addr) : weights.map + (a - weights.addr); }

  // Pass 1 (weights.map == nullptr) only counts bytes; pass 2 writes.
  uint64_t f32(const std::string& n, uint32_t len) {
    const Tensor& t = g.get(n); if (t.type != GGML_F32 || t.ne[0] != len) die(("bad f32 tensor " + n).c_str());
    uint64_t a = place(len * 4); if (weights.map) memcpy(hostp(a), g.ptr(t), len * 4); return a;
  }
  uint64_t f32n(const std::string& n, size_t len) {  // a whole f32 tensor of len values, any shape
    const Tensor& t = g.get(n); if (t.type != GGML_F32 || (size_t)t.ne[0] * (t.ne[1] ? t.ne[1] : 1) != len) die(("bad f32 tensor " + n).c_str());
    uint64_t a = place(len * 4); if (weights.map) memcpy(hostp(a), g.ptr(t), len * 4); return a;
  }
  std::vector<float> fvec(const std::string& n) { const Tensor& t = g.get(n); if (t.type != GGML_F32) die(("bad f32 tensor " + n).c_str()); const float* p = (const float*)g.ptr(t); return std::vector<float>(p, p + t.ne[0]); }
  uint64_t floats(const std::vector<float>& v) { uint64_t a = place(v.size() * 4); if (weights.map) memcpy(hostp(a), v.data(), v.size() * 4); return a; }
  Mat mat(const std::string& n, uint32_t K, uint32_t rows) {
    const Tensor& t = g.get(n);
    if (t.ne[0] != K || t.ne[1] != rows) die(("bad shape " + n).c_str());
    Mat m{t.type, rows, K, 0, 0, 0}; size_t nb = (size_t)rows * (K / 256); const uint8_t* src = g.ptr(t);
    if (t.type == GGML_Q4_K) {  // block: d, dmin, scales[12] (16 B header) + qs[128]
      m.a0 = place(nb * 128); m.a1 = place(nb * 16);
      if (weights.map) for (size_t b = 0; b < nb; b++) {
        memcpy(hostp(m.a1) + b * 16, src + b * 144, 16); memcpy(hostp(m.a0) + b * 128, src + b * 144 + 16, 128);
      }
    } else if (t.type == GGML_Q5_K) {  // block: d, dmin, scales[12] (16 B header), qh[32], qs[128] -> qs then qh (10 uvec4), header
      m.a0 = place(nb * 160); m.a1 = place(nb * 16);
      if (weights.map) for (size_t b = 0; b < nb; b++) {
        const uint8_t* s5 = src + b * 176; memcpy(hostp(m.a1) + b * 16, s5, 16);
        memcpy(hostp(m.a0) + b * 160, s5 + 48, 128); memcpy(hostp(m.a0) + b * 160 + 128, s5 + 16, 32);
      }
    } else if (t.type == GGML_Q6_K) {  // block: ql[128], qh[64], scales[16], d
      m.a0 = place(nb * 192); m.a1 = place(nb * 16); m.a2 = place(nb * 2);
      if (weights.map) for (size_t b = 0; b < nb; b++) {
        const uint8_t* s = src + b * 210; uint8_t* q = hostp(m.a0) + b * 192;
        for (int u = 0; u < 4; u++) {  // unit u = 16 positions l0..l0+15 of half n: ql lo, ql hi, qh
          int n = u >> 1, l0 = 16 * (u & 1);
          memcpy(q + u * 48, s + 64 * n + l0, 16); memcpy(q + u * 48 + 16, s + 64 * n + 32 + l0, 16); memcpy(q + u * 48 + 32, s + 128 + 32 * n + l0, 16);
        }
        memcpy(hostp(m.a1) + b * 16, s + 192, 16); memcpy(hostp(m.a2) + b * 2, s + 208, 2);
      }
    } else if (t.type == GGML_Q3_K) {  // block: hmask[32], qs[64], scales[12], d
      m.a0 = place(nb * 96); m.a1 = place(nb * 16);
      if (weights.map) for (size_t b = 0; b < nb; b++) {
        const uint8_t* s = src + b * 110; uint8_t* q = hostp(m.a0) + b * 96; uint8_t* h = hostp(m.a1) + b * 16;
        for (int u = 0; u < 2; u++) {  // unit u: hmask bytes 16u.., qs of half 0 (bytes 16u..), qs of half 1 (32 + 16u..)
          memcpy(q + u * 48, s + 16 * u, 16); memcpy(q + u * 48 + 16, s + 32 + 16 * u, 16); memcpy(q + u * 48 + 32, s + 32 + 32 + 16 * u, 16);
        }
        memcpy(h, s + 108, 2); h[2] = h[3] = 0; memcpy(h + 4, s + 96, 12);
      }
    } else if (t.type == GGML_Q4_0) {  // block: d, then 16 bytes (low nibbles positions 0..15, high 16..31): kept as is
      size_t nbl = (size_t)rows * (K / 32); m.a0 = place(nbl * 16); m.a1 = place(nbl * 2);
      if (weights.map) for (size_t b = 0; b < nbl; b++) { memcpy(hostp(m.a1) + b * 2, src + b * 18, 2); memcpy(hostp(m.a0) + b * 16, src + b * 18 + 2, 16); }
    } else if (t.type == GGML_F16) {  // stored as Q8_0 (d = absmax / 127 per 32, as llama.cpp quantizes): the int8 matvec reads it
      m.type = GGML_Q8_0; size_t nbl = (size_t)rows * (K / 32); m.a0 = place(nbl * 32); m.a1 = place(nbl * 2);
      if (weights.map) for (size_t b = 0; b < nbl; b++) {
        const uint16_t* h = (const uint16_t*)src + b * 32; float v[32], amax = 0;
        for (int i = 0; i < 32; i++) { v[i] = h2f(h[i]); amax = std::max(amax, fabsf(v[i])); }
        float d = amax / 127, id = d ? 1 / d : 0; uint16_t dh = f2h(d); memcpy(hostp(m.a1) + b * 2, &dh, 2);
        int8_t* q = (int8_t*)hostp(m.a0) + b * 32; for (int i = 0; i < 32; i++) q[i] = (int8_t)roundf(v[i] * id);
      }
    } else if (t.type == GGML_Q1_0 || t.type == GGML_Q2_0) {  // block: d, then 16 B of bits (128 x 1 bit or 64 x 2 bits)
      bool one = t.type == GGML_Q1_0; size_t nbl = (size_t)rows * (K / (one ? 128 : 64));
      m.a0 = place(nbl * 16); m.a1 = place(nbl * 2);
      if (weights.map) for (size_t b = 0; b < nbl; b++) {
        const uint8_t* s = src + b * 18; uint8_t* q = hostp(m.a0) + b * 16;
        memcpy(hostp(m.a1) + b * 2, s, 2);
        if (one) memcpy(q, s + 2, 16);
        else for (int w = 0; w < 4; w++) for (int i = 0; i < 4; i++) {  // byte i, pair k <- position 4k + i (was byte k, pair i)
          uint8_t v = 0; for (int k = 0; k < 4; k++) v |= ((s[2 + 4 * w + k] >> (2 * i)) & 3) << (2 * k);
          q[4 * w + i] = v;
        }
      }
    } else die(("unsupported type for " + n).c_str());
    return m;
  }
  float f32s(const std::string& n) { const Tensor& t = g.get(n); if (t.type != GGML_F32) die(("bad f32 tensor " + n).c_str()); return *(const float*)g.ptr(t); }
  void build_gemma() {
    used = 0; sused = 0; L.resize(NL);
    embd = mat("token_embd.weight", D, NV); head = embd; out_norm = f32("output_norm.weight", D);  // tied: the head reads it all (VRAM)
    sysp = true; ple = mat("per_layer_token_embd.weight", NL * PLD, NV); sysp = false;  // one row per token: system RAM
    plproj = mat("per_layer_model_proj.weight", D, NL * PLD); plnorm = f32("per_layer_proj_norm.weight", PLD);
    rope_a = floats(rope_freq); rope_s = floats(rope_sw);
    const uint32_t kvstart = NL - (uint32_t)g.getn("gemma4.attention.shared_kv_layers", 0);
    const auto& pat = g.arr["gemma4.attention.sliding_window_pattern"]; const auto& ff = g.arr["gemma4.feed_forward_length"];
    uint32_t na = 0;
    for (uint32_t l = 0; l < NL; l++) {
      std::string b = "blk." + std::to_string(l) + "."; Layer& y = L[l];
      y.swa = pat.size() == NL && pat[l] != 0; y.hd = y.swa ? HDS : HD; y.F = ff.size() == NL ? (uint32_t)ff[l] : F; y.haskv = l < kvstart;
      y.kvsrc = y.haskv ? l : kvstart - (y.swa ? 2 : 1);
      if (!y.haskv && (L[y.kvsrc].swa != y.swa || !L[y.kvsrc].haskv)) die("Gemma 4: unexpected KV sharing layout");
      y.li = y.haskv ? na++ : L[y.kvsrc].li;
      y.q = mat(b + "attn_q.weight", D, NH * y.hd); y.o = mat(b + "attn_output.weight", NH * y.hd, D); y.q_norm = f32(b + "attn_q_norm.weight", y.hd);
      if (y.haskv) { y.k = mat(b + "attn_k.weight", D, NKV * y.hd); y.v = mat(b + (g.has(b + "attn_v.weight") ? "attn_v.weight" : "attn_k.weight"), D, NKV * y.hd); y.k_norm = f32(b + "attn_k_norm.weight", y.hd); }
      y.gate = mat(b + "ffn_gate.weight", D, y.F); y.up = mat(b + "ffn_up.weight", D, y.F); y.down = mat(b + "ffn_down.weight", y.F, D);
      y.igate = mat(b + "inp_gate.weight", D, PLD); y.iproj = mat(b + "proj.weight", PLD, D);
      y.attn_norm = f32(b + "attn_norm.weight", D); y.post_attn = f32(b + "post_attention_norm.weight", D);
      y.ffn_norm = f32(b + "ffn_norm.weight", D); y.post_ffn = f32(b + "post_ffw_norm.weight", D); y.post_ple = f32(b + "post_norm.weight", D);
      y.oscale = g.has(b + "layer_output_scale.weight") ? f32s(b + "layer_output_scale.weight") : 1.0f;
    }
    NATT = na;
  }
  // Rows r0 .. r0+n-1 of a (repacked) matrix, as its own matrix: fused tensors (Phi-3 attn_qkv, ffn_up = gate | up).
  Mat rows_of(const Mat& m, uint32_t r0, uint32_t n) {
    Mat r = m; r.rows = n; const uint64_t nb = (uint64_t)r0 * (m.K / 256);
    if (m.type == GGML_Q4_K) { r.a0 += nb * 128; r.a1 += nb * 16; }
    else if (m.type == GGML_Q5_K) { r.a0 += nb * 160; r.a1 += nb * 16; }
    else if (m.type == GGML_Q6_K) { r.a0 += nb * 192; r.a1 += nb * 16; r.a2 += nb * 2; }
    else die("fused tensor split: unsupported weight type");
    return r;
  }
  void build() {
    if (gemma) { build_gemma(); return; }
    used = 0; sused = 0; L.resize(NL);
    // untied: the embedding table is only read one row per token, so it stays in system RAM (as llama.cpp does) and saves VRAM
    sysp = g.has("output.weight") && !getenv("OURS_EMBD_VRAM");
    embd = mat("token_embd.weight", D, NV); sysp = false; out_norm = f32("output_norm.weight", D);
    head = g.has("output.weight") ? mat("output.weight", D, NV) : embd;  // tied embeddings reuse token_embd as the LM head
    rope_a = floats(rope_freq);
    uint32_t na = 0, nl = 0, interval = hybrid ? g.getn("qwen35.full_attention_interval", 4) : 1;
    for (uint32_t l = 0; l < NL; l++) {
      std::string b = "blk." + std::to_string(l) + ".";
      Layer& y = L[l];
      y.lin = hybrid && (l + 1) % interval != 0; y.li = y.lin ? nl++ : na++;
      if (y.lin) {
        y.qkv = mat(b + "attn_qkv.weight", D, CD); y.z = mat(b + "attn_gate.weight", D, VD);
        y.beta = mat(b + "ssm_beta.weight", D, NVH); y.alpha = mat(b + "ssm_alpha.weight", D, NVH); y.sout = mat(b + "ssm_out.weight", VD, D);
        y.conv_w = f32n(b + "ssm_conv1d.weight", (size_t)4 * CD);
        std::vector<float> gp = fvec(b + "ssm_dt.bias"), A = fvec(b + "ssm_a"), nw = fvec(b + "ssm_norm.weight");
        if (gp.size() != NVH || A.size() != NVH || nw.size() != 128) die("bad DeltaNet parameter sizes");
        gp.insert(gp.end(), A.begin(), A.end()); gp.insert(gp.end(), nw.begin(), nw.end()); y.gp = floats(gp);
      } else {
        if (g.has(b + "attn_qkv.weight")) {  // fused (Phi-3): rows q | k | v
          Mat f = mat(b + "attn_qkv.weight", D, (NH + 2 * NKV) * HD);
          y.q = rows_of(f, 0, NH * HD); y.k = rows_of(f, NH * HD, NKV * HD); y.v = rows_of(f, (NH + NKV) * HD, NKV * HD);
        } else {
        y.q = mat(b + "attn_q.weight", D, NH * HD * (hybrid ? 2 : 1)); y.k = mat(b + "attn_k.weight", D, NKV * HD); y.v = mat(b + "attn_v.weight", D, NKV * HD);
        }
        y.o = mat(b + "attn_output.weight", NH * HD, D);
        if (qknorm) { y.q_norm = f32(b + "attn_q_norm.weight", HD); y.k_norm = f32(b + "attn_k_norm.weight", HD); }
      }
      if (g.has(b + "ffn_gate.weight")) { y.gate = mat(b + "ffn_gate.weight", D, F); y.up = mat(b + "ffn_up.weight", D, F); }
      else { Mat f = mat(b + "ffn_up.weight", D, 2 * F); y.gate = rows_of(f, 0, F); y.up = rows_of(f, F, F); }  // fused (Phi-3): gate | up
      y.down = mat(b + "ffn_down.weight", F, D);
      y.attn_norm = f32(b + "attn_norm.weight", D); y.ffn_norm = f32(b + (hybrid ? "post_attention_norm.weight" : "ffn_norm.weight"), D);
    }
    NATT = na; NLIN = nl;
  }

  void hparams_gemma() {
    gemma = true; auto key = [&](const char* k) { return std::string("gemma4.") + k; };
    NL = g.getn(key("block_count")); D = g.getn(key("embedding_length")); NH = g.getn(key("attention.head_count")); NKV = g.getn(key("attention.head_count_kv"));
    HD = g.getn(key("attention.key_length")); HDS = g.getn(key("attention.key_length_swa")); NV = g.get("token_embd.weight").ne[1];
    const auto& ff = g.arr[key("feed_forward_length")]; F = ff.empty() ? (uint32_t)g.getn(key("feed_forward_length")) : (uint32_t)*std::max_element(ff.begin(), ff.end());
    if (g.has("blk.0.ffn_gate_inp.weight")) die("Gemma 4 MoE (26B-A4B) is not supported: E2B / E4B only");
    eps = g.getn(key("attention.layer_norm_rms_epsilon")); PLD = g.getn(key("embedding_length_per_layer_input")); SWA = g.getn(key("attention.sliding_window"));
    softcap = g.getn(key("final_logit_softcapping"), 0);
    if (g.getn(key("attention.value_length"), HD) != HD || g.getn(key("attention.value_length_swa"), HDS) != HDS) die("Gemma 4: K and V head dims must match");
    if ((HD != 256 && HD != 512) || (HDS != 256 && HDS != 512) || NH % NKV || NH / NKV > 8 || PLD != 256 || D % 256) die("unsupported Gemma 4 shape");
    if (16384 + 4 * (NH / NKV) * std::max(maxctx / SPLITS, 96u) > 61440) die("Gemma 4: context too long for the attention kernel's LDS (at most ~22k)");
    if (g.arr[key("attention.sliding_window_pattern")].size() != NL) die("Gemma 4: missing sliding window pattern");
    neox = true; qknorm = true; bos = g.getn("tokenizer.ggml.add_bos_token", 0) ? (int)g.getn("tokenizer.ggml.bos_token_id") : -1; eos = g.getn("tokenizer.ggml.eos_token_id", -1);
    // RoPE per pair (NEOX): full layers base^(-2i/HD) / rope_freqs (proportional: factor 1e30 = not rotated), SWA layers base_swa^(-2i/HDS)
    float base = g.getn(key("rope.freq_base"), 1e6), bs = g.getn(key("rope.freq_base_swa"), 1e4);
    if (g.getn(key("rope.dimension_count"), HD) != HD || g.getn(key("rope.dimension_count_swa"), HDS) != HDS) die("Gemma 4: partial rotary dims not supported");
    const float* fr = g.has("rope_freqs.weight") ? (const float*)g.ptr(g.get("rope_freqs.weight")) : nullptr;
    rope_freq.resize(HD / 2); rope_sw.resize(HDS / 2);
    for (uint32_t i = 0; i < HD / 2; i++) rope_freq[i] = powf(base, -2.0f * i / HD) / (fr ? fr[i] : 1.0f);
    for (uint32_t i = 0; i < HDS / 2; i++) rope_sw[i] = powf(bs, -2.0f * i / HDS);
    fprintf(stderr, "gemma4: %u layers, d %u, ffn %u, heads %u/%u, head dims %u/%u (swa %u), per-layer inputs %u, vocab %u, softcap %g, shared KV layers %g\n",
            NL, D, F, NH, NKV, HD, HDS, SWA, PLD, NV, softcap, g.getn(key("attention.shared_kv_layers"), 0));
  }
  void hparams() {
    std::string arch = g.strs["general.architecture"];
    if (arch == "gemma4") { hparams_gemma(); return; }
    if (arch != "qwen3" && arch != "llama" && arch != "mistral3" && arch != "qwen35" && arch != "phi3") die(("unsupported architecture " + arch).c_str());
    hybrid = arch == "qwen35";
    if (hybrid && NSLOT > 1) { fprintf(stderr, "note: Qwen3.5 runs one sequence at a time (its recurrent state is not per slot yet)\n"); NSLOT = 1; }
    auto key = [&](const char* k) { return arch + "." + k; };
    NL = g.getn(key("block_count")); D = g.getn(key("embedding_length")); F = g.getn(key("feed_forward_length"));
    NH = g.getn(key("attention.head_count")); NKV = g.getn(key("attention.head_count_kv"));
    HD = g.getn(key("attention.key_length"), D / NH); NV = g.get("token_embd.weight").ne[1];
    eps = g.getn(key("attention.layer_norm_rms_epsilon"));
    if (g.getn(key("attention.value_length"), HD) != HD || (HD != 128 && !(hybrid && HD == 256))) die("head dim must be 128 (256: Qwen3.5)");
    if (NH % NKV || NH / NKV > (hybrid ? 8u : 4u)) die("too many query heads per KV head");
    NROT = g.getn(key("rope.dimension_count"), HD);
    if (NROT > HD || (NROT & 1)) die("rotated dims must be even and <= head dim");
    if (hybrid) {
      NKH = g.getn(key("ssm.group_count")); NVH = g.getn(key("ssm.time_step_rank")); KD = 128 * NKH; VD = g.getn(key("ssm.inner_size")); CD = 2 * KD + VD;
      if (g.getn(key("ssm.state_size")) != 128 || VD != 128 * NVH || g.getn(key("ssm.conv_kernel")) != 4 || NVH % NKH) die("unsupported DeltaNet shape");
    }
    if (D % 256 || F % 256) die("hidden sizes must be multiples of 256");
    // Llama-4-style query temperature (mistral3): 1 + s*ln(floor(pos / n_orig) + 1) is exactly 1 while pos < n_orig
    if (g.getn(key("attention.temperature_scale"), 0) != 0 && maxctx > g.getn(key("rope.scaling.original_context_length"), 0))
      die("attention temperature scaling would be active within the context: not supported");
    neox = arch == "qwen3" || hybrid || arch == "phi3"; qknorm = hybrid || g.has("blk.0.attn_q_norm.weight");  // Qwen3.5: layer 0 is DeltaNet
    if (g.getn("tokenizer.ggml.add_bos_token", 0)) bos = g.getn("tokenizer.ggml.bos_token_id");
    eos = g.getn("tokenizer.ggml.eos_token_id", -1);
    // RoPE as ggml computes it, folded into one frequency per pair: base^(-2i/d), divided by llama3 rope_freqs,
    // with YaRN's interpolation/extrapolation ramp. Magnitude scale cancels to 1 for the YaRN settings llama.cpp uses here.
    float base = g.getn(key("rope.freq_base"), 10000), theta_scale = powf(base, -2.0f / NROT), fs = 1.0f, ext = 0.0f, c0 = 0, c1 = 0;
    std::string scaling = g.strs.count(key("rope.scaling.type")) ? g.strs[key("rope.scaling.type")] : "none";
    if (scaling == "yarn") {
      float factor = g.getn(key("rope.scaling.factor")), orig = g.getn(key("rope.scaling.original_context_length"));
      float bf = g.getn(key("rope.scaling.yarn_beta_fast"), 32), bs = g.getn(key("rope.scaling.yarn_beta_slow"), 1);
      fs = 1.0f / factor; ext = 1.0f;
      auto corr = [&](float n_rot) { return HD * logf(orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base)); };
      c0 = std::max(0.0f, floorf(corr(bf))); c1 = std::min((float)HD - 1, ceilf(corr(bs)));
      float logmul = g.getn(key("rope.scaling.yarn_log_multiplier"), 0);
      auto ms = [](float sc, float m) { return sc <= 1.0f ? 1.0f : 0.1f * m * logf(sc) + 1.0f; };
      float attn = logmul != 0 ? ms(factor, 1.0f) / ms(factor, logmul) : ms(factor, 1.0f);
      attn *= 1.0f / (1.0f + 0.1f * logf(factor));                 // llama.cpp cancels ggml's re-applied factor ...
      rope_mscale = attn * (1.0f + 0.1f * logf(1.0f / fs));         // ... which ggml then applies
    } else if (scaling != "none" && scaling != "linear") die(("unsupported rope scaling " + scaling).c_str());
    if (scaling == "linear") fs = 1.0f / g.getn(key("rope.scaling.factor"));
    const float* ff = nullptr;
    if (g.has("rope_freqs.weight")) ff = (const float*)g.ptr(g.get("rope_freqs.weight"));
    if (g.has("rope_factors_long.weight")) {  // LongRoPE (Phi-3): long factors when the context passes the original one (as llama.cpp)
      bool lng = maxctx > g.getn(key("rope.scaling.original_context_length"), 0);
      const Tensor& t = g.get(lng ? "rope_factors_long.weight" : "rope_factors_short.weight");
      if (t.type != GGML_F32 || t.ne[0] != NROT / 2) die("bad rope factors");
      ff = (const float*)g.ptr(t);
      fprintf(stderr, "LongRoPE: %s factors (ctx %u, original %g)\n", lng ? "long" : "short", maxctx, g.getn(key("rope.scaling.original_context_length"), 0));
    }
    rope_mscale *= g.getn(key("rope.scaling.attn_factor"), 1.0);  // llama.cpp multiplies its rope attn factor by this (Phi-3: 1.19)
    rope_freq.resize(NROT / 2); float th = 1.0f;
    for (uint32_t i = 0; i < NROT / 2; i++, th *= theta_scale) {
      float extrap = th / (ff ? ff[i] : 1.0f), mix = 0;
      if (ext != 0) { float y = (float)(i - c0) / std::max(0.001f, c1 - c0); mix = (1 - std::min(1.0f, std::max(0.0f, y))) * ext; }
      rope_freq[i] = extrap * fs * (1 - mix) + extrap * mix;
    }
    fprintf(stderr, "%s: %u layers, d %u, ffn %u, heads %u/%u, vocab %u, eps %g, rope %s base %g scaling %s, qk-norm %d, bos %d\n",
            arch.c_str(), NL, D, F, NH, NKV, NV, eps, neox ? "neox" : "norm", base, scaling.c_str(), qknorm, bos);
  }

  void load(const char* path, uint32_t ctx) {
    maxctx = ctx; g.open(path); hparams();
    name = path; name = name.substr(name.rfind('/') + 1); name = name.substr(0, name.rfind('.'));
    weights.map = nullptr; weights.addr = 0; build();  // measure
    size_t total = used; weights = alloc(total, BAR); if (sused) sysw = alloc(sused, SYS); build();  // write
    munmap(g.map, g.size);
    NPMAX = (maxctx + PAGE - 1) / PAGE; NPAGES = NSLOT * NPMAX;
    auto kvb = [&](uint32_t hd) { return (uint64_t)NKV * (kv8 ? hd + hd / 16 : hd * 2); };  // bytes per position, K or V, one layer
    uint64_t pgbytes = (uint64_t)2 * NATT * PAGE * kvb(HD);
    if (gemma) { pgbytes = 0; for (auto& y : L) if (y.haskv) pgbytes += 2 * PAGE * kvb(y.hd); }
    if (pool_req) NPAGES = std::min(NPAGES, std::max(NPMAX, (pool_req + PAGE - 1) / PAGE));
    else if (NSLOT > 1) {  // what fits in free VRAM, leaving 320 MiB for the activation / prefill buffers
      VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
      VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bp};
      vkGetPhysicalDeviceMemoryProperties2(phys, &mp2); uint64_t fr = 0;
      for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++)
        if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) fr = std::max(fr, bp.heapBudget[i] > bp.heapUsage[i] ? bp.heapBudget[i] - bp.heapUsage[i] : 0);
      uint64_t fit = fr > (320ull << 20) ? (fr - (320ull << 20)) / pgbytes : 0;
      if (fit < NPMAX) die("not enough free VRAM for one full context: lower OURS_CTX or --parallel");
      NPAGES = std::min<uint64_t>(NPAGES, fit);
    }
    NCELL = NPAGES * PAGE;
    if (gemma) {
      kv = alloc((size_t)NPAGES * pgbytes, DEV); uint64_t o = kv.addr;
      for (auto& y : L) if (y.haskv) { y.kk = o; o += NCELL * kvb(y.hd); y.vv = o; o += NCELL * kvb(y.hd); }
      for (auto& y : L) if (!y.haskv) { y.kk = L[y.kvsrc].kk; y.vv = L[y.kvsrc].vv; }
    } else
    kv = alloc((size_t)2 * NATT * kvbytes(), DEV);
    if (hybrid) { ssm = alloc((size_t)NLIN * NVH * 128 * 128 * 4, DEV); convst = alloc((size_t)NLIN * CD * 3 * 4, DEV); }
    act = alloc(((size_t)4 * D + 3 * NH * HD + 2 * NKV * HD + F + VMAX * SPLITS * NH * (HD + 2) + 64 * D + 2 * CD + 2 * VD + 2 * NVH) * 4 + 24 * 256, BAR);
    size_t o = 0; auto carve = [&](size_t n) { uint64_t a = act.addr + o; o += (n * 4 + 255) / 256 * 256; return a; };
    x = carve(D); q = carve(NH * HD * (hybrid ? 2 : 1)); k = carve(NKV * HD); v = carve(NKV * HD); att = carve(NH * HD); ffn = carve(F);
    if (hybrid) { lqkv = carve(CD); lconv = carve(CD); lz = carve(VD); lba = carve(2 * NVH); lout = carve(VD); }  // before opart: inside OURS_DUMP
    opart = carve(VMAX * SPLITS * NH * HD); mlpart = carve(VMAX * SPLITS * NH * 2); partial = carve(64 * D);  // K-split partial sums: [KS][NC][rows], KS * NC <= 64
    XO = maxctx + 8 + VMAX; host = alloc(NV * 4 + (size_t)(XO + 49 + NSLOT * NPMAX) * 4, BAR);
    logits_a = host.addr; logits = (float*)host.map; state_a = host.addr + NV * 4; state = (uint32_t*)(host.map + NV * 4);
    vout_a = state_a + (maxctx + 8) * 4; vout = state + maxctx + 8;  // verify: argmax per row
    spg.assign(NSLOT, {}); ptdirty.assign(NSLOT, false); freep.clear(); hpass.assign(NSLOT, ~0ull); hrow.assign(NSLOT, -1); hbase.assign(NSLOT, 0);
    for (uint32_t p = NPAGES; p-- > 0;) freep.push_back(p);
    if (NSLOT == 1) reserve(0, maxctx);  // the tools: one sequence, pages in order
    memset(state, 0, (size_t)(XO + 49 + NSLOT * NPMAX) * 4);  // nothing has run on the GPU yet: CPU writes are safe here
    for (uint32_t s = 0; s < NSLOT; s++) { std::copy(spg[s].begin(), spg[s].end(), state + XO + 49 + s * NPMAX); ptdirty[s] = false; }
    if (sused) fprintf(stderr, "token embeddings in system RAM: %.1f MiB\n", sused / 1048576.0);
    fprintf(stderr, "weights %.1f MiB, KV cache %.1f MiB (ctx %u%s)\n", total / 1048576.0, kv.size / 1048576.0, maxctx, kv8 ? ", int8" : "");
    if (NSLOT > 1) fprintf(stderr, "%u slots, ctx %u each, shared KV pool of %u tokens\n", NSLOT, maxctx, NCELL);
    if (hybrid) fprintf(stderr, "hybrid: %u attention + %u DeltaNet layers, recurrent state %.1f MiB\n", NATT, NLIN, (ssm.size + convst.size) / 1048576.0);
  }

  // Launch shape per matrix kind: threads per row, rows per thread group, workgroup size. Overridable for tuning:
  // OURS_CFG="q4k4096_1=32,2,256;q4k9728_1=..."
  struct Cfg { uint32_t tpr, nr, wg, ks = 1, rb = 1; };
  std::map<std::string, Cfg> cfg, vcfg;  // vcfg: batched (verify) launch shapes, key <kind>_n<tokens> (tools/tune_verify.py)
  std::string tuneDir;
  bool q8 = !getenv("OURS_Q8") || atoi(getenv("OURS_Q8"));  // int8 input + dot4 matvec (default); OURS_Q8=0: float input
  void apply_cfg(const std::string& s, const char* what) {  // "key=tpr,nr,wg[,ks[,rb]]" items separated by ';' or newlines
    std::string flat;  // drop '#' comment lines first, so comments may contain anything
    for (size_t p = 0; p < s.size();) {
      size_t e = s.find('\n', p); if (e == std::string::npos) e = s.size();
      std::string line = s.substr(p, e - p); p = e + 1;
      if (!line.empty() && line[0] != '#') flat += line + ";";
    }
    size_t p = 0;
    while (p < flat.size()) {
      size_t e = flat.find(';', p); if (e == std::string::npos) e = flat.size();
      std::string item = flat.substr(p, e - p); p = e + 1;
      if (item.empty()) continue;
      size_t eq = item.find('='); Cfg c;
      if (eq == std::string::npos || sscanf(item.c_str() + eq + 1, "%u,%u,%u,%u,%u", &c.tpr, &c.nr, &c.wg, &c.ks, &c.rb) < 3) die((std::string("bad cfg item in ") + what + ": " + item).c_str());
      if (item.find("_n") != std::string::npos) { vcfg[item.substr(0, eq)] = c; continue; }  // verify pass: <kind>_n<tokens>
      if (!cfg.count(item.substr(0, eq))) { fprintf(stderr, "%s: ignoring %s (not used by this model)\n", what, item.c_str()); continue; }
      cfg[item.substr(0, eq)] = c;
    }
  }
  void pipelines() {
    // matrix kinds this model actually uses; safe defaults (divide every row count we've met), then per-model tuning
    std::map<std::string, std::set<uint32_t>> rows;  // row counts per kind: a launch shape must divide all of them
    auto use = [&](const Mat& m, int mode) { std::string k = key(m.type, m.K, mode); cfg[k] = m.type == GGML_Q6_K ? Cfg{8, 1, 256} : Cfg{16, 1, 256}; rows[k].insert(m.rows); };
    if (gemma) for (auto& y : L) {  // rows passes only, every matrix plain (mode 0)
      use(y.q, 0); if (y.haskv) { use(y.k, 0); use(y.v, 0); }
      use(y.o, 0); use(y.gate, 0); use(y.up, 0); use(y.down, 0); use(y.igate, 0); use(y.iproj, 0);
    } else for (auto& y : L) {
      if (y.lin) { use(y.qkv, 0); use(y.z, 0); use(y.beta, 0); use(y.alpha, 0); use(y.sout, 1); }
      else { use(y.q, 0); use(y.k, 0); use(y.v, 0); use(y.o, 1); }
      use(y.gate, 2); use(y.down, 1);
    }
    if (gemma) use(plproj, 0);
    use(head, 0);
    if (getenv("OURS_LIST_KINDS")) {  // for tools/tune_matvec.py
      for (auto& [k, r] : rows) { printf("%s", k.c_str()); for (uint32_t x : r) printf(" %u", x); printf("\n"); }
      exit(0);
    }
    std::string tf = tuneDir + "/" + name + (q8 ? ".q8.cfg" : ".cfg");
    if (FILE* f = fopen(tf.c_str(), "r")) { std::string s; char buf[4096]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n); fclose(f); apply_cfg(s, tf.c_str()); fprintf(stderr, "tuning: %s\n", tf.c_str()); }
    else fprintf(stderr, "tuning: none for %s (defaults)\n", name.c_str());
    if (const char* o = getenv("OURS_CFG")) apply_cfg(o, "OURS_CFG");
    if (gemma) { pipelines_gemma(); return; }
    for (auto& [k, c] : cfg) {
      int mode = k.back() - '0'; uint32_t K = std::stoul(k.substr(3, k.find('_') - 3));
      bool norm = mode != 1, dual = mode == 2, add = mode == 1;  // 0: norm in, 1: add out, 2: norm + dual silu
      std::string ty = k.substr(0, 3);  // q4k, q6k: float or int8 input (q8); q3k, q10, q20: int8 input always
      P[k] = pipe("matvec_" + ty + "_t" + std::to_string(c.tpr) + ((q8 || ty == "q3k") && ty[2] == 'k' ? "_q8" : ""), {c.wg, K, 0, c.nr, norm, dual, add, c.ks, c.rb});
      if (c.ks > 1 && (mode != 1 || K % (256 * c.ks))) die(("K split only for add-out kinds with whole blocks: " + k).c_str());
    }
    const uint32_t et = embd.type == GGML_Q6_K ? 1u : embd.type == GGML_Q1_0 ? 2u : embd.type == GGML_Q2_0 ? 3u : embd.type == GGML_Q3_K ? 4u : 0u;
    P["embed"] = pipe("embed", {D, et}, pgc()); P["qk_rope"] = pipe("qk_rope", {HD, NROT, HD * (hybrid ? 2 : 1), 0, 0, 0, 0, 0, 0, kv8, 0, HD}, pgc()); P["add_partials"] = pipe("add_partials", {});
    { uint32_t mc = getenv("OURS_MINCH") ? atoi(getenv("OURS_MINCH")) : 96; P["attn_split"] = pipe("attn_split", {SPLITS, std::max(maxctx / SPLITS, mc), NH / NKV, mc, 0, 0, 0, 0, 0, kv8}, pgc());
      if (NSLOT > 1) {  // multi-slot pass: every row its own sequence
        P["embed_m"] = pipe("embed", {D, et}, pgc(true)); P["qk_rope_m"] = pipe("qk_rope", {HD, NROT, HD, 0, 0, 0, 0, 0, 0, kv8, 0, HD}, pgc(true));
        P["attn_split_m"] = pipe("attn_split", {SPLITS, std::max(maxctx / SPLITS, mc), NH / NKV, mc, 0, 0, 0, 0, 0, kv8}, pgc(true));
      } } P["attn_merge"] = pipe("attn_merge", {SPLITS, HD, hybrid});
    if (hybrid) {
      uint32_t mc = 96; P["attn_dec"] = pipe("attn_dec", {SPLITS, std::max(maxctx / SPLITS, mc), NH / NKV, mc, 2 * HD, 0, 0, 0, 0, kv8, 0, HD}, pgc());
      P["gdn_conv"] = pipe("gdn_conv", {}); P["gdn_step"] = pipe("gdn_step", {NVH, NKH}); P["gdn_scan"] = pipe("gdn_scan", {NVH, NKH}); P["gdn_prep"] = pipe("gdn_prep", {NVH, NKH});
      P["attn_pf"] = pipe("attn_pf_" + std::to_string(HD), {NH / NKV, PFQB(HD), 2 * HD, 1, 64 * PFW(HD), 0, 0, 0, 0, kv8, 0, HD, 0}, pgc());
    } P["argmax"] = pipe("argmax", {}); P["checksum"] = pipe("checksum", {});
  }
  void pipelines_gemma() {
    const uint32_t mc = 96, G = NH / NKV;
    P["embed"] = pipe("embed", {D, 1}, pgc()); P["embed_ple"] = pipe("embed", {NL * PLD, 1}, pgc());
    if (embd.type != GGML_Q6_K || ple.type != GGML_Q6_K) die("Gemma 4: token embeddings must be Q6_K");
    for (int sw = 0; sw < 2; sw++) {
      const uint32_t hd = sw ? HDS : HD; const std::string h = sw ? "s" : "f";
      for (int m = 0; m < 2; m++) {
        const std::string x = m ? "_m" : "";
        P["qk_rope_" + h + x] = pipe("qk_rope", {hd, hd, hd, 0, 0, 0, 0, 0, 0, kv8, 0, hd}, pgc(m));
        P["attn_g_" + h + x] = pipe("attn_g_" + std::to_string(hd), {SPLITS, std::max(maxctx / SPLITS, mc), G, mc, 0, 0, 0, 0, 0, kv8, 0, hd, sw ? SWA : 0u}, pgc(m));
      }
      P["attn_merge_" + h] = pipe("attn_merge", {SPLITS, hd, false});
      P["attn_pf_" + h] = pipe("attn_pf_" + std::to_string(hd), {G, PFQB(hd), hd, 0, 64 * PFW(hd), 0, 0, 0, 0, kv8, 0, hd, sw ? SWA : 0u}, pgc());
    }
    P["embed_m"] = pipe("embed", {D, 1}, pgc(true)); P["embed_ple_m"] = pipe("embed", {NL * PLD, 1}, pgc(true));
    P["norm_add"] = pipe("norm_add", {D}); P["ple_comb"] = pipe("ple_comb", {}); P["softcap"] = pipe("softcap", {});
    P["add_partials"] = pipe("add_partials", {}); P["argmax"] = pipe("argmax", {}); P["checksum"] = pipe("checksum", {});
    if (mt.on) {  // the drafter: its own query-head grouping, keys before the query's position only
      for (int sw = 0; sw < 2; sw++)
        P[std::string("mattn_g_") + (sw ? "s" : "f")] = pipe("attn_g_" + std::to_string(sw ? HDS : HD), {SPLITS, std::max(maxctx / SPLITS, mc), mt.NH / mt.NKV, mc, 0, 0, 0, 0, 0, kv8, 0, sw ? HDS : HD, sw ? SWA : 0u, 1u}, pgc());
      P["mnorm_add"] = pipe("norm_add", {mt.D});
      auto use = [&](const Mat& m) { std::string k = key(m.type, m.K, 0); if (!cfg.count(k)) cfg[k] = Cfg{16, 1, 256}; };
      use(mt.pre); use(mt.post); use(mt.head); for (auto& y : mt.L) { use(y.q); use(y.o); use(y.gate); use(y.up); use(y.down); }
    }
  }
  static const char* ty(uint32_t type) { return type == GGML_Q5_K ? "q5k" : type == GGML_Q4_0 ? "q40" : type == GGML_Q8_0 ? "q80" : type == GGML_Q6_K ? "q6k" : type == GGML_Q3_K ? "q3k" : type == GGML_Q1_0 ? "q10" : type == GGML_Q2_0 ? "q20" : "q4k"; }
  static std::string key(uint32_t type, uint32_t K, int mode) {
    return std::string(ty(type)) + std::to_string(K) + "_" + std::to_string(mode);
  }

  Buf dumpb{}; size_t dump_bytes = 0;  // debugging: after every stage, copy x..ffn activations here (see "determinism")
  void full_barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
  void barrier() {
    if (qp && !cur.empty()) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, stage.size() + 1);
    if (dump_bytes && !cur.empty()) {
      full_barrier();
      VkBufferCopy bc{x - act.addr, stage.size() * dump_bytes, dump_bytes}; vkCmdCopyBuffer(cb, act.b, dumpb.b, 1, &bc);
      full_barrier();
    }
    if ((qp || dump_bytes) && !cur.empty()) { stage.push_back(cur); cur.clear(); }
    // compute -> compute only: feed()'s own command buffer orders its transfer write before this one (wider src stages cost ~0.4 ms/token)
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
  void dispatch(const std::string& p, uint32_t groups, PC pc, uint32_t gy = 1) {
    if (!P.count(p)) die(("no pipeline " + p).c_str());
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P[p]);
    cur += (cur.empty() ? "" : "+") + std::string(p);
    pc.a[7] = state_a;
    vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, groups, gy, 1);
    if (serial) barrier();  // debugging: no two dispatches may overlap
  }
  bool serial = getenv("OURS_SERIAL") != nullptr;
  // mode 0: out = W norm(in); 1: out += W in; 2: out = silu(W norm(in)) * (W2 norm(in))
  void mv(const Mat& m, int mode, uint64_t in, uint64_t normw, uint64_t out, const Mat* m2 = nullptr) {
    bool q6 = m.type == GGML_Q6_K; PC pc{};
    pc.a[0] = m.a0; pc.a[1] = m.a1; pc.a[2] = q6 ? m.a2 : (m2 ? m2->a0 : 0); pc.a[3] = m2 ? m2->a1 : 0;
    if (m2 && m2->type != m.type) die("gate and up must have the same type");
    if (q6 && m2) {  // Q6_K dual: the kernel finds the second matrix at one offset from all three streams (built back to back)
      if (m2->type != m.type || m2->a1 - m.a1 != m2->a0 - m.a0 || m2->a2 - m.a2 != m2->a0 - m.a0 || m2->a0 - m.a0 > 0xFFFFFFFFull) die("Q6_K gate/up not laid out back to back");
      pc.u1 = m2->a0 - m.a0;
    }
    pc.a[4] = in; pc.a[5] = normw; pc.a[6] = out; pc.u0 = m.rows; pc.f0 = eps;
    std::string k = key(m.type, m.K, mode); const Cfg& c = cfg[k]; uint32_t per = c.wg / c.tpr * c.nr * c.rb;
    uint32_t groups = (m.rows + per - 1) / per;  // a ragged last group clamps its row reads and skips writes (vocab 151669)
    if (c.ks > 1) {  // partial sums, then fold them into the residual
      pc.a[6] = partial; dispatch(k.c_str(), groups * c.ks, pc); barrier();
      PC r{}; r.a[0] = partial; r.a[1] = out; r.u0 = m.rows; r.u1 = c.ks; dispatch("add_partials", (m.rows + 255) / 256, r);
    } else dispatch(k.c_str(), groups, pc);
  }

  // Qwen3.5 linear-attention layer (decode, T = 1): projections, conv, delta rule + gated norm, output; then the FFN.
  void lin_layer(const Layer& y, uint32_t T) {
    mv(y.qkv, 0, x, y.attn_norm, lqkv); mv(y.z, 0, x, y.attn_norm, lz); mv(y.beta, 0, x, y.attn_norm, lba); mv(y.alpha, 0, x, y.attn_norm, lba + NVH * 4); barrier();
    PC c{}; c.a[0] = lqkv; c.a[1] = y.conv_w; c.a[2] = convst.addr + (uint64_t)y.li * CD * 3 * 4; c.a[3] = lconv; c.u0 = CD; c.u1 = T;
    dispatch("gdn_conv", (CD + 255) / 256, c); barrier();
    PC s{}; s.a[0] = lconv; s.a[1] = lba; s.a[2] = y.gp; s.a[3] = lz; s.a[4] = ssm.addr + (uint64_t)y.li * NVH * 128 * 128 * 4; s.a[5] = lout; s.u0 = T; s.u2 = NVH; s.f0 = eps;
    dispatch("gdn_step", NVH, s); barrier();
    mv(y.sout, 1, lout, 0, x); barrier();
    mv(y.gate, 2, x, y.ffn_norm, ffn, &y.up); barrier();
    mv(y.down, 1, ffn, 0, x); barrier();
  }
  // Gemma 4 forward over T rows. mode 0: decode step (token state[0], logits to logits_a, argmax advances the state);
  // 1: rows at state[1] + t (verify / prompt pieces; picks to vout, logits to PLOG); 2: multi-slot rows (row table).
  // Every matrix goes through the batched int8 matvec (mvb) on quant()'s input.
  void norm_add(uint64_t p, uint64_t w, float scale, uint32_t T, uint64_t X = 0) {  // X (PX) += RMSNorm(p) * w, then * scale (0: none)
    PC n{}; n.a[0] = X ? X : PX; n.a[1] = p; n.a[2] = w; n.f0 = eps; n.f1 = scale; dispatch("norm_add", T, n);
  }
  // norm_add on the prompt rows (PX), then their int8 form for the next GEMM, as quant(D, 1, PX, qw) (qw = 0: quant(D, 0, PX))
  void norm_addq(uint64_t p, uint64_t w, float scale, uint32_t T, uint64_t qw) {
    const std::string k = qw ? "norm_add_q2" : "norm_add_q1";
    if (!P.count(k)) P[k] = pipe("norm_add", {D, qw ? 2u : 1u});
    PC n{}; n.a[0] = PX; n.a[1] = p; n.a[2] = w; n.a[3] = PQ8; n.a[4] = PD8; n.a[5] = PS8; n.a[6] = qw; n.f0 = eps; n.f1 = scale; dispatch(k, T, n);
  }
  // One layer over T rows by batched matvecs: activations at X, per-layer inputs at PLEb ([T][NL][PLD]); positions state[1] + t
  // (or the row table, mx "_m").
  void gemma_layer(uint32_t l, uint32_t T, const std::string& mx, uint64_t X, uint64_t PLEb) {
    const Layer& y = L[l]; const std::string h = y.swa ? "s" : "f";
    quant(D, 1, X, y.attn_norm, T, true); barrier();
    mvb(y.q, 0, PQ, T); if (y.haskv) { mvb(y.k, 0, PK, T); mvb(y.v, 0, PV, T); } barrier();
    PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = y.kk; r.a[6] = y.vv;
    r.a[8] = y.swa ? rope_s : rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = 1 | 2 | 4; r.f0 = eps; r.f1 = 1.0f;
    dispatch("qk_rope_" + h + mx, y.haskv ? NH + 2 * NKV : NH, r, T); barrier();  // KV-shared layers: q only
    PC a{}; a.a[0] = PQ; a.a[1] = y.kk; a.a[2] = y.vv; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV;
    dispatch("attn_g_" + h + mx, NKV * SPLITS, a, T); barrier();
    dispatch("attn_merge_" + h, NH, a, T); barrier();
    quant(NH * y.hd, 0, PATT, 0, T, true); barrier();
    mvb(y.o, 0, PT, T); barrier();
    norm_add(PT, y.post_attn, 0, T, X); barrier();
    quant(D, 1, X, y.ffn_norm, T, true); barrier();
    mvb(y.gate, 0, PG, T); mvb(y.up, 0, PU, T); barrier();
    quant(y.F, 3, PG, PU, T, true); barrier();  // gelu(gate) * up
    mvb(y.down, 0, PT, T); barrier();
    norm_add(PT, y.post_ffn, 0, T, X); barrier();
    quant(D, 0, X, 0, T, true); barrier();  // per-layer input: x += RMSNorm(proj(gelu(gate . x) * input_l)) * w, then * layer scale
    mvb(y.igate, 0, PGT, T); barrier();
    quant(PLD, 3, PGT, PLEb + (uint64_t)l * PLD * 4, T, true, NL * PLD); barrier();
    mvb(y.iproj, 0, PT, T); barrier();
    norm_add(PT, y.post_ple, y.oscale, T, X); barrier();
  }
  void gemma_pass(uint32_t T, int mode) {
    const std::string mx = mode == 2 ? "_m" : "";
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = mode ? 1 : 0; e.f1 = sqrtf((float)D);
    dispatch("embed" + mx, T, e);
    PC e2{}; e2.a[0] = ple.a0; e2.a[1] = ple.a1; e2.a[2] = ple.a2; e2.a[3] = PPLR; e2.u0 = mode ? 1 : 0; e2.f1 = sqrtf((float)PLD) / sqrtf(2.0f);
    dispatch("embed_ple" + mx, T, e2); barrier();
    // per-layer inputs: RMSNorm(per_layer_model_proj . x0) * w / sqrt(2) + the token's per-layer embedding row
    quant(D, 0, PX, 0, T, true); barrier();
    mvb(plproj, 0, PPLE, T); barrier();
    PC pl{}; pl.a[0] = PPLE; pl.a[1] = plnorm; pl.a[2] = PPLR; pl.u0 = NL; pl.f0 = eps * D; dispatch("ple_comb", NL, pl, T); barrier();
    for (uint32_t l = 0; l < NL; l++) gemma_layer(l, T, mx, PX, PPLE);
    quant(D, 1, PX, out_norm, T, true, 0, PHN); barrier();
    const uint64_t lo = mode ? PLOG : logits_a;
    mvb(head, 0, lo, T); barrier();
    if (softcap > 0) { PC sc{}; sc.a[0] = lo; sc.u0 = T * NV; sc.f0 = softcap; dispatch("softcap", (T * NV + 255) / 256, sc); barrier(); }
    PC am{}; am.a[0] = lo; am.a[1] = vout_a; am.u0 = NV; am.u1 = mode ? 1 : 0; dispatch("argmax", 1, am, T); barrier();
  }
  void record(bool profile = false, bool readback = false) {
    if (getenv("OURS_DUMP")) { dump_bytes = opart - x; dumpb = alloc(dump_bytes * 512, SYS); }
    if (profile) { VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 512; VK(vkCreateQueryPool(dev, &qi, nullptr, &qp)); }
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK(vkAllocateCommandBuffers(dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    VK(vkBeginCommandBuffer(cb, &bi));
    if (qp) { vkCmdResetQueryPool(cb, qp, 0, 512); }
    barrier();  // orders this token after the previous submission of the same buffer
    if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    if (gemma) { pf_init(); gemma_pass(1, 0); } else {
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = x; dispatch("embed", 1, e); barrier();
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      if (y.lin) { lin_layer(y, 1); continue; }
      mv(y.q, 0, x, y.attn_norm, q); mv(y.k, 0, x, y.attn_norm, k); mv(y.v, 0, x, y.attn_norm, v); barrier();  // q/k/v overlap
      PC r{}; r.a[0] = q; r.a[1] = k; r.a[2] = v; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = kv.addr + (2 * y.li) * kvl; r.a[6] = kv.addr + (2 * y.li + 1) * kvl;
      r.a[8] = rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0); r.f0 = eps; r.f1 = rope_mscale;
      dispatch("qk_rope", NH + 2 * NKV, r); barrier();
      PC a{}; a.a[0] = q; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = att; a.a[6] = q; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV;
      dispatch(hybrid ? "attn_dec" : "attn_split", NKV * SPLITS, a); barrier();
      dispatch("attn_merge", NH, a); barrier();
      mv(y.o, 1, att, 0, x); barrier();
      mv(y.gate, 2, x, y.ffn_norm, ffn, &y.up); barrier();
      mv(y.down, 1, ffn, 0, x); barrier();
    }
    mv(head, 0, x, out_norm, logits_a); barrier();
    PC am{}; am.a[0] = logits_a; am.u0 = NV; dispatch("argmax", 1, am); barrier();
    }
    if (readback) {  // copy logits to cached system RAM: CPU reads of ReBAR VRAM are uncached and cost ~80 ms per 600 KB
      rb = alloc(NV * 4, SYS); rb_logits = (float*)rb.map;
      VkMemoryBarrier cb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cb2, 0, nullptr, 0, nullptr);
      VkBufferCopy bc{0, 0, NV * 4}; vkCmdCopyBuffer(cb, host.b, rb.b, 1, &bc);
      VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);
    }
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(cb));
  }

  // Runs n decode steps back to back on the GPU (each step feeds the token the previous one picked).
  void steps(uint32_t n) {
    // One submit call per step: RADV chains command buffers inside a single submit, and chaining the same
    // buffer to itself hung the GPU. Separate calls don't wait on each other, so the GPU queue stays full.
    VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s.commandBufferCount = 1; s.pCommandBuffers = &cb;
    for (uint32_t i = 0; i < n; i++) VK(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(queue));
    passed(cur_slot, 0);
  }
  void passed(uint32_t s, int32_t row) { npass++; hpass[s] = npass; hrow[s] = row; hbase[s] = 0; }  // a pass wrote PHN (see hrow)
  // Sets the input token and position through the GPU, never by CPU writes into memory the GPU also writes: a CPU write
  // can be shadowed by a stale GPU L2 line from the previous step's argmax (seen as rare nondeterminism and NaN chunks).
  VkCommandPool spool = VK_NULL_HANDLE; VkCommandBuffer scb;
  void feed(uint32_t token, uint32_t pos) {
    if (!spool) {
      VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
      VK(vkCreateCommandPool(dev, &ci, nullptr, &spool));
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, spool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
      VK(vkAllocateCommandBuffers(dev, &ai, &scb));
    }
    VK(vkResetCommandBuffer(scb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(scb, &bi));
    uint32_t tp[2] = {token, pos}; size_t so = state_a - host.addr;
    VkMemoryBarrier wb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(scb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, nullptr, 0, nullptr);  // previous step done with state
    if (hybrid && pos == 0) { vkCmdFillBuffer(scb, ssm.b, 0, VK_WHOLE_SIZE, 0); vkCmdFillBuffer(scb, convst.b, 0, VK_WHOLE_SIZE, 0); }  // a new sequence
    vkCmdUpdateBuffer(scb, host.b, so, 8, tp); vkCmdUpdateBuffer(scb, host.b, so + (2 + pos) * 4, 4, &token); put_slot(scb, false);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(scb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(scb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &scb;
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    steps(1);
  }

  // ---- Prefill (Step 3): the prompt in micro-batches of up to UB tokens, int8 GEMMs ----
  static constexpr uint32_t UB = 512, LOGROWS = 64;
  uint32_t PFW(uint32_t hd) const { const char* e = getenv(hd == 512 ? "OURS_PFW512" : "OURS_PFW"); return e ? atoi(e) : 2; }  // attn_pf: waves per workgroup
  uint32_t PFQB(uint32_t hd) const { const char* e = getenv(hd == 512 ? "OURS_PFQB512" : "OURS_PFQB"); return e ? atoi(e) : std::max(1u, (hd == 512 ? 8 : 16) / (NH / NKV)); }  // attn_pf: queries per workgroup (rows: 16, head dim 512: 8)
  uint32_t gtm = getenv("OURS_GTILE") ? getenv("OURS_GTILE")[0] - '0' : 4, gtn = getenv("OURS_GTILE") ? getenv("OURS_GTILE")[2] - '0' : 4;  // GEMM micro-tile, e.g. 4x8  // LOGROWS: rows per all-logits slice (check / kld)
  Buf pf{}, pfl{}; uint64_t PB = 0, PX = 0, PS16, PQ8, PD8, PS8, PQ, PK, PV, PATT, PG, PU, PLOG;
  VkCommandPool ppool = VK_NULL_HANDLE; VkCommandBuffer pcb; std::vector<VkCommandBuffer> pcbs; uint32_t pci = 0;

  void pf_init() {
    if (PX) return;
    uint32_t Kmax = std::max({D, F, NH * HD, VD}), FC = std::max(F, CD);  // hybrid: PG / PU also hold DeltaNet qkv / conv out
    size_t n = 0; auto sz = [&](size_t b) { size_t o = n; n += (b + 255) / 256 * 256; return o; };
    size_t oX = sz((size_t)UB * D * 4), oQ8 = sz((size_t)UB * Kmax), oD8 = sz((size_t)UB * Kmax / 8), oS8 = sz((size_t)UB * Kmax / 8),
           oQ = sz((size_t)UB * std::max(NH * HD * (hybrid ? 2 : 1), VD) * 4), oK = sz((size_t)UB * NKV * HD * 4), oV = sz((size_t)UB * NKV * HD * 4), oA = sz((size_t)UB * std::max(NH * HD, VD) * 4),
           oG = sz((size_t)UB * FC * 4), oU = sz((size_t)UB * FC * 4), oB = sz((size_t)UB * 2 * NVH * 4), oL = sz((size_t)LOGROWS * NV * 4), o16 = sz((size_t)VMAX * Kmax / 16 * 4);
    size_t oR = gemma ? sz((size_t)UB * NL * PLD * 4) : 0, oE = gemma ? sz((size_t)UB * NL * PLD * 4) : 0, oT = gemma ? sz((size_t)UB * D * 4) : 0, oGT = gemma ? sz((size_t)UB * PLD * 4) : 0;
    pf = alloc(n, DEV); uint64_t b = pf.addr;
    if (gemma) { PPLR = b + oR; PPLE = b + oE; PT = b + oT; PGT = b + oGT; }
    PX = b + oX; PQ8 = b + oQ8; PD8 = b + oD8; PS8 = b + oS8; PQ = b + oQ; PK = b + oK; PV = b + oV; PATT = b + oA; PG = b + oG; PU = b + oU; PLOG = b + oL; PS16 = b + o16; PB = b + oB;
    VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK(vkCreateCommandPool(dev, &ci, nullptr, &ppool));
    pcbs.resize(96);  // one submission per layer: the kernel resets the GPU when a single job runs longer than ~2 s
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ppool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, (uint32_t)pcbs.size()};
    VK(vkAllocateCommandBuffers(dev, &ai, pcbs.data()));
    if (gemma) { fprintf(stderr, "prefill buffers %.1f MiB\n", n / 1048576.0); return; }  // GEMM pipelines made as used
    auto gp = [&](const Mat& m) { for (int add = 0; add < 2; add++) { std::string k = gk(m, add); if (!P.count(k)) P[k] = pipe(std::string("gemm_") + ty(m.type) + "_" + std::to_string(gtm) + "x" + std::to_string(gtn), {m.K, (uint32_t)add}); } };
    for (auto& y : L) {
      if (y.lin) { gp(y.qkv); gp(y.z); gp(y.beta); gp(y.alpha); gp(y.sout); } else { gp(y.q); gp(y.k); gp(y.v); gp(y.o); }
      gp(y.gate); gp(y.up); gp(y.down);
    }
    gp(head);
    for (uint32_t K : {D, NH * HD, F, hybrid ? VD : D}) for (uint32_t mode = 0; mode < 3; mode++) P[qk(K, mode)] = pipe("quant_rows", {K, mode});
    if (!hybrid) P["attn_prefill"] = pipe("attn_prefill", {NH / NKV, getenv("OURS_ATT32") ? 0u : 1u, 0, 0, 0, 0, 0, 0, 0, kv8}, pgc());  // OURS_ATT32: fp32-only attention
    fprintf(stderr, "prefill buffers %.1f MiB\n", n / 1048576.0);
  }
  static std::string gk(const Mat& m, bool add) { return std::string("gemm_") + ty(m.type) + std::to_string(m.K) + (add ? "a" : "w"); }
  static std::string qk(uint32_t K, uint32_t mode) { return "quant" + std::to_string(K) + "_" + std::to_string(mode); }
  void quant(uint32_t K, uint32_t mode, uint64_t in, uint64_t b, uint32_t T, bool s16 = false, uint32_t bstride = 0, uint64_t fout = 0, uint64_t a8 = 0) {  // s16: also per-16 sums (T <= VMAX); fout: also the float rows; a8: mode 4's norm weight
    if (!P.count(qk(K, mode))) P[qk(K, mode)] = pipe("quant_rows", {K, mode});
    PC p{}; p.a[0] = in; p.a[1] = b; p.a[2] = PQ8; p.a[3] = PD8; p.a[4] = PS8; p.a[5] = s16 ? PS16 : 0; p.a[6] = fout; p.a[8] = a8; p.u0 = bstride; p.f0 = eps; dispatch(qk(K, mode), T, p);
  }
  void gemm(const Mat& m, bool add, uint32_t T, uint64_t out, uint32_t ldo) {
    if (!P.count(gk(m, add))) P[gk(m, add)] = pipe(std::string("gemm_") + ty(m.type) + "_" + std::to_string(gtm) + "x" + std::to_string(gtn), {m.K, (uint32_t)add});
    PC p{}; p.a[0] = m.a0; p.a[1] = m.a1; p.a[2] = m.a2; p.a[3] = PQ8; p.a[4] = PD8; p.a[5] = PS8; p.a[6] = out; p.u0 = m.rows; p.u1 = T; p.u2 = ldo;
    dispatch(gk(m, add), (m.rows + 16 * gtm - 1) / (16 * gtm), p, (T + 16 * gtn - 1) / (16 * gtn));
  }
  void to_transfer() {  // shader writes -> transfer reads (copies of results)
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
  }
  void set_state(const uint32_t* w, uint32_t word, uint32_t n) {  // GPU-side update of state words (see feed())
    VkMemoryBarrier wb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, nullptr, 0, nullptr);
    vkCmdUpdateBuffer(cb, host.b, state_a - host.addr + word * 4, n * 4, w);
    VkMemoryBarrier rb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &rb2, 0, nullptr, 0, nullptr);
  }
  // Records into the next prefill command buffer (dispatch/barrier/mv write to `cb`, so swap it in) and submits it;
  // wait: then waits for the queue (always when profiling). The barrier at the start orders it after earlier submissions.
  template <class F> void pf_run(F body, bool wait = true) {
    if (pci == pcbs.size()) { VK(vkQueueWaitIdle(queue)); pci = 0; }
    pcb = pcbs[pci++];
    VK(vkResetCommandBuffer(pcb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(pcb, &bi));
    std::swap(cb, pcb); VkQueryPool q0 = qp; qp = VK_NULL_HANDLE; std::string c0 = cur; std::vector<std::string> st0; std::swap(st0, stage);
    if (getenv("OURS_PFPROF")) {  // per-stage timestamps, summed by kernel into pfprof
      if (!pfqp) { VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2048; VK(vkCreateQueryPool(dev, &qi, nullptr, &pfqp)); }
      qp = pfqp; cur.clear(); vkCmdResetQueryPool(cb, qp, 0, 2048); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    }
    barrier(); body(); barrier();
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    bool prof = qp != VK_NULL_HANDLE; std::vector<std::string> st = stage;
    std::swap(cb, pcb); qp = q0; cur = c0; std::swap(st0, stage);
    VK(vkEndCommandBuffer(pcb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &pcb;
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    if (wait || prof) { VK(vkQueueWaitIdle(queue)); pci = 0; }
    if (prof) {
      std::vector<uint64_t> ts(st.size() + 1); VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(phys, &pr);
      VK(vkGetQueryPoolResults(dev, pfqp, 0, ts.size(), ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT));
      for (size_t i = 0; i < st.size(); i++) pfprof[st[i]] += (ts[i + 1] - ts[i]) * pr.limits.timestampPeriod / 1e6;  // ms
    }
  }
  VkQueryPool pfqp = VK_NULL_HANDLE; std::map<std::string, double> pfprof;
  // ---- Host-RAM prompt cache (server --cache-ram): a slot's KV pages (and, Qwen3.5, the recurrent state) to host memory and
  // back, through a staging buffer in system RAM. Per layer K / V: [NKV][NCELL][bytes per cell] (int8 KV: then the scales,
  // [NKV][NCELL][HD / 32] f16; shaders/kv.glsl).
  Buf pstage{};
  template <class F> void kv_regions(F f) const {  // f(buffer offset of the region, bytes per cell) for every KV region
    auto one = [&](uint64_t base, uint32_t hd) {
      if (!kv8) { f(base - kv.addr, (size_t)hd * 2); return; }
      f(base - kv.addr, (size_t)hd); f(base - kv.addr + (uint64_t)NKV * NCELL * hd, (size_t)hd / 32 * 2);
    };
    if (gemma) { for (auto& y : L) if (y.haskv) { one(y.kk, y.hd); one(y.vv, y.hd); } return; }
    const uint64_t kvl = kvbytes();
    for (uint32_t i = 0; i < NATT; i++) { one(kv.addr + 2 * i * kvl, HD); one(kv.addr + (2 * i + 1) * kvl, HD); }
  }
  size_t park_bytes(uint32_t npos) const {  // host bytes for positions < npos (whole pages), plus the recurrent state
    const size_t np = (npos + PAGE - 1) / PAGE; size_t n = 0;
    kv_regions([&](uint64_t, size_t bpc) { n += np * NKV * PAGE * bpc; });
    return n + (hybrid ? ssm.size + convst.size : 0);
  }
  // slot s's pages of positions < npos (reserved) <-> host (park_bytes(npos) bytes)
  void park_copy(uint32_t s, uint32_t npos, uint8_t* host, bool save) {
    const size_t np = (npos + PAGE - 1) / PAGE, total = park_bytes(npos);
    if (spg[s].size() < np) die("park_copy: pages not reserved");
    if (pstage.size < total) { if (pstage.size) { VK(vkQueueWaitIdle(queue)); vkDestroyBuffer(dev, pstage.b, nullptr); vkFreeMemory(dev, pstage.m, nullptr); } pstage = alloc(total, SYS); }
    std::vector<VkBufferCopy> rg; size_t off = 0;
    kv_regions([&](uint64_t base, size_t bpc) {
      for (uint32_t h = 0; h < NKV; h++) for (size_t i = 0; i < np; i++) {
        const VkDeviceSize a = base + ((uint64_t)h * NCELL + (uint64_t)spg[s][i] * PAGE) * bpc, w = PAGE * bpc;
        rg.push_back(save ? VkBufferCopy{a, off, w} : VkBufferCopy{off, a, w}); off += w;
      }
    });
    if (!save) memcpy(pstage.map, host, total);
    pf_run([&] {
      VkMemoryBarrier b0{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b0, 0, nullptr, 0, nullptr);
      if (save) vkCmdCopyBuffer(cb, kv.b, pstage.b, rg.size(), rg.data()); else vkCmdCopyBuffer(cb, pstage.b, kv.b, rg.size(), rg.data());
      if (hybrid) {
        VkBufferCopy a{0, off, ssm.size}, b{0, off + ssm.size, convst.size}, a2{off, 0, ssm.size}, b2{off + ssm.size, 0, convst.size};
        if (save) { vkCmdCopyBuffer(cb, ssm.b, pstage.b, 1, &a); vkCmdCopyBuffer(cb, convst.b, pstage.b, 1, &b); }
        else { vkCmdCopyBuffer(cb, pstage.b, ssm.b, 1, &a2); vkCmdCopyBuffer(cb, pstage.b, convst.b, 1, &b2); }
      }
      VkMemoryBarrier b1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b1, 0, nullptr, 0, nullptr);
    });
    if (save) memcpy(host, pstage.map, total);
  }
  // Prefill tokens at positions p0.. (one micro-batch, T <= UB). last: then LM head + argmax on the last row, so decode
  // steps() continue from position p0 + T exactly as after feed().
  void prefill_ub(const int32_t* toks, uint32_t T, uint32_t p0, bool last) {
    pf_run([&] {
      if (hybrid && p0 == 0) {  // a new sequence: zero the recurrent state (set_state's barrier then orders it before the shaders)
        VkMemoryBarrier wb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, nullptr, 0, nullptr);
        vkCmdFillBuffer(cb, ssm.b, 0, VK_WHOLE_SIZE, 0); vkCmdFillBuffer(cb, convst.b, 0, VK_WHOLE_SIZE, 0);
      }
      set_state(&p0, 1, 1); set_state((const uint32_t*)toks, 2 + p0, T); put_slot(cb);
      PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = 1; dispatch("embed", T, e); barrier();
    }, false);
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) pf_run([&] {
      const Layer& y = L[l];
      quant(D, 1, PX, y.attn_norm, T); barrier();
      if (y.lin) {  // DeltaNet over the micro-batch: projections, conv, the recurrence token by token in one dispatch
        gemm(y.qkv, false, T, PG, CD); gemm(y.z, false, T, PQ, VD); gemm(y.beta, false, T, PB, NVH); gemm(y.alpha, false, T, PB + (uint64_t)UB * NVH * 4, NVH); barrier();
        PC c{}; c.a[0] = PG; c.a[1] = y.conv_w; c.a[2] = convst.addr + (uint64_t)y.li * CD * 3 * 4; c.a[3] = PU; c.u0 = CD; c.u1 = T; c.u2 = 1;
        dispatch("gdn_conv", (CD + 255) / 256, c, (T + 15) / 16); barrier();
        PC st{}; st.a[0] = PU; st.a[1] = PB; st.a[2] = y.gp; st.a[3] = PQ; st.a[4] = ssm.addr + (uint64_t)y.li * NVH * 128 * 128 * 4; st.a[5] = PATT; st.u0 = T; st.u2 = UB * NVH; st.f0 = eps;
        st.a[6] = PG; st.a[8] = c.a[2];  // gdn_prep writes the conv state
        dispatch("gdn_prep", T, st); barrier();
        dispatch("gdn_scan", NVH * 16, st); barrier();  // 16 waves per head, 8 columns each
        quant(VD, 4, PATT, PQ, T, false, 0, 0, y.gp + 2 * NVH * 4); barrier();  // gated RMS norm, then int8
        gemm(y.sout, true, T, PX, D); barrier();
        quant(D, 1, PX, y.ffn_norm, T); barrier();
        gemm(y.gate, false, T, PG, F); gemm(y.up, false, T, PU, F); barrier();
        quant(F, 2, PG, PU, T); barrier();
        gemm(y.down, true, T, PX, D); barrier();
        return;
      }
      const uint32_t QW = NH * HD * (hybrid ? 2 : 1);
      gemm(y.q, false, T, PQ, QW); gemm(y.k, false, T, PK, NKV * HD); gemm(y.v, false, T, PV, NKV * HD); barrier();
      PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = kv.addr + (2 * y.li) * kvl; r.a[6] = kv.addr + (2 * y.li + 1) * kvl;
      r.a[8] = rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0); r.f0 = eps; r.f1 = rope_mscale;
      dispatch("qk_rope", NH + 2 * NKV, r, T); barrier();
      if (hybrid) {  // gated attention, head dim 256
        PC a{}; a.a[0] = PQ; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = T; a.f1 = 0.0625f;
        dispatch("attn_pf", NKV, a, (T + PFQB(HD) - 1) / PFQB(HD)); barrier();
      } else {
        PC a{}; a.a[0] = PQ; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = T;
        dispatch("attn_prefill", NKV, a, (T + 3) / 4); barrier();
      }
      quant(NH * HD, 0, PATT, 0, T); barrier();
      gemm(y.o, true, T, PX, D); barrier();
      quant(D, 1, PX, y.ffn_norm, T); barrier();
      gemm(y.gate, false, T, PG, F); gemm(y.up, false, T, PU, F); barrier();
      quant(F, 2, PG, PU, T); barrier();
      gemm(y.down, true, T, PX, D); barrier();
    }, false);
    if (last) pf_run([&] {
      uint32_t pl = p0 + T - 1; set_state(&pl, 1, 1);  // argmax records the next token at p0 + T and advances pos
      mv(head, 0, PX + (uint64_t)(T - 1) * D * 4, out_norm, logits_a); barrier();
      PC am{}; am.a[0] = logits_a; am.u0 = NV; dispatch("argmax", 1, am); barrier();
    }, false);
  }
  // One prompt piece as the generator runs it (GPU idle after). emb: the rows' input embeddings instead of tokens ([T][D]
  // floats, an image's encoder output; Gemma 4 only).
  void prefill_chunk(const int32_t* toks, uint32_t T, uint32_t p0, bool last, const float* emb = nullptr) {
    if (gemma) { pf_init(); prefill_gemma_ub(toks, T, p0, last, emb); VK(vkQueueWaitIdle(queue)); pci = 0; if (last) passed(cur_slot, 0); return; }
    if (emb) die("embedding input: Gemma 4 only");
    pf_init(); prefill_ub(toks, T, p0, last); VK(vkQueueWaitIdle(queue)); pci = 0;
  }
  // Gemma 4 prompt micro-batch: GEMMs over the T rows (one submission per layer), attention in VMAX-row pieces with the
  // decode kernel (each row reads its window / prefix). last: then the LM head on the last row, as prefill_ub.
  // emb: input embedding rows (an image) instead of tokens: not scaled, per-layer inputs from token 0 (as llama.cpp)
  Buf upl{};  // their staging copy (CPU writes only; the GPU just reads it, after the previous piece has finished)
  void prefill_gemma_ub(const int32_t* toks, uint32_t T, uint32_t p0, bool last, const float* emb = nullptr) {
    if (emb) { if (!upl.size) upl = alloc((size_t)UB * D * 4, BAR); memcpy(upl.map, emb, (size_t)T * D * 4); }
    pf_run([&] {
      set_state(&p0, 1, 1);
      if (emb) { std::vector<uint32_t> z(T, 0); set_state(z.data(), 2 + p0, T); } else set_state((const uint32_t*)toks, 2 + p0, T);
      put_slot(cb);
      if (emb) {
        VkMemoryBarrier b1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b1, 0, nullptr, 0, nullptr);
        VkBufferCopy bc{0, PX - pf.addr, (VkDeviceSize)T * D * 4}; vkCmdCopyBuffer(cb, upl.b, pf.b, 1, &bc);
        VkMemoryBarrier b2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b2, 0, nullptr, 0, nullptr);
      } else { PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = 1; e.f1 = sqrtf((float)D); dispatch("embed", T, e); }
      PC e2{}; e2.a[0] = ple.a0; e2.a[1] = ple.a1; e2.a[2] = ple.a2; e2.a[3] = PPLR; e2.u0 = 1; e2.f1 = sqrtf((float)PLD) / sqrtf(2.0f); dispatch("embed_ple", T, e2); barrier();
      quant(D, 0, PX, 0, T); barrier();
      gemm(plproj, false, T, PPLE, NL * PLD); barrier();
      PC pl{}; pl.a[0] = PPLE; pl.a[1] = plnorm; pl.a[2] = PPLR; pl.u0 = NL; pl.f0 = eps * D; dispatch("ple_comb", NL, pl, T); barrier();
    }, false);
    // Layers that share an earlier layer's KV write nothing: the prompt needs them only for its last row (its logits), so
    // they run on that row alone (as llama.cpp prunes), unless every row's output is wanted (allrows: check / kld).
    uint32_t lend = NL; while (!allrows && lend > 0 && !L[lend - 1].haskv) lend--;
    for (uint32_t l = 0; l < lend; l++) pf_run([&] {
      const Layer& y = L[l]; const std::string h = y.swa ? "s" : "f"; const uint32_t QD = NH * y.hd;
      if (l == 0) { quant(D, 1, PX, y.attn_norm, T); barrier(); }  // later layers: fused into the previous layer's last norm_add
      gemm(y.q, false, T, PQ, QD); if (y.haskv) { gemm(y.k, false, T, PK, NKV * y.hd); gemm(y.v, false, T, PV, NKV * y.hd); } barrier();
      PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = y.kk; r.a[6] = y.vv;
      r.a[8] = y.swa ? rope_s : rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = 1 | 2 | 4; r.f0 = eps; r.f1 = 1.0f;
      dispatch("qk_rope_" + h, y.haskv ? NH + 2 * NKV : NH, r, T); barrier();
      { PC a{}; a.a[0] = PQ; a.a[1] = y.kk; a.a[2] = y.vv; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = T; a.f1 = 1.0f;
        dispatch("attn_pf_" + h, NKV, a, (T + PFQB(y.hd) - 1) / PFQB(y.hd)); barrier(); }
      quant(QD, 0, PATT, 0, T); barrier();
      gemm(y.o, false, T, PT, D); barrier();
      norm_addq(PT, y.post_attn, 0, T, y.ffn_norm); barrier();
      gemm(y.gate, false, T, PG, y.F); gemm(y.up, false, T, PU, y.F); barrier();
      quant(y.F, 3, PG, PU, T); barrier();
      gemm(y.down, false, T, PT, D); barrier();
      norm_addq(PT, y.post_ffn, 0, T, 0); barrier();
      gemm(y.igate, false, T, PGT, PLD); barrier();
      quant(PLD, 3, PGT, PPLE + (uint64_t)l * PLD * 4, T, false, NL * PLD); barrier();
      gemm(y.iproj, false, T, PT, D); barrier();
      if (l + 1 < lend) norm_addq(PT, y.post_ple, y.oscale, T, L[l + 1].attn_norm); else norm_add(PT, y.post_ple, y.oscale, T);
      barrier();
    }, false);
    if (last) pf_run([&] {
      uint32_t pl = p0 + T - 1; set_state(&pl, 1, 1);  // argmax records the next token at p0 + T and advances pos
      for (uint32_t l = lend; l < NL; l++) gemma_layer(l, 1, "", PX + (uint64_t)(T - 1) * D * 4, PPLE + (uint64_t)(T - 1) * NL * PLD * 4);
      quant(D, 1, PX + (uint64_t)(T - 1) * D * 4, out_norm, 1, true, 0, PHN); barrier();
      mvb(head, 0, logits_a, 1); barrier();
      if (softcap > 0) { PC sc{}; sc.a[0] = logits_a; sc.u0 = NV; sc.f0 = softcap; dispatch("softcap", (NV + 255) / 256, sc); barrier(); }
      PC am{}; am.a[0] = logits_a; am.u0 = NV; dispatch("argmax", 1, am); barrier();
    }, false);
  }
  void prefill(const int32_t* toks, uint32_t n, uint32_t p0, bool last = true) {
    if (gemma) {
      pf_init();
      for (uint32_t c = 0; c < n; c += UB) prefill_gemma_ub(toks + c, std::min(UB, n - c), p0 + c, last && c + UB >= n);
      VK(vkQueueWaitIdle(queue)); pci = 0; if (last) passed(cur_slot, 0);
      return;
    }
    pf_init();
    for (uint32_t c = 0; c < n; c += UB) prefill_ub(toks + c, std::min(UB, n - c), p0 + c, last && c + UB >= n);
    VK(vkQueueWaitIdle(queue)); pci = 0;
  }
  // Logits of rows r0 .. r0+n-1 (n <= LOGROWS) of the last micro-batch, into cached RAM: returns [n][NV].
  const float* pf_logits(uint32_t r0, uint32_t n) {
    pfl_init();
    pf_run([&] {
      quant(D, 1, PX + (uint64_t)r0 * D * 4, out_norm, n); barrier();
      gemm(head, false, n, PLOG, NV);
      if (softcap > 0) { barrier(); PC sc{}; sc.a[0] = PLOG; sc.u0 = n * NV; sc.f0 = softcap; dispatch("softcap", (n * NV + 255) / 256, sc); }
      VkMemoryBarrier cb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cb2, 0, nullptr, 0, nullptr);
      VkBufferCopy bc{PLOG - pf.addr, 0, (VkDeviceSize)n * NV * 4}; vkCmdCopyBuffer(cb, pf.b, pfl.b, 1, &bc);
    });
    return (const float*)pfl.map;
  }

  // ---- Speculative decoding (Step 4): verify up to VMAX tokens in one pass ----
  // Batched matvec: NC input columns (tokens) per weight read. Input [NC][K], output [NC][rows] (see matvec shaders).
  static constexpr uint32_t VMAX = 16;
  // exact (Gemma): batched passes use the one-column (decode) configuration for every column count, so each column runs the
  // decode step's math (the low-bit matvec adds without contraction): greedy output does not depend on drafting or batching
  bool exact = false;
  // Input: the last quant(..., s16 = true) (PQ8 / PD8 / PS16), so norms and SiLU are already applied.
  void mvb(const Mat& m, int mode, uint64_t out, uint32_t nc, const Mat* m2 = nullptr) {
    const bool ex = exact && gemma && nc > 1;
    std::string k = key(m.type, m.K, mode), kb = k + (ex ? "_x" : "_n") + std::to_string(nc);  // (pipeline key; gmax is fixed per kind and nc)
    Cfg c = cfg[k];
    std::string k8 = k + "_n8";
    auto pick = [&](uint32_t n, Cfg& cc) {
      if (vcfg.count(k + "_n" + std::to_string(n))) cc = vcfg[k + "_n" + std::to_string(n)];
      else if (n > 8 && vcfg.count(k8)) cc = vcfg[k8];  // > 8 tokens run as groups of 8 in the kernel
      else if (n > 2) { cc.tpr = 8; cc.nr = 1; }  // untuned default: 8 lanes per row share each input read (LDS broadcast)
    };
    // LDS holds the int8 input of all columns (K / KS * 11/8 bytes each): split K further for add-out kinds to keep it small
    // LDS: up to 16 input columns in one group if they fit in 60 KB (one weight pass), else groups of 8 (two passes)
    auto split = [&](Cfg& cc, uint32_t n) {  // the K split and LDS group for n columns
      uint32_t gm = n > 8 && 16 * m.K / cc.ks * 11 / 8 <= 61440 ? 16 : 8;
      if (getenv("OURS_GMAX")) gm = atoi(getenv("OURS_GMAX"));
      auto lds = [&] { return std::min(n, gm) * m.K / cc.ks * 11 / 8; };  // plain outputs (Gemma) split only past the LDS size
      while (((mode == 1 && lds() > (gm > 8 ? 61440u : 32768u)) || (mode == 0 && lds() > 61440u)) && m.K % (256 * cc.ks * 2) == 0 && cc.ks * 2 * n <= 64) cc.ks *= 2;
      return gm;
    };
    Cfg c1 = c; pick(1, c1); split(c1, 1); pick(nc, c); uint32_t gmax = split(c, nc);
    if (getenv("OURS_VNR")) c.nr = atoi(getenv("OURS_VNR"));
    if (getenv("OURS_VTPR")) c.tpr = atoi(getenv("OURS_VTPR"));
    // exact: a column's sum depends on the lanes per row and the K split only: those of the one-column (decode) configuration;
    // rows per thread / per workgroup stay the batched ones; columns per LDS group as they fit (no effect on a column's math)
    if (ex) { c.tpr = c1.tpr; c.ks = c1.ks; gmax = 1; while (gmax < 16 && gmax < nc && 2 * gmax * m.K / c.ks * 11 / 8 <= 61440) gmax *= 2; }
    if (!P.count(kb)) {
      std::string ty = k.substr(0, 3);
      P[kb] = pipe("matvec_" + ty + "_t" + std::to_string(c.tpr) + (ty[2] == 'k' ? "_q8" : ""), {c.wg, m.K, 0, c.nr, false, mode == 2, mode == 1, c.ks, c.rb, nc, true, gmax});
    }
    bool q6 = m.type == GGML_Q6_K; PC pc{};
    pc.a[0] = m.a0; pc.a[1] = m.a1; pc.a[2] = q6 ? m.a2 : (m2 ? m2->a0 : 0); pc.a[3] = m2 ? m2->a1 : 0;
    if (m2 && m2->type != m.type) die("gate and up must have the same type");
    if (q6 && m2) {  // Q6_K dual: the kernel finds the second matrix at one offset from all three streams (built back to back)
      if (m2->type != m.type || m2->a1 - m.a1 != m2->a0 - m.a0 || m2->a2 - m.a2 != m2->a0 - m.a0 || m2->a0 - m.a0 > 0xFFFFFFFFull) die("Q6_K gate/up not laid out back to back");
      pc.u1 = m2->a0 - m.a0;
    }
    pc.a[4] = PQ8; pc.a[5] = PD8; pc.a[8] = PS16; pc.a[6] = out; pc.u0 = m.rows;
    uint32_t per = c.wg / c.tpr * c.nr * c.rb, groups = (m.rows + per - 1) / per;
    if (c.ks > 1) {
      pc.a[6] = partial; dispatch(kb, groups * c.ks, pc); barrier();
      PC r{}; r.a[0] = partial; r.a[1] = out; r.u0 = m.rows * nc; r.u1 = c.ks; r.u2 = mode == 1 ? 0 : 1; dispatch("add_partials", (m.rows * nc + 255) / 256, r);
    } else dispatch(kb, groups, pc);
  }
  std::map<uint32_t, VkCommandBuffer> vcb; std::map<uint32_t, VkQueryPool> vprof; std::map<uint32_t, std::vector<std::string>> vstage;  // pre-recorded verify pass per token count
  // multi: rows are separate sequences (one decode step each for several slots): token, position and slot per row from the
  // row table (see multi()), attention per row in its own slot's pages.
  VkCommandBuffer verify_cb(uint32_t T, bool multi = false) {
    const uint32_t key = T | (multi ? 256u : 0u) | (exact && gemma ? 512u : 0u);
    if (vcb.count(key)) return vcb[key];
    if (!q8) die("verify needs the int8 matvec path");
    if (multi && hybrid) die("multi-slot passes are not supported for Qwen3.5");
    pf_init();
    if (hybrid && !vsave.size) vsave = alloc((size_t)NLIN * VMAX * (CD + 2 * NVH) * 4, DEV);
    VkCommandBuffer c; VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK(vkAllocateCommandBuffers(dev, &ai, &c));
    std::swap(cb, c); VkQueryPool q0 = qp; qp = VK_NULL_HANDLE; stage.clear(); cur.clear();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    VK(vkBeginCommandBuffer(cb, &bi));
    if (getenv("OURS_VPROF")) {  // per-stage timestamps of this pass (read by vbench)
      VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 1024; VK(vkCreateQueryPool(dev, &qi, nullptr, &qp));
      vprof[key] = qp; vkCmdResetQueryPool(cb, qp, 0, 1024); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    }
    barrier();
    if (gemma) gemma_pass(T, multi ? 2 : 1); else {
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = PX; e.u0 = 1; dispatch(multi ? "embed_m" : "embed", T, e); barrier();
    const uint64_t kvl = kvbytes();
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      quant(D, 1, PX, y.attn_norm, T, true); barrier();
      if (y.lin) {  // DeltaNet: the state is read, not written; the layer's conv input and beta/alpha are kept for commit()
        uint64_t sq = vsave.addr + (uint64_t)y.li * VMAX * (CD + 2 * NVH) * 4, sba = sq + (uint64_t)VMAX * CD * 4;
        mvb(y.qkv, 0, sq, T); mvb(y.z, 0, PQ, T); mvb(y.beta, 0, sba, T); mvb(y.alpha, 0, sba + VMAX * NVH * 4, T); barrier();
        PC c{}; c.a[0] = sq; c.a[1] = y.conv_w; c.a[2] = convst.addr + (uint64_t)y.li * CD * 3 * 4; c.a[3] = PU; c.u0 = CD; c.u1 = T; c.u2 = 1;
        dispatch("gdn_conv", (CD + 255) / 256, c); barrier();
        PC st{}; st.a[0] = PU; st.a[1] = sba; st.a[2] = y.gp; st.a[3] = PQ; st.a[4] = ssm.addr + (uint64_t)y.li * NVH * 128 * 128 * 4; st.a[5] = PATT;
        st.u0 = T; st.u2 = VMAX * NVH; st.u3 = 1; st.f0 = eps;
        dispatch("gdn_step", NVH, st); barrier();
        quant(VD, 0, PATT, 0, T, true); barrier();
        mvb(y.sout, 1, PX, T); barrier();
        quant(D, 1, PX, y.ffn_norm, T, true); barrier();
        mvb(y.gate, 2, PG, T, &y.up); barrier();
        quant(F, 0, PG, 0, T, true); barrier();
        mvb(y.down, 1, PX, T); barrier();
        continue;
      }
      mvb(y.q, 0, PQ, T); mvb(y.k, 0, PK, T); mvb(y.v, 0, PV, T); barrier();
      PC r{}; r.a[0] = PQ; r.a[1] = PK; r.a[2] = PV; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = kv.addr + (2 * y.li) * kvl; r.a[6] = kv.addr + (2 * y.li + 1) * kvl;
      r.a[8] = rope_a; r.u0 = NCELL; r.u1 = NH; r.u2 = NKV; r.u3 = (neox ? 1 : 0) | (qknorm ? 2 : 0); r.f0 = eps; r.f1 = rope_mscale;
      dispatch(multi ? "qk_rope_m" : "qk_rope", NH + 2 * NKV, r, T); barrier();
      PC a{}; a.a[0] = PQ; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = PATT; a.u0 = NCELL; a.u1 = NH; a.u2 = NKV;
      // flash-decoding over all T rows at once (each K/V row read serves every token); OURS_VATT=0: one workgroup row per token
      if (hybrid) { a.a[6] = PQ; dispatch("attn_dec", NKV * SPLITS, a, T); }  // head dim 256, gate in PQ (merge)
      else if (multi) dispatch("attn_split_m", NKV * SPLITS, a, T);
      else if (T <= 2 || (getenv("OURS_VATT") && !atoi(getenv("OURS_VATT")))) dispatch("attn_split", NKV * SPLITS, a, T);  // 2 rows: per-row split is cheaper
      else {  // the prefill kernel (one key per lane, 4 tokens x G heads per wave) with the keys split SPLITS ways
        if (!P.count("attn_vsplit")) P["attn_vsplit"] = pipe("attn_prefill", {NH / NKV, getenv("OURS_ATT32") ? 0u : 1u, SPLITS, 0, 0, 0, 0, 0, 0, kv8}, pgc());
        a.u2 = T; vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P["attn_vsplit"]); cur += (cur.empty() ? "" : "+") + std::string("attn_vsplit");
        a.a[7] = state_a; vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof a, &a); vkCmdDispatch(cb, NKV, (T + 3) / 4, SPLITS);
        a.u2 = NKV;
      }
      barrier();
      dispatch("attn_merge", NH, a, T); barrier();
      quant(NH * HD, 0, PATT, 0, T, true); barrier();
      mvb(y.o, 1, PX, T); barrier();
      quant(D, 1, PX, y.ffn_norm, T, true); barrier();
      mvb(y.gate, 2, PG, T, &y.up); barrier();
      quant(F, 0, PG, 0, T, true); barrier();
      mvb(y.down, 1, PX, T); barrier();
    }
    quant(D, 1, PX, out_norm, T, true); barrier();
    mvb(head, 0, PLOG, T); barrier();
    PC am{}; am.a[0] = PLOG; am.a[1] = vout_a; am.u0 = NV; am.u1 = 1; dispatch("argmax", 1, am, T); barrier();
    }
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(cb));
    std::swap(cb, c); qp = q0; vstage[key] = stage; stage.clear(); cur.clear();
    return vcb[key] = c;
  }
  // Runs tokens toks[0..T) at positions pos.. and returns the greedy pick after each (vout[0..T)). KV rows past what
  // the caller accepts are simply overwritten later. Afterwards state[1] = pos (the caller feeds or verifies next).
  const uint32_t* verify(const int32_t* toks, uint32_t T, uint32_t pos) {
    VkCommandBuffer c = verify_cb(T);
    std::swap(cb, scb_v);
    if (!vpool) {
      VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      VK(vkCreateCommandPool(dev, &ci, nullptr, &vpool));
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, vpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
      VK(vkAllocateCommandBuffers(dev, &ai, &cb));
    }
    VK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(cb, &bi));
    if (hybrid && pos == 0) {  // a new sequence: zero the recurrent state (set_state's barrier orders it before the pass)
      VkMemoryBarrier wb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, nullptr, 0, nullptr);
      vkCmdFillBuffer(cb, ssm.b, 0, VK_WHOLE_SIZE, 0); vkCmdFillBuffer(cb, convst.b, 0, VK_WHOLE_SIZE, 0);
    }
    set_state(&pos, 1, 1); set_state((const uint32_t*)toks, 2 + pos, T); put_slot(cb);
    VK(vkEndCommandBuffer(cb));
    VkCommandBuffer both[2] = {cb, c}; std::swap(cb, scb_v);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 2; si.pCommandBuffers = both;
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(queue));
    passed(cur_slot, -1);
    return vout;
  }
  VkCommandPool vpool = VK_NULL_HANDLE; VkCommandBuffer scb_v = VK_NULL_HANDLE, mpost = VK_NULL_HANDLE;
  // One decode step for several slots at once (each weight read once for all of them): row t = {token, position, slot}
  // (pages already reserved). Returns the greedy pick per row (vout); rows with logits[t] set also get their logits copied
  // to their slot's area (logits_now()'s).
  VkCommandBuffer multi_cb(uint32_t T, bool ex) { exact = ex; VkCommandBuffer c = verify_cb(T, true); exact = false; return c; }  // (recorded ahead)
  // ex: exact (Gemma: a greedy row is in the pass, every row rounds as its decode step)
  const uint32_t* multi(const std::vector<uint32_t>& rows, const std::vector<bool>& logits, bool ex = false) {
    const uint32_t T = rows.size() / 3; if (T < 2 || T > VMAX) die("multi: 2 to VMAX rows");
    exact = ex; VkCommandBuffer c = verify_cb(T, true); exact = false;
    pfl_init();
    if (!vpool) {
      VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      VK(vkCreateCommandPool(dev, &ci, nullptr, &vpool));
    }
    if (!scb_v || !mpost) {
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, vpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
      if (!scb_v) VK(vkAllocateCommandBuffers(dev, &ai, &scb_v));
      VK(vkAllocateCommandBuffers(dev, &ai, &mpost));
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkResetCommandBuffer(scb_v, 0)); VK(vkBeginCommandBuffer(scb_v, &bi));
    std::swap(cb, scb_v); set_state(rows.data(), XO + 1, rows.size()); put_slot(cb); std::swap(cb, scb_v);
    VK(vkEndCommandBuffer(scb_v));
    VK(vkResetCommandBuffer(mpost, 0)); VK(vkBeginCommandBuffer(mpost, &bi));
    std::vector<VkBufferCopy> cp;
    // a slot's rows are consecutive (its token, then its drafts): row r of its group to its logits row r
    for (uint32_t t = 0, r = 0; t < T; t++) {
      r = t && rows[3 * t + 2] == rows[3 * t - 1] ? r + 1 : 0;
      if (logits[t]) cp.push_back({PLOG - pf.addr + (VkDeviceSize)t * NV * 4, slot_rows(rows[3 * t + 2]) + (VkDeviceSize)r * NV * 4, (VkDeviceSize)NV * 4});
    }
    VkMemoryBarrier b1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(mpost, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b1, 0, nullptr, 0, nullptr);
    if (!cp.empty()) vkCmdCopyBuffer(mpost, pf.b, pfl.b, cp.size(), cp.data());
    VkMemoryBarrier b2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(mpost, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b2, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(mpost));
    VkCommandBuffer all[3] = {scb_v, c, mpost};
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 3; si.pCommandBuffers = all;
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(queue));
    npass++;
    for (uint32_t t = 0; t < T; t++) { const uint32_t s = rows[3 * t + 2]; const bool first = !t || rows[3 * t - 1] != s; hpass[s] = npass; if (first) { hbase[s] = t; hrow[s] = t; } else hrow[s] = -1; }
    return vout;
  }
  // ---- MTP drafting (Gemma 4 assistant) ----
  // Loads the drafter's weights into their own buffer (before pipelines()); its K/V come from the target's cache.
  void load_mtp(const char* path) {
    if (!gemma) die("--mtp: Gemma 4 targets only (the drafter reads the target's KV cache)");
    Gguf g2; g2.open(path); std::swap(g, g2);
    if (g.strs["general.architecture"] != "gemma4-assistant") die("--mtp: not a gemma4-assistant GGUF");
    auto key = [&](const char* k) { return std::string("gemma4-assistant.") + k; };
    mt.D = g.getn(key("embedding_length")); mt.NH = g.getn(key("attention.head_count")); mt.NKV = g.getn(key("attention.head_count_kv")); mt.F = g.getn(key("feed_forward_length"));
    const uint32_t nl = g.getn(key("block_count")); const auto pat = g.arr[key("attention.sliding_window_pattern")];
    if (g.getn(key("embedding_length_out")) != D || g.get("token_embd.weight").ne[1] != NV || g.getn(key("attention.key_length")) != HD ||
        g.getn(key("attention.key_length_swa")) != HDS || mt.NKV != NKV || mt.NH % mt.NKV || mt.NH / mt.NKV > 8 || pat.size() != nl ||
        g.getn(key("attention.sliding_window")) != SWA || mt.D % 256 || mt.F % 256)
      die("--mtp: the drafter does not match the target model");
    if (NL < 2 || !L[NL - 2].swa || L[NL - 1].swa) die("--mtp: the target's last two layers must be sliding-window, then full");
    // RoPE as the target's: full layers base^(-2i/HD) / the drafter's rope_freqs, SWA layers base_swa^(-2i/HDS)
    const float base = g.getn(key("rope.freq_base"), 1e6), bs = g.getn(key("rope.freq_base_swa"), 1e4);
    const float* fr = g.has("rope_freqs.weight") ? (const float*)g.ptr(g.get("rope_freqs.weight")) : nullptr;
    std::vector<float> rf(HD / 2), rs(HDS / 2);
    for (uint32_t i = 0; i < HD / 2; i++) rf[i] = powf(base, -2.0f * i / HD) / (fr ? fr[i] : 1.0f);
    for (uint32_t i = 0; i < HDS / 2; i++) rs[i] = powf(bs, -2.0f * i / HDS);
    Buf w0 = weights; const size_t u0 = used, s0 = sused;
    auto build = [&] {  // pass 1 (weights.map == nullptr) counts bytes, pass 2 writes (as build())
      used = 0; sused = 0; mt.L.assign(nl, MtL{});
      mt.head = mat("token_embd.weight", mt.D, NV); mt.out_norm = f32("output_norm.weight", mt.D);
      mt.pre = mat("nextn.pre_projection.weight", 2 * D, mt.D); mt.post = mat("nextn.post_projection.weight", mt.D, D);
      mt.rope_a = floats(rf); mt.rope_s = floats(rs);
      for (uint32_t l = 0; l < nl; l++) {
        std::string b = "blk." + std::to_string(l) + "."; MtL& y = mt.L[l];
        y.swa = pat[l] != 0; y.hd = y.swa ? HDS : HD;
        y.q = mat(b + "attn_q.weight", mt.D, mt.NH * y.hd); y.o = mat(b + "attn_output.weight", mt.NH * y.hd, mt.D); y.q_norm = f32(b + "attn_q_norm.weight", y.hd);
        y.gate = mat(b + "ffn_gate.weight", mt.D, mt.F); y.up = mat(b + "ffn_up.weight", mt.D, mt.F); y.down = mat(b + "ffn_down.weight", mt.F, mt.D);
        y.attn_norm = f32(b + "attn_norm.weight", mt.D); y.post_attn = f32(b + "post_attention_norm.weight", mt.D);
        y.ffn_norm = f32(b + "ffn_norm.weight", mt.D); y.post_ffn = f32(b + "post_ffw_norm.weight", mt.D);
        y.oscale = g.has(b + "layer_output_scale.weight") ? f32s(b + "layer_output_scale.weight") : 1.0f;
      }
    };
    weights.map = nullptr; weights.addr = 0; build();
    mt.w = alloc(used, BAR); weights = mt.w; build();
    weights = w0; used = u0; sused = s0;
    munmap(g.map, g.size); std::swap(g, g2);
    size_t n = 0; auto sz = [&](size_t f) { size_t o = n; n += (f * 4 + 255) / 256 * 256; return o; };
    const size_t oH = sz((size_t)VMAX * D), oXH = sz(2 * D), oX = sz(mt.D), oQ = sz(mt.NH * HD), oA = sz(mt.NH * HD), oT = sz(mt.D), oG = sz(mt.F), oU = sz(mt.F), oL = sz(NV);
    mt.act = alloc(n, DEV); const uint64_t b = mt.act.addr;
    PHN = b + oH; mt.XH = b + oXH; mt.X = b + oX; mt.Q = b + oQ; mt.ATT = b + oA; mt.T = b + oT; mt.G = b + oG; mt.U = b + oU; mt.LOG = b + oL;
    mt.tok = alloc(256, BAR); mt.on = true;
    fprintf(stderr, "MTP drafter: %u layers, d %u, heads %u/%u, ffn %u, %.1f MiB\n", nl, mt.D, mt.NH, mt.NKV, mt.F, mt.w.size / 1048576.0);
  }
  // k draft steps as one pre-recorded pass. Step i: x = [embedding(tok[i]) * sqrt(D), h] -> pre-projection -> layers (query
  // at the draft position, keys before it) -> final norm -> tok[i + 1] = argmax(head), h = post-projection (the next step's).
  VkCommandBuffer mtp_cb(uint32_t k) {
    if (mt.cbs.count(k)) return mt.cbs[k];
    pf_init();
    VkCommandBuffer c; VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK(vkAllocateCommandBuffers(dev, &ai, &c));
    std::swap(cb, c); VkQueryPool q0 = qp; qp = VK_NULL_HANDLE; stage.clear(); cur.clear();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    VK(vkBeginCommandBuffer(cb, &bi));
    barrier();
    auto nadd = [&](uint64_t p, uint64_t w, float scale) { PC n{}; n.a[0] = mt.X; n.a[1] = p; n.a[2] = w; n.f0 = eps; n.f1 = scale; dispatch("mnorm_add", 1, n); };
    for (uint32_t i = 0; i < k; i++) {
      PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = mt.XH; e.a[4] = mt.tok.addr + 4 * i; e.u0 = 2; e.f1 = sqrtf((float)D);
      dispatch("embed", 1, e); barrier();
      quant(2 * D, 0, mt.XH, 0, 1, true); barrier();
      mvb(mt.pre, 0, mt.X, 1); barrier();
      for (const MtL& y : mt.L) {
        const Layer& src = L[y.swa ? NL - 2 : NL - 1]; const std::string h = y.swa ? "s" : "f";
        quant(mt.D, 1, mt.X, y.attn_norm, 1, true); barrier();
        mvb(y.q, 0, mt.Q, 1); barrier();
        PC r{}; r.a[0] = mt.Q; r.a[3] = y.q_norm; r.a[5] = src.kk; r.a[6] = src.vv; r.a[8] = y.swa ? mt.rope_s : mt.rope_a;
        r.u0 = NCELL; r.u1 = mt.NH; r.u2 = mt.NKV; r.u3 = 1 | 2; r.f0 = eps; r.f1 = 1.0f;
        dispatch("qk_rope_" + h, mt.NH, r, 1); barrier();  // queries only
        PC a{}; a.a[0] = mt.Q; a.a[1] = src.kk; a.a[2] = src.vv; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = mt.ATT; a.u0 = NCELL; a.u1 = mt.NH; a.u2 = mt.NKV;
        dispatch("mattn_g_" + h, mt.NKV * SPLITS, a, 1); barrier();
        dispatch("attn_merge_" + h, mt.NH, a, 1); barrier();
        quant(mt.NH * y.hd, 0, mt.ATT, 0, 1, true); barrier();
        mvb(y.o, 0, mt.T, 1); barrier();
        nadd(mt.T, y.post_attn, 0); barrier();
        quant(mt.D, 1, mt.X, y.ffn_norm, 1, true); barrier();
        mvb(y.gate, 0, mt.G, 1); mvb(y.up, 0, mt.U, 1); barrier();
        quant(mt.F, 3, mt.G, mt.U, 1, true); barrier();  // gelu(gate) * up
        mvb(y.down, 0, mt.T, 1); barrier();
        nadd(mt.T, y.post_ffn, y.oscale); barrier();  // x = (x + RMSNorm(ffn) * w) * layer scale
      }
      quant(mt.D, 1, mt.X, mt.out_norm, 1, true); barrier();
      mvb(mt.head, 0, mt.LOG, 1); mvb(mt.post, 0, mt.XH + (uint64_t)D * 4, 1); barrier();
      PC am{}; am.a[0] = mt.LOG; am.a[1] = mt.tok.addr + 4 * (i + 1); am.u0 = NV; am.u1 = 1; dispatch("argmax", 1, am, 1); barrier();
    }
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(cb));
    std::swap(cb, c); qp = q0; stage.clear(); cur.clear();
    return mt.cbs[k] = c;
  }
  // k draft tokens after tok (at position pos; the target's KV holds positions < pos), from the hidden row `row` of the
  // target's last pass (PHN). The target's state words: pos only (every pass sets its own).
  void draft_mtp(int32_t tok, uint32_t pos, uint32_t row, uint32_t k, std::vector<int32_t>& out) {
    VkCommandBuffer c = mtp_cb(k);
    if (!mt.setup) {
      VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      VkCommandPool mp; VK(vkCreateCommandPool(dev, &ci, nullptr, &mp));
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, mp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
      VK(vkAllocateCommandBuffers(dev, &ai, &mt.setup));
    }
    VkCommandBuffer sc = mt.setup;
    VK(vkResetCommandBuffer(sc, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(sc, &bi));
    VkMemoryBarrier wb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(sc, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &wb, 0, nullptr, 0, nullptr);
    vkCmdUpdateBuffer(sc, host.b, state_a - host.addr + 4, 4, &pos); put_slot(sc, false);
    vkCmdUpdateBuffer(sc, mt.tok.b, 0, 4, &tok);
    VkBufferCopy bc{PHN - mt.act.addr + (VkDeviceSize)row * D * 4, mt.XH - mt.act.addr + (VkDeviceSize)D * 4, (VkDeviceSize)D * 4};
    vkCmdCopyBuffer(sc, mt.act.b, mt.act.b, 1, &bc);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(sc, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(sc));
    VkCommandBuffer both[2] = {sc, c};
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 2; si.pCommandBuffers = both;
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(queue));
    const uint32_t* t = (const uint32_t*)mt.tok.map; out.assign(t + 1, t + 1 + k);
  }
  const float* slot_logits(uint32_t s) const { return (const float*)(pfl.map + slot_rows(s)); }
  // Qwen3.5 after a verify pass: replay the first n rows (the accepted tokens) of every DeltaNet layer into its state,
  // from the inputs the pass kept. Other models: nothing to do (rejected KV rows are simply overwritten later).
  Buf vsave{}; std::map<uint32_t, VkCommandBuffer> ccb;
  void commit(uint32_t n) {
    if (!hybrid || !n) return;
    if (!ccb.count(n)) {
      VkCommandBuffer c; VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
      VK(vkAllocateCommandBuffers(dev, &ai, &c));
      std::swap(cb, c); VkQueryPool q0 = qp; qp = VK_NULL_HANDLE;
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      VK(vkBeginCommandBuffer(cb, &bi));
      barrier();
      for (const Layer& y : L) if (y.lin) {
        uint64_t sq = vsave.addr + (uint64_t)y.li * VMAX * (CD + 2 * NVH) * 4, sba = sq + (uint64_t)VMAX * CD * 4;
        PC cv{}; cv.a[0] = sq; cv.a[1] = y.conv_w; cv.a[2] = convst.addr + (uint64_t)y.li * CD * 3 * 4; cv.a[3] = PU; cv.u0 = CD; cv.u1 = n;
        dispatch("gdn_conv", (CD + 255) / 256, cv); barrier();
        PC st{}; st.a[0] = PU; st.a[1] = sba; st.a[2] = y.gp; st.a[3] = PQ; st.a[4] = ssm.addr + (uint64_t)y.li * NVH * 128 * 128 * 4; st.a[5] = PATT;
        st.u0 = n; st.u2 = VMAX * NVH; st.f0 = eps;  // (outputs land in scratch: only the state matters here)
        dispatch("gdn_step", NVH, st); barrier();
      }
      VK(vkEndCommandBuffer(cb));
      std::swap(cb, c); qp = q0; stage.clear(); cur.clear();
      ccb[n] = c;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &ccb[n];
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(queue));
  }
  // Logits into cached RAM, each slot its own VMAX rows (sampling): the last decode step or prefill (last row) ...
  void pfl_init() { if (!pfl.size) pfl = alloc((size_t)std::max(LOGROWS, NSLOT * VMAX) * NV * 4, SYS); }
  VkDeviceSize slot_rows(uint32_t s) const { return (VkDeviceSize)s * VMAX * NV * 4; }
  const float* logits_now() {
    pfl_init();
    pf_run([&] { to_transfer(); VkBufferCopy bc{logits_a - host.addr, slot_rows(cur_slot), (VkDeviceSize)NV * 4}; vkCmdCopyBuffer(cb, host.b, pfl.b, 1, &bc); });
    return (const float*)(pfl.map + slot_rows(cur_slot));
  }
  // ... or the last verify pass ([T][NV]; also check / kld).
  const float* verify_logits(uint32_t T) {
    pfl_init();
    pf_run([&] {
      to_transfer(); VkBufferCopy bc{PLOG - pf.addr, slot_rows(cur_slot), (VkDeviceSize)T * NV * 4}; vkCmdCopyBuffer(cb, pf.b, pfl.b, 1, &bc);
    });
    return (const float*)(pfl.map + slot_rows(cur_slot));
  }
};

static void init_vulkan() {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
  VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
  std::vector<VkPhysicalDevice> pds(nd); vkEnumeratePhysicalDevices(inst, &nd, pds.data());
  for (auto d : pds) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p); if (strstr(p.deviceName, "RX 6400")) phys = d; }
  if (!phys) die("RX 6400 not found");
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
  uint32_t fam = 0; while (!(qf[fam].queueFlags & VK_QUEUE_COMPUTE_BIT)) fam++;
  float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, fam, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.subgroupSizeControl = VK_TRUE; f13.computeFullSubgroups = VK_TRUE; f13.shaderIntegerDotProduct = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.shaderFloat16 = VK_TRUE; f12.bufferDeviceAddress = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt64 = VK_TRUE;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  VK(vkCreateDevice(phys, &dci, nullptr, &dev)); vkGetDeviceQueue(dev, fam, 0, &queue);
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC)};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
  VK(vkCreatePipelineLayout(dev, &pli, nullptr, &playout));
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Sampling (temperature > 0): temperature, then top-k, then top-p, on the CPU from a row of logits.
// llama.cpp's order: top-k, then top-p and min-p on the temperature-1 distribution, then the temperature on what is left.
struct Sampler {
  float temp = 0, top_p = 1, min_p = 0; uint32_t top_k = 0; std::mt19937_64 rng;
  std::vector<std::pair<double, int32_t>> cand;  // (probability, token) of the kept set, highest first
  Sampler(float t, float p, uint32_t k, uint64_t seed, float mp = 0) : temp(t), top_p(p), min_p(mp), top_k(k), rng(seed) {}
  void dist(const float* lo, uint32_t nv) {
    cand.clear(); float mx = -1e30f;
    for (uint32_t v = 0; v < nv; v++) mx = std::max(mx, lo[v]);
    const float cut = 30.0f * std::max(1.0f, temp);  // the rest is < e^-30 of the top token, before and after the temperature
    for (uint32_t v = 0; v < nv; v++) if (lo[v] > mx - cut) cand.push_back({lo[v] - mx, (int32_t)v});
    uint32_t k = top_k ? std::min<uint32_t>(top_k, cand.size()) : cand.size();
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), [](auto& a, auto& b) { return a.first > b.first; }); cand.resize(k);
    if (top_p < 1) {
      double z = 0; for (auto& c : cand) z += exp(c.first);
      double acc = 0; size_t keep = cand.size();
      for (size_t i = 0; i < cand.size(); i++) { acc += exp(cand[i].first) / z; if (acc >= top_p) { keep = i + 1; break; } }
      cand.resize(keep);
    }
    if (min_p > 0) { const double lm = log(min_p); size_t keep = 1; while (keep < cand.size() && cand[keep].first >= lm) keep++; cand.resize(keep); }
    double z = 0; for (auto& c : cand) z += c.first = exp(c.first / temp);
    for (auto& c : cand) c.first /= z;
  }
  double uni() { return std::uniform_real_distribution<double>(0, 1)(rng); }
  double prob(int32_t x) const { for (auto& c : cand) if (c.second == x) return c.first; return 0; }
  int32_t draw(int32_t excl = -1) {  // from the kept set, excluding excl (renormalized)
    double z = 0; for (auto& c : cand) if (c.second != excl) z += c.first;
    double r = uni() * z, a = 0; int32_t last = cand[0].second;
    for (auto& c : cand) if (c.second != excl) { a += c.first; last = c.second; if (r <= a) return c.second; }
    return last;
  }
};


// GPU access for generations. Direct (the tools): every call runs at once. Threaded (the server, up to NSLOT generations
// at once): one worker thread owns the GPU. It runs exclusive jobs (prefill micro-batches, verify passes) one at a time,
// and merges the plain decode steps of all generating slots into one multi-slot pass (each weight read once for all).
// A sequence's cache parked in host RAM (server --cache-ram): its tokens and KV pages (+ Qwen3.5 recurrent state)
struct Parked { std::vector<int32_t> h; uint32_t kvn = 0; std::vector<uint8_t> kv; uint64_t last = 0; size_t bytes() const { return kv.size(); } };
struct Sched {
  Engine& e; bool threaded = false;
  std::mutex m; std::condition_variable cv;
  struct Job { uint32_t slot; const std::function<void()>* f; bool done = false; };
  // A slot's rows of a pass: its token at pos, then its drafts (n - 1) at pos + 1 ..; outs (n > 1): each row's greedy pick
  struct Row { uint32_t slot; const int32_t* toks; uint32_t n, pos; bool logits; uint32_t* outs = nullptr; int32_t out = -1; bool done = false; };
  std::deque<Job*> jobs; std::vector<Row*> rows;
  std::vector<char> busy, dec; std::vector<double> lastuse; uint32_t nbusy = 0, ndec = 0;  // dec: in its decode loop
  std::vector<uint64_t> ticket; uint64_t tickets = 0;  // arrival order of the slots' generations: their jobs run oldest first
  std::function<void(uint32_t)> drop;  // forget slot s's cached history (its pages are being taken)
  std::function<uint32_t(uint32_t, const std::vector<int32_t>&)> cached;  // tokens of a prompt that slot s has cached
  // Host-RAM cache (llama-server --cache-ram): sequences whose pages are taken or whose slot is reused go to host memory
  // (oldest dropped past park_cap bytes); a prompt that matches one better than any slot's cache gets it back.
  size_t park_cap = 0, park_used = 0; uint64_t park_tick = 0; std::list<Parked> parked;
  std::function<bool(uint32_t, Parked&)> park;  // GPU thread: slot s's cache -> p (false: nothing worth keeping)
  void park_put_locked(Parked&& p) {
    if (p.bytes() > park_cap) return;
    p.last = ++park_tick; park_used += p.bytes(); parked.push_back(std::move(p));
    while (park_used > park_cap) { auto it = std::min_element(parked.begin(), parked.end(), [](auto& a, auto& b) { return a.last < b.last; }); park_used -= it->bytes(); parked.erase(it); }
  }
  void park_put(Parked&& p) { std::lock_guard<std::mutex> lk(m); park_put_locked(std::move(p)); }
  // The parked sequence with the longest usable prefix of a prompt, if longer than `than` (taken out of the cache).
  bool park_take(const std::function<uint32_t(const Parked&)>& usable, uint32_t than, Parked& out) {
    std::lock_guard<std::mutex> lk(m); auto best = parked.end(); uint32_t bl = than;
    for (auto it = parked.begin(); it != parked.end(); ++it) { const uint32_t c = usable(*it); if (c > bl) { bl = c; best = it; } }
    if (best == parked.end()) return false;
    park_used -= best->bytes(); out = std::move(*best); parked.erase(best); return true;
  }
  explicit Sched(Engine& en) : e(en), busy(en.NSLOT, 0), dec(en.NSLOT, 0), lastuse(en.NSLOT, 0), ticket(en.NSLOT, 0) {}

  void start() { threaded = true; std::thread([this] { worker(); }).detach(); }
  // Runs f with the GPU to itself, as slot s.
  // poll: called on the caller's thread about 10 times a second while the job waits or runs (live progress to a client;
  // the GPU thread never writes to a socket)
  // keep: a short job of a decoding slot before its next step (its drafts): the next batched pass waits for it
  void excl(uint32_t s, const std::function<void()>& f, const std::function<void()>* poll = nullptr, bool keep = false) {
    if (!threaded) { e.cur_slot = s; f(); return; }
    Job j{s, &f}; std::unique_lock<std::mutex> lk(m);
    if (dec[s] && !keep) ndec--;  // the batched steps don't wait for this slot meanwhile
    jobs.push_back(&j); cv.notify_all();
    if (poll) while (!cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return j.done; })) { lk.unlock(); (*poll)(); lk.lock(); }
    else cv.wait(lk, [&] { return j.done; });
    if (dec[s] && !keep) ndec++;
  }
  // Pages for positions < npos of slot s; when the pool is short, those of idle slots (least recently used first) are
  // taken. GPU thread only. false: no room (past the context, or the pool is held by running generations).
  bool reserve(uint32_t s, uint32_t npos) {
    if ((npos + Engine::PAGE - 1) / Engine::PAGE > e.NPMAX) return false;
    while (!e.reserve(s, npos)) {
      std::lock_guard<std::mutex> lk(m); int v = -1;
      for (uint32_t i = 0; i < e.NSLOT; i++) if (i != s && !busy[i] && !e.spg[i].empty() && (v < 0 || lastuse[i] < lastuse[v])) v = i;
      if (v < 0) return false;
      if (park_cap && park) { Parked p; if (park(v, p)) park_put_locked(std::move(p)); }
      if (drop) drop(v);
      e.release(v, 0);
    }
    return true;
  }
  // One decode step of slot s: token tok at position pos. Returns the greedy pick, or with logits 0 and the logits at
  // e.slot_logits(s); -1: no KV room left.
  int32_t step(uint32_t s, int32_t tok, uint32_t pos, bool logits) { return group(s, &tok, 1, pos, logits, nullptr); }
  // n rows of slot s in the next shared pass (its token + drafts: a verify within the batch). Picks to outs, logits (if
  // asked) at e.slot_logits(s) + r rows. 0 (n == 1: the pick), -1: no KV room.
  int32_t group(uint32_t s, const int32_t* toks, uint32_t n, uint32_t pos, bool logits, uint32_t* outs) {
    Row r{s, toks, n, pos, logits, outs};
    if (!threaded) { std::vector<Row*> b{&r}; run(b); return r.out; }
    std::unique_lock<std::mutex> lk(m);
    rows.push_back(&r); cv.notify_all();
    cv.wait(lk, [&] { return r.done; });
    return r.out;
  }
  // Time of a shared pass of T rows (measured as passes run; calibrate_multi() first), and the other decoding slots.
  double mpc[Engine::VMAX + 1] = {0};
  double pass_cost(uint32_t T) { std::lock_guard<std::mutex> lk(m); return mpc[std::min(T, Engine::VMAX)]; }
  uint32_t others(uint32_t s) { std::lock_guard<std::mutex> lk(m); uint32_t o = 0; for (uint32_t i = 0; i < e.NSLOT; i++) o += i != s && dec[i]; return o; }
  void calibrate_multi(uint32_t tmax) {  // before start(): one pass per row count (rows spread over the slots, positions 0..)
    for (uint32_t s = 0; s < e.NSLOT; s++) if (!e.reserve(s, Engine::VMAX + 1)) die("KV pool too small");
    e.cur_slot = 0; e.feed(0, 0); double t0 = now(); e.feed(0, 0); mpc[1] = now() - t0;
    for (uint32_t T = 2; T <= tmax; T++) {
      std::vector<uint32_t> rt; for (uint32_t t = 0; t < T; t++) rt.insert(rt.end(), {0u, t / e.NSLOT, t % e.NSLOT});
      std::vector<bool> lg(T, false); for (int x = 1; x >= 0; x--) e.multi(rt, lg, x); t0 = now(); e.multi(rt, lg); mpc[T] = now() - t0;
    }
    for (uint32_t s = 0; s < e.NSLOT; s++) e.release(s, 0);
  }
  // A new generation: waits for an idle slot; takes the one with the longest cached prefix of the prompt, else the one
  // used longest ago.
  uint32_t acquire(const std::vector<int32_t>& prompt) {
    std::unique_lock<std::mutex> lk(m);
    cv.wait(lk, [&] { return nbusy < e.NSLOT; });
    int best = -1; uint32_t bl = 0;
    for (uint32_t i = 0; i < e.NSLOT; i++) if (!busy[i]) {
      uint32_t c = cached ? cached(i, prompt) : 0;
      if (best < 0 || c > bl || (c == bl && lastuse[i] < lastuse[best])) { best = i; bl = c; }
    }
    busy[best] = 1; nbusy++; ticket[best] = ++tickets;
    return best;
  }
  void release(uint32_t s) {
    std::lock_guard<std::mutex> lk(m);
    if (dec[s]) { dec[s] = 0; ndec--; }
    busy[s] = 0; nbusy--; lastuse[s] = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); cv.notify_all();
  }
  void decoding(uint32_t s, bool on) { std::lock_guard<std::mutex> lk(m); if (dec[s] != on) { dec[s] = on; if (on) ndec++; else ndec--; } cv.notify_all(); }
  bool solo() { std::lock_guard<std::mutex> lk(m); return nbusy <= 1; }
  bool others_decoding(uint32_t s) { std::lock_guard<std::mutex> lk(m); for (uint32_t i = 0; i < e.NSLOT; i++) if (i != s && dec[i]) return true; return false; }
  // From inside a job (GPU thread): decode steps of the generating slots for about `share` seconds (at least one), so a
  // long job does not stall them. The caller's slot must be set again after (e.cur_slot).
  // Also runs queued jobs of decoding slots (their short draft / commit passes).
  void yield(double share) {
    if (!threaded) return;
    std::unique_lock<std::mutex> lk(m);
    auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(std::max(share, 0.02));
    for (;;) {
      run_dec_jobs(lk);
      if (!ndec) break;
      if (!cv.wait_until(lk, end, [&] { return !rows.empty() || !ndec || dec_job(); })) break;  // (waiting frees m)
      if (!rows.empty()) steps_now(lk);
    }
  }
  // Waits until some generation ends (its pages may be free then).
  void wait_release() { std::unique_lock<std::mutex> lk(m); uint32_t n0 = nbusy; cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return nbusy < n0; }); }

 private:
  bool dec_job() { for (Job* j : jobs) if (dec[j->slot]) return true; return false; }
  void run_dec_jobs(std::unique_lock<std::mutex>& lk) {  // GPU thread, m held
    for (;;) {
      auto it = std::find_if(jobs.begin(), jobs.end(), [&](Job* j) { return dec[j->slot]; });
      if (it == jobs.end()) return;
      Job* j = *it; jobs.erase(it);
      lk.unlock(); e.cur_slot = j->slot; (*j->f)(); lk.lock();
      j->done = true; cv.notify_all();
    }
  }
  void worker() {
    std::unique_lock<std::mutex> lk(m);
    for (;;) {
      cv.wait(lk, [&] { return !jobs.empty() || !rows.empty(); });
      steps_now(lk);
      if (!jobs.empty()) {
        // the oldest generation's job first: prompts are taken one after another (first tokens come in arrival order)
        auto it = std::min_element(jobs.begin(), jobs.end(), [&](Job* a, Job* b) { return ticket[a->slot] < ticket[b->slot]; });
        Job* j = *it; jobs.erase(it);
        lk.unlock(); e.cur_slot = j->slot; (*j->f)(); lk.lock();
        j->done = true; cv.notify_all();
      }
    }
  }
  void steps_now(std::unique_lock<std::mutex>& lk) {  // GPU thread, m held: the pending decode steps as one pass
    // the other generating slots' next steps are usually a moment away: wait (briefly) so they share the pass; their short
    // jobs (MTP drafts) run meanwhile
    auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(3);
    while (!rows.empty() && rows.size() < ndec) {
      if (dec_job()) { run_dec_jobs(lk); until = std::chrono::steady_clock::now() + std::chrono::milliseconds(3); }  // (their rows follow)
      if (rows.size() >= ndec || !cv.wait_until(lk, until, [&] { return rows.size() >= ndec || dec_job(); })) break;
    }
    if (rows.empty()) return;
    std::vector<Row*> b; b.swap(rows);
    lk.unlock(); run(b); lk.lock();
    for (Row* r : b) r->done = true;
    cv.notify_all();
  }
  // GPU thread: one row alone takes the decode path, one slot's rows a verify pass, several slots' rows multi passes (each at
  // most VMAX rows; with a greedy generation in it, exact: Gemma rows round as their decode steps)
  void run(std::vector<Row*>& b) {
    std::vector<Row*> ok;
    for (Row* r : b) { if (reserve(r->slot, r->pos + r->n)) ok.push_back(r); else r->out = -1; }
    for (size_t i = 0; i < ok.size();) {
      size_t j = i; uint32_t T = 0; while (j < ok.size() && T + ok[j]->n <= Engine::VMAX) T += ok[j++]->n;
      if (j == i) j = i + 1;
      if (j == i + 1) one(ok[i]);
      else {
        std::vector<uint32_t> t; std::vector<bool> lg; bool ex = false;
        for (size_t k = i; k < j; k++) { ex |= !ok[k]->logits; for (uint32_t r = 0; r < ok[k]->n; r++) { t.insert(t.end(), {(uint32_t)ok[k]->toks[r], ok[k]->pos + r, ok[k]->slot}); lg.push_back(ok[k]->logits); } }
        const double t0 = now(); const uint32_t* o = e.multi(t, lg, ex); const double dt = now() - t0;
        { std::lock_guard<std::mutex> lk(m); mpc[T] = mpc[T] ? mpc[T] + 0.1 * (dt - mpc[T]) : dt; }
        for (size_t k = i, q = 0; k < j; q += ok[k]->n, k++) {
          Row* r = ok[k]; if (r->outs) std::copy(o + q, o + q + r->n, r->outs);
          r->out = r->n > 1 || r->logits ? 0 : (int32_t)o[q];
        }
      }
      i = j;
    }
  }
  void one(Row* r) {  // GPU thread: one slot's rows alone
    e.cur_slot = r->slot;
    if (r->n == 1) { e.feed(r->toks[0], r->pos); if (r->logits) { e.logits_now(); r->out = 0; } else r->out = e.state[0]; if (r->outs) r->outs[0] = e.state[0]; return; }
    e.exact = !r->logits; const uint32_t* o = e.verify(r->toks, r->n, r->pos); e.exact = false;
    std::copy(o, o + r->n, r->outs); r->out = 0;
    if (r->logits) e.verify_logits(r->n);  // (into the slot's rows: e.slot_logits)
  }
};

// Greedy generation with speculative decoding (Step 4). spec 0: plain; 1: n-gram prompt lookup; 2: draft model;
// 3: n-gram when it matches, else draft model. Keeps the token history between calls, so a new prompt that shares a
// prefix with the last conversation only prefills the new part (prompt cache). OURS_DRAFT = max draft tokens (default 7).
// An image in a prompt: positions pos .. pos+n-1 take these input embedding rows ([n][D], the vision encoder's output);
// the prompt holds negative ids there (from the image's hash, so the prompt cache sees the same image as the same tokens).
struct Media { uint32_t pos = 0, n = 0; std::vector<float> emb; };
struct Generator {
  Engine& e; Engine* dm = nullptr; uint32_t spec, kmax, nmin, nmax = 4;
  std::vector<int32_t> h;  // tokens; KV of positions < kvn is valid (h[kvn] is the next token to run, if any)
  uint32_t kvn = 0, dpos = 0;  // dpos: draft model's valid KV positions
  bool lazy_draft = false;
  double alpha[8] = {0, 0.6, 0.4, 0.5, 0.6, 0.6, 0.6, 0.6}, cost[Engine::VMAX + 1] = {0}, dcost = 0, mcost = 0;  // src 5: MTP drafter
  double xcost[Engine::VMAX + 1] = {0};  // greedy (Gemma): verify passes in the engine's exact mode (they round as decode steps)
  uint32_t mmax = getenv("OURS_MTP_N") ? atoi(getenv("OURS_MTP_N")) : 4;  // MTP draft tokens at most (all drafted at one position)
  struct Stats { uint32_t made = 0, steps = 0, vsteps = 0, drafted = 0, accepted = 0, cached = 0; double prefill_s = 0, decode_s = 0; bool oom = false; };
  Sched* S; std::unique_ptr<Sched> own; uint32_t slot = 0;
  // Live view of the running generation (server: timings on every chunk, prompt progress). live / pt0 / dt0 are written
  // and read on the request's thread; pdone (positions read so far) by the GPU thread too.
  Stats live; double pt0 = 0, dt0 = 0; std::atomic<uint32_t> pdone{0};  // GPU access (server: shared by the slots' generators); this one's slot

  Generator(Engine& en, uint32_t sp, const char* draft_model, Sched* sch = nullptr, uint32_t sl = 0) : e(en), spec(sp), S(sch), slot(sl) {
    if (!S) { own.reset(new Sched(e)); S = own.get(); }
    if (e.hybrid && spec >= 2) { fprintf(stderr, "note: no draft model for Qwen3.5 yet: n-gram drafts only\n"); spec = 1; }
    kmax = std::min<uint32_t>(getenv("OURS_DRAFT") ? atoi(getenv("OURS_DRAFT")) : 7, Engine::VMAX - 1);  // > 8 tokens cost two weight passes on this card
    nmin = getenv("OURS_NGRAM_MIN") ? atoi(getenv("OURS_NGRAM_MIN")) : 2;
    if (spec >= 2) {
      if (!draft_model) die("spec 2/3 need a draft model (OURS_DRAFT_MODEL)");
      dm = new Engine; dm->tuneDir = e.tuneDir; dm->load(draft_model, e.maxctx); dm->pipelines(); dm->record();
      if (dm->hybrid) die("a Qwen3.5 draft model is not supported yet (its recurrent state cannot roll back)");
      if (dm->NV != e.NV) fprintf(stderr, "note: draft vocab %u, target %u\n", dm->NV, e.NV);
    }
  }
  // Draft = the tokens that followed the most recent earlier occurrence of the longest matching suffix (n = nmax..nmin).
  int lookup(std::vector<int32_t>& d, uint32_t k) {
    d.clear();
    for (int n = nmax; n >= (int)nmin; n--) {
      if (h.size() < (size_t)n + 1) continue;
      const int32_t* suf = &h[h.size() - n];
      for (int i = (int)h.size() - n - 1; i >= 0; i--)
        if (std::equal(suf, suf + n, &h[i])) {
          size_t st = i + n; d.assign(h.begin() + st, h.begin() + std::min(h.size(), st + k));
          for (size_t j = 0; j < d.size(); j++) if (d[j] < 0) { d.resize(j); break; }  // image rows are not tokens
          return d.empty() ? 0 : n;
        }
    }
    return 0;
  }
  // Adaptive draft length: alpha[src] = running chance that a draft token is accepted given the ones before it were
  // (src 2..4: n-gram match length, 1: draft model); cost[T] = running wall time of a verify pass over T tokens,
  // dcost = per draft-model token. Pick the length with the best expected tokens per second (0 = plain decode step).
  // vc: the verify pass costs (cost, xcost for greedy, or a shared pass's); vc[1] (if set): the plain step's cost there
  uint32_t pick(int src, uint32_t avail, double per, double* rate = nullptr, const double* vc = nullptr) {
    if (!vc) vc = cost;
    const double c1 = vc[1] ? vc[1] : cost[1];
    if (rate) *rate = c1 ? 1.0 / c1 : 0;
    if (!c1) return std::min(avail, 1u);
    uint32_t best = 0; double bestr = 1.0 / c1, ex = 0, a = 1;
    for (uint32_t k = 1; k <= avail; k++) {
      a *= alpha[src]; ex += a;
      double c = (vc[k + 1] ? vc[k + 1] : c1 * (1 + 0.15 * k)) + per * k;
      if ((1 + ex) / c > bestr) { bestr = (1 + ex) / c; best = k; }
    }
    if (rate) *rate = bestr;
    return best;
  }
  static void ema(double& v, double x, double w) { v = v ? v + w * (x - v) : x; }
  // Draft model: catch up on h[dpos..pos] (accepted tokens it has not seen, then the current token), then k greedy tokens.
  void draft(std::vector<int32_t>& d, uint32_t pos, uint32_t k) {
    double t0 = now(); uint32_t m = pos + 1 - dpos; int32_t d1;
    if (m == 1) { dm->feed(h[pos], pos); d1 = dm->state[0]; }
    else if (m <= Engine::VMAX) d1 = dm->verify(&h[dpos], m, dpos)[m - 1];
    else { dm->prefill(&h[dpos], m, dpos); d1 = dm->state[0]; }
    d.assign(1, d1);
    if (k > 1) { dm->feed(d1, pos + 1); if (k > 2) dm->steps(k - 2); for (uint32_t i = 2; i <= k; i++) d.push_back(dm->state[2 + pos + i]); }
    dpos = pos + k;  // it has now seen h[..pos] and d1..d(k-1)
    if (m <= Engine::VMAX) ema(dcost, (now() - t0) / k, 0.2);  // a long catch-up is a one-off, not a per-token cost
  }
  // One pass per draft length before the first generation (KV rows written past the history are rewritten before use).
  void calibrate(int32_t tok, uint32_t pos, int reps = 2) {
    std::vector<int32_t> cal(Engine::VMAX, tok);
    for (int r = 0; r < reps; r++) {
      double t1 = now(); e.feed(tok, pos); cost[1] = now() - t1;
      for (uint32_t T = 2; T <= kmax + 1; T++) { t1 = now(); e.verify(cal.data(), T, pos); cost[T] = now() - t1; }
      if (e.gemma) { e.exact = true; for (uint32_t T = 2; T <= kmax + 1; T++) { t1 = now(); e.verify(cal.data(), T, pos); xcost[T] = now() - t1; } e.exact = false; }
      if (dm) { t1 = now(); dm->feed(tok, pos); dm->steps(3); dcost = (now() - t1) / 4; }
      if (e.mt.on) { std::vector<int32_t> dd; e.feed(tok, pos); t1 = now(); e.draft_mtp(tok, pos + 1, 0, 2, dd); mcost = (now() - t1) / 2; }
    }
    e.hrow[slot] = -1;  // these passes ran tok itself: no hidden row for drafting after it
  }
  // Generates up to n tokens after prompt; emit(token) gets each one (false: stop after it). Greedy, or sampled with sp.
  // Sampled speculation: drafts are deterministic proposals (n-gram match, draft model's greedy pick), so draft token x
  // is accepted with probability p(x), and on rejection the token is drawn from p without x: exactly p's distribution.
  // Tokens of prompt whose KV this generator still holds (the prompt cache).
  uint32_t cached(const std::vector<int32_t>& prompt) const {
    uint32_t np = prompt.size(), c = 0; while (c < kvn && c + 1 < np && c < h.size() && h[c] == prompt[c]) c++;
    return e.hybrid && c < kvn ? 0 : c;  // the recurrent state only exists for the whole history: reuse it only if all of it matches
  }
  void forget() { h.clear(); kvn = 0; dpos = 0; }  // its pages were taken (server)
  // Host-RAM cache. GPU thread, this slot idle or inside its own job. Worth keeping: at least a page of positions.
  bool park_save(Parked& p) {
    if (kvn < Engine::PAGE || e.spg[slot].size() * Engine::PAGE < kvn) return false;
    p.h.assign(h.begin(), h.begin() + kvn); p.kvn = kvn;
    p.kv.resize(e.park_bytes(kvn)); e.park_copy(slot, kvn, p.kv.data(), true);
    return true;
  }
  bool park_load(Parked& p) {  // into this slot (its own cache is given up); false: no pages for it
    e.release(slot, 0); forget();
    if (!S->reserve(slot, p.kvn)) return false;
    e.park_copy(slot, p.kvn, p.kv.data(), false);
    h = std::move(p.h); kvn = p.kvn;
    return true;
  }
  uint32_t usable(const Parked& p, const std::vector<int32_t>& prompt) const {  // tokens of prompt it can serve (as cached())
    uint32_t np = prompt.size(), c = 0; while (c < p.kvn && c + 1 < np && c < p.h.size() && p.h[c] == prompt[c]) c++;
    return e.hybrid && c < p.kvn ? 0 : c;
  }
  // reuse false: the whole prompt is processed again (llama-server's cache_prompt false).
  // media: the prompt's images (their positions hold negative ids).
  template <class Emit> Stats generate(const std::vector<int32_t>& prompt, uint32_t n, Emit emit, Sampler* sp = nullptr, bool reuse = true,
                                       const std::vector<Media>* media = nullptr, const std::function<void()>* poll = nullptr) {
    live = Stats(); Stats& st = live; uint32_t np = prompt.size();
    if (!np || np + n + Engine::VMAX > e.maxctx) die("prompt empty or longer than the context");
    uint32_t c = reuse ? cached(prompt) : 0;  // reuse the KV cache for the common prefix
    if (S->park_cap) {  // host-RAM cache: this slot's sequence goes there if this prompt drops a page or more of it; a parked
                        // sequence that serves more of the prompt comes back
      Parked pk; const bool take = reuse && S->park_take([&](const Parked& p) { return usable(p, prompt); }, c + Engine::PAGE / 2, pk);
      const bool save = kvn >= c + Engine::PAGE;
      if (take || save) {
        S->excl(slot, [&] {
          e.cur_slot = slot;
          if (save) { Parked p; if (park_save(p)) S->park_put(std::move(p)); }
          if (take && !park_load(pk)) forget();
        });
        c = reuse ? cached(prompt) : 0;
      }
    }
    st.cached = c; h.assign(prompt.begin(), prompt.end()); kvn = c; pdone = c; pt0 = now(); dt0 = 0;
    // Qwen3.5: calibration's decode step would write the recurrent state, so it runs first, at position 0 (the prefill then starts over)
    if (spec && !cost[1] && e.hybrid) { S->excl(slot, [&] { calibrate(prompt[0], 0); }); c = 0; st.cached = 0; kvn = 0; }
    auto draw = [&](const float* lo) { sp->dist(lo, e.NV); return sp->draw(); };
    // the prompt in micro-batches, one GPU job (prompts are taken in arrival order); the other slots' decode steps run
    // between micro-batches. When the KV pool is full, wait for running generations to end.
    double tp = now(); int32_t tok = 0;
    for (uint32_t c0 = c; c0 < np;) {
      bool room = true;
      S->excl(slot, [&] {
        while (c0 < np) {
          // while others generate, 128-token pieces (same speed: they wait at most one piece between their steps)
          uint32_t T = std::min(S->others_decoding(slot) ? 128u : Engine::UB, np - c0); const float* emb = nullptr;
          if (h[c0] < 0) {  // an image: its embedding rows (a piece never mixes them with tokens)
            const Media* m = nullptr; if (media) for (auto& x : *media) if (c0 >= x.pos && c0 < x.pos + x.n) m = &x;
            if (!m) die("prompt image without embeddings");
            T = std::min(T, m->pos + m->n - c0); emb = m->emb.data() + (size_t)(c0 - m->pos) * e.D;
          } else { uint32_t j = c0; while (j < c0 + T && h[j] >= 0) j++; T = j - c0; }
          bool last = c0 + T >= np;
          if (!(room = S->reserve(slot, c0 + T))) return;
          double t1 = now(); e.cur_slot = slot; e.prefill_chunk(h.data() + c0, T, c0, last, emb);
          if (last) { if (sp) e.logits_now(); else tok = e.state[0]; }
          c0 += T; kvn = c0; pdone = c0;
          if (c0 < np) S->yield(0.5 * (now() - t1));  // generating slots get a third of the GPU meanwhile
        }
      }, poll);
      if (!room) {
        if (S->others_decoding(slot)) { S->wait_release(); continue; }
        st.oom = true; st.prefill_s = now() - tp; return st;
      }
    }
    if (dm) dpos = std::min(dpos, c);
    // eager: the draft model's KV joins the prompt now (counted as prefill, as llama.cpp does); lazy (server): it catches up
    // on its first draft, after the first token is out
    if (dm && !lazy_draft) { S->excl(slot, [&] { dm->prefill(h.data() + dpos, np - dpos, dpos, false); }); dpos = np; }
    st.prefill_s = now() - tp;
    if (sp) tok = draw(e.slot_logits(slot));
    uint32_t pos = np;
    if (spec && !cost[1]) S->excl(slot, [&] { if (S->reserve(slot, pos + kmax + 1)) calibrate(tok, pos); });
    std::vector<int32_t> d, in; std::vector<uint32_t> vo;
    S->decoding(slot, true);
    double t = now(); bool go = true; dt0 = t;
    while (go && st.made < n) {
      h.push_back(tok); st.made++; kvn = pos;  // h[pos] = tok
      if (!emit(tok) || st.made >= n) break;
      uint32_t avail = std::min(kmax, n - st.made); int src = 0;
      // alone: drafts in verify passes of their own. With others (shared): plain steps share one batched pass, and n-gram /
      // MTP drafts (a few) ride along in it (not Qwen3.5: one sequence at a time there)
      static const bool noshare = getenv("OURS_NOSHARED");  // (testing) no drafts in shared passes
      const bool alone = S->solo(); bool shared = !alone && S->threaded && spec && !e.hybrid && !noshare;
      double* vc = sp || !e.gemma ? cost : xcost; double shc[Engine::VMAX + 1] = {0};
      // shared: up to 8 rows per pass share each weight read: the slots' drafts fill that (an even share each). Costs as if every
      // slot drafted alike (a slot's drafts and their logits copies delay every slot's pass): per slot, the pass time over the slots
      if (shared) {
        const uint32_t o = S->others(slot), nsl = o + 1, cap = 8 > nsl ? (8 - nsl) / nsl : 0;
        for (uint32_t j = 1; j <= cap + 1; j++) shc[j] = S->pass_cost(nsl * j) / nsl;
        vc = shc; avail = std::min(avail, cap); shared = avail > 0;
      }
      const double lcopy = shared && sp ? e.NV * 4.0 / 12e9 : 0;  // sampled rows of a shared pass: each draft row's logits come back
      // each source's best draft length and expected tokens/s; the better one runs (or a plain step if neither pays)
      double rn = 0, rd = 0; uint32_t kn = 0, kd = 0;
      if ((alone || shared) && (spec == 1 || spec == 3)) { src = lookup(d, avail); if (src) { kn = pick(src, std::min<uint32_t>(d.size(), avail), lcopy, &rn, vc); if (!kn) { alpha[src] += (0.5 - alpha[src]) * 0.03; src = 0; } } }
      if (alone && dm) { kd = pick(1, avail, dcost ? dcost : 0.2 * (cost[1] ? cost[1] : 0.02), &rd, vc); if (!kd) alpha[1] += (0.7 - alpha[1]) * 0.03; }
      // MTP: needs the target's hidden row of this token (its last pass ran this slot)
      double rm = 0; uint32_t km = 0;
      if ((alone || shared) && spec && e.mt.on && e.hpass[slot] == e.npass && e.hrow[slot] >= 0) {
        km = pick(5, std::min(avail, mmax), (mcost ? mcost : 0.08 * (cost[1] ? cost[1] : 0.02)) + lcopy, &rm, vc); if (!km) alpha[5] += (0.6 - alpha[5]) * 0.03;
      }
      if (src && (!kd || rn >= rd) && (!km || rn >= rm)) d.resize(kn);
      else if (km && (!kd || rm >= rd)) { S->excl(slot, [&] { double t0 = now(); e.draft_mtp(tok, pos, e.hrow[slot], km, d); ema(mcost, (now() - t0) / km, 0.2); }, nullptr, shared); src = 5; }
      else if (kd) { S->excl(slot, [&] { draft(d, pos, kd); }); src = 1; }
      else src = 0;
      if (!src) d.clear();
      st.steps++;
      double ts = now(); const float* L = nullptr;
      uint32_t hb = 0;  // the row of this slot's token in the pass that checks its drafts
      if (!d.empty() && shared) {
        in.assign(1, tok); in.insert(in.end(), d.begin(), d.end()); vo.resize(in.size());
        if (S->group(slot, in.data(), in.size(), pos, sp != nullptr, vo.data()) < 0) d.clear();  // near the end of the room
        else { hb = e.hbase[slot]; if (sp) L = e.slot_logits(slot); }
      } else if (!d.empty()) {
        in.assign(1, tok); in.insert(in.end(), d.begin(), d.end()); bool room = true;
        S->excl(slot, [&] {
          if (!(room = S->reserve(slot, pos + in.size()))) return;
          e.exact = !sp; const uint32_t* o = e.verify(in.data(), in.size(), pos); e.exact = false; vo.assign(o, o + in.size());
          if (sp) L = e.verify_logits(in.size());
        });
        if (!room) d.clear();  // near the end of the room: a plain step instead
      }
      if (d.empty()) {
        int32_t g = S->step(slot, tok, pos, sp != nullptr);
        if (g < 0) { st.oom = true; break; }
        pos++; tok = sp ? draw(e.slot_logits(slot)) : g;
        if (alone) ema(cost[1], now() - ts, 0.1);
        continue;
      }
      uint32_t a = 0; int32_t next;
      if (!sp) { while (a < d.size() && vo[a] == (uint32_t)d[a]) a++; next = vo[a]; }
      else {
        next = -1;
        for (; a < d.size(); a++) {
          sp->dist(L + (size_t)a * e.NV, e.NV);
          if (sp->uni() >= sp->prob(d[a])) { next = sp->draw(d[a]); break; }
        }
        if (next < 0) next = draw(L + (size_t)a * e.NV);
      }
      if (getenv("OURS_SPECDBG")) { fprintf(stderr, "pos %u src %d dpos %u:", pos, src, dpos); for (size_t i = 0; i < d.size(); i++) fprintf(stderr, " %d/%u", d[i], vo[i]); if (sp) fprintf(stderr, " (sampled)"); fprintf(stderr, " -> %u\n", a); }
      // each draft token tried is one Bernoulli trial: accepted ones succeed, the first rejected one fails
      for (uint32_t i = 0; i < std::min<uint32_t>(a + 1, d.size()); i++) alpha[src] += ((i < a ? 1.0 : 0.0) - alpha[src]) * 0.1;
      st.vsteps++; st.drafted += d.size(); st.accepted += a;
      e.hrow[slot] = hb + a;  // the pass's row that gave `next` (MTP's hidden input)
      uint32_t base = pos;
      for (uint32_t i = 0; i < a && go && st.made < n; i++) { h.push_back(d[i]); st.made++; kvn = base + 1 + i; go = emit(d[i]); }
      bool stop = !go || st.made >= n;
      uint32_t keep = stop ? std::min<uint32_t>(kvn + 1, base + a + 1) : base + a + 1;  // KV holds the accepted drafts too
      if (e.hybrid) S->excl(slot, [&] { e.commit(keep - base); });  // Qwen3.5: the recurrent state takes exactly the kept tokens
      ema(vc[in.size()], now() - ts, 0.2);
      if (stop) { kvn = keep; break; }
      pos += a + 1; tok = next;
      if (dm) dpos = std::min(dpos, pos);  // draft KV past the accepted tokens holds rejected ones
    }
    S->decoding(slot, false);
    st.decode_s = now() - t;
    return st;
  }
};

#ifdef OURS_SERVER
#include "server.inc"
#endif

// ours samptest: the speculative accept/reject rule reproduces the sampler's distribution (no GPU, no model).
static int samptest() {
  const uint32_t NV = 50; std::vector<float> lo(NV); std::mt19937 g(7);
  for (auto& v : lo) v = std::normal_distribution<float>(0, 0.7f)(g);
  Sampler s(1.0f, 0.9f, 20, 3); s.dist(lo.data(), NV);
  std::vector<double> p(NV, 0), cnt(NV, 0); for (auto& c : s.cand) p[c.second] = c.first;
  const int N = 400000; int32_t drafts[3] = {s.cand[0].second, s.cand.back().second, (int32_t)NV};  // likely, unlikely, outside the kept set
  double worst = 0;
  for (int32_t x : drafts) {
    std::fill(cnt.begin(), cnt.end(), 0);
    for (int i = 0; i < N; i++) cnt[s.uni() < s.prob(x) ? x : s.draw(x)]++;
    for (uint32_t v = 0; v < NV; v++) worst = std::max(worst, fabs(cnt[v] / N - p[v]));
  }
  printf("samptest: kept %zu tokens, worst |empirical - p| = %.4f\n", s.cand.size(), worst);
  return worst < 0.005 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "samptest") return samptest();
  if (argc < 3 || (argc < 4 && std::string(argv[1]) != "serve" && std::string(argv[1]) != "multitest")) die("usage: ours check <model> <ref.bin> | ours bench <model> <n_prompt> <n_gen> | ours gen ... | ours-server serve <model> [options]");
  std::string exe = argv[0]; spvDir = exe.substr(0, exe.rfind('/') + 1) + "shaders";
  std::string cmd = argv[1];
  init_vulkan();
  Engine e; e.tuneDir = exe.substr(0, exe.rfind('/') + 1) + "../../../../models/tune";  // build/native/engines/ours -> repo
  if (const char* td = getenv("OURS_TUNE_DIR")) e.tuneDir = td;
  if (cmd == "multitest") e.NSLOT = 3;
  if (cmd == "serve") for (int i = 3; i + 1 < argc; i += 2) {  // the slots and the KV pool are sized at load
    if (std::string(argv[i]) == "--parallel") e.NSLOT = std::max(1, std::min((int)Engine::VMAX, atoi(argv[i + 1])));
    else if (std::string(argv[i]) == "--kv-pool") e.pool_req = std::max(0, atoi(argv[i + 1]));
    else if (std::string(argv[i]) == "--mtp") setenv("OURS_MTP", argv[i + 1], 1);
  }
  double t0 = now(); e.load(argv[2], getenv("OURS_CTX") ? atoi(getenv("OURS_CTX")) : 4096);
  if (getenv("OURS_MTP") && *getenv("OURS_MTP")) e.load_mtp(getenv("OURS_MTP"));  // before pipelines(): the passes write its input rows
  e.pipelines(); e.record(cmd == "profile", cmd == "check" || cmd == "kld" || cmd == "determinism" || cmd == "tfcheck");
  fprintf(stderr, "loaded in %.2f s\n", now() - t0);
  if (cmd == "serve") {
#ifdef OURS_SERVER
    return serve(e, argc, argv);
#else
    die("this binary has no server: use ours-server");
#endif
  }

  if (cmd == "multitest") {  // ours multitest <model>: multi-slot decode passes give the logits each slot gets alone
    std::mt19937 rng(5); std::shuffle(e.freep.begin(), e.freep.end(), rng);  // scattered pages
    uint32_t L[3] = {240, 500, 700}, K = 40;
    if (const char* ml = getenv("OURS_MT_L")) sscanf(ml, "%u,%u,%u", &L[0], &L[1], &L[2]);  // debugging: other prompt lengths
    // ours multitest <model> [ref.bin]: real text from a check reference file (each slot its own offset), else synthetic tokens
    // (fine for most models; Gemma 4 amplifies rounding on such nonsense input: batch width alone gives KL ~0.006 there)
    std::vector<int32_t> rt;
    if (argc > 3) { FILE* f = fopen(argv[3], "rb"); int32_t n = 0, nv; if (!f || fread(&n, 4, 1, f) != 1 || fread(&nv, 4, 1, f) != 1) die("bad ref file"); rt.resize(n); if (fread(rt.data(), 4, n, f) != (size_t)n) die("bad ref file"); fclose(f); }
    auto seq = [&](uint32_t s, uint32_t i) { return rt.empty() ? (int32_t)((i * 7919u + 13u + 1000u * s) % (e.NV - 1000)) : rt[(i + 97 * s) % rt.size()]; };
    if (getenv("OURS_MT_SAME")) {  // debugging: one slot's 3 consecutive rows as a multi pass vs a verify pass (must be identical)
      e.cur_slot = 0; e.reserve(0, 64); std::vector<int32_t> p(40); for (uint32_t i = 0; i < 40; i++) p[i] = seq(0, i);
      e.prefill(p.data(), 40, 0); int32_t tk[3] = {seq(0, 40), seq(0, 41), seq(0, 42)};
      e.verify(tk, 3, 40); std::vector<float> A(e.verify_logits(3), e.verify_logits(3) + 3 * (size_t)e.NV);
      std::vector<uint32_t> rows = {(uint32_t)tk[0], 40, 0, (uint32_t)tk[1], 41, 0, (uint32_t)tk[2], 42, 0};
      std::vector<float> Bv;
      if (getenv("OURS_MT_SAME")[0] == '2') for (int r = 0; r < 3; r++) { e.verify(&tk[r], 1, 40 + r); const float* q = e.verify_logits(1); Bv.insert(Bv.end(), q, q + e.NV); }  // 1-row passes
      else { e.multi(rows, {false, false, false}); const float* q = e.verify_logits(3); Bv.assign(q, q + 3 * (size_t)e.NV); }
      const float* B = Bv.data();
      for (int r = 0; r < 3; r++) { double md = 0; for (uint32_t v = 0; v < e.NV; v++) md = std::max(md, (double)fabs(A[(size_t)r * e.NV + v] - B[(size_t)r * e.NV + v])); double za = 0, zb = 0, kl = 0, ma = -1e30, mb = -1e30; const float* x = &A[(size_t)r * e.NV], *y = B + (size_t)r * e.NV;
        for (uint32_t v = 0; v < e.NV; v++) { ma = std::max(ma, (double)x[v]); mb = std::max(mb, (double)y[v]); }
        for (uint32_t v = 0; v < e.NV; v++) { za += exp(x[v] - ma); zb += exp(y[v] - mb); }
        for (uint32_t v = 0; v < e.NV; v++) { double pa = x[v] - ma - log(za); kl += exp(pa) * (pa - (y[v] - mb - log(zb))); }
        printf("row %d max diff %g KL %g\n", r, md, kl); }
      return 0;
    }
    std::vector<std::vector<float>> ref(3);
    for (uint32_t s = 0; s < 3; s++) {  // alone: prefill, then K steps (feed path)
      e.cur_slot = s; if (!e.reserve(s, L[s] + K)) die("pool");
      std::vector<int32_t> p(L[s]); for (uint32_t i = 0; i < L[s]; i++) p[i] = seq(s, i);
      e.prefill(p.data(), L[s], 0);
      for (uint32_t k = 0; k < K; k++) {
        const float* lo;
        if (getenv("OURS_MT_REF")) { int32_t tk = seq(s, L[s] + k); e.verify(&tk, 1, L[s] + k); lo = e.verify_logits(1); }  // debugging: 1-row passes
        else { e.feed(seq(s, L[s] + k), L[s] + k); lo = e.logits_now(); }
        ref[s].insert(ref[s].end(), lo, lo + e.NV);
      }
    }
    for (uint32_t s = 0; s < 3; s++) { e.cur_slot = s; std::vector<int32_t> p(L[s]); for (uint32_t i = 0; i < L[s]; i++) p[i] = seq(s, i); e.prefill(p.data(), L[s], 0); }
    double maxd = 0, kls = 0; uint32_t agree = 0, gpu_ok = 0;
    for (uint32_t k = 0; k < K; k++) {  // together: one pass per step, slot order rotating
      std::vector<uint32_t> rows; std::vector<bool> lg(3, true);
      for (uint32_t j = 0; j < 3; j++) { uint32_t s = (j + k) % 3; rows.insert(rows.end(), {(uint32_t)seq(s, L[s] + k), L[s] + k, s}); }
      if (getenv("OURS_MT_BAD")) std::swap(rows[2], rows[5]);  // negative control: two rows read each other's KV pages
      const uint32_t* o = e.multi(rows, lg, !getenv("OURS_MT_FAST"));  // exact unless OURS_MT_FAST (Gemma: bit-identical rows)
      for (uint32_t j = 0; j < 3; j++) {
        uint32_t s = rows[3 * j + 2]; const float* lo = e.slot_logits(s), *r = &ref[s][(size_t)k * e.NV];
        uint32_t a = 0, b = 0; for (uint32_t v = 0; v < e.NV; v++) { maxd = std::max(maxd, (double)fabs(lo[v] - r[v])); if (lo[v] > lo[a]) a = v; if (r[v] > r[b]) b = v; }
        agree += a == b; gpu_ok += o[j] == a;
        double zr = 0, zo = 0, kl = 0; for (uint32_t v = 0; v < e.NV; v++) { zr += exp(r[v] - r[b]); zo += exp(lo[v] - lo[a]); }
        for (uint32_t v = 0; v < e.NV; v++) { double pr = r[v] - r[b] - log(zr); kl += exp(pr) * (pr - (lo[v] - lo[a] - log(zo))); }
        kls += kl;
      }
    }
    // the batched matvec rounds differently from the decode one (as in verify passes): near-ties may flip, logits stay close
    printf("{\"rows\": %u, \"top1_agree\": %u, \"gpu_argmax_ok\": %u, \"mean_kl\": %.6f, \"max_abs_logit_diff\": %.4f}\n", 3 * K, agree, gpu_ok, kls / (3 * K), maxd);
    // Gemma's exact passes: bit-identical to the slots' own decode steps
    bool ok = gpu_ok == 3 * K && kls / (3 * K) < 0.005 && (!e.gemma || getenv("OURS_MT_FAST") || maxd == 0);  // logit scales differ by model: KL decides
    printf("multitest: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
  }
  if (cmd == "check") {
    FILE* f = fopen(argv[3], "rb"); if (!f) die("no ref file");
    int32_t n, nv; fread(&n, 4, 1, f); fread(&nv, 4, 1, f);
    std::vector<int32_t> toks(n); fread(toks.data(), 4, n, f);
    std::vector<float> ref((size_t)n * nv); fread(ref.data(), 4, ref.size(), f); fclose(f);
    int top1 = 0; double kl_sum = 0, kl_max = 0, maxdiff = 0;
    // OURS_PREFILL=k: positions 0..k-1 go through the batched prefill (all their logits), the rest through decode steps
    // (logits exist for the last micro-batch only: earlier prefill positions are not compared)
    int npf = getenv("OURS_PREFILL") ? std::min(n, atoi(getenv("OURS_PREFILL"))) : 0, lb = npf > 0 ? (npf - 1) / Engine::UB * Engine::UB : 0, skipped = 0;
    e.allrows = true; if (npf > 0) e.prefill(toks.data(), npf, 0, false);
    const float* slice = nullptr;
    int vt = getenv("OURS_VERIFY") ? atoi(getenv("OURS_VERIFY")) : 0;  // positions npf.. in verify passes of vt tokens
    const uint32_t* vo = nullptr; int v0 = 0;
    FILE* dump = getenv("OURS_LDUMP") ? fopen(getenv("OURS_LDUMP"), "wb") : nullptr;  // our logits rows, for exact before / after comparisons
    for (int i = 0; i < n; i++) {
      const float* o;
      if (i < lb) { skipped++; continue; }
      if (vt && i >= npf) {
        if ((i - npf) % vt == 0) { int T = std::min(vt, n - i); e.exact = getenv("OURS_EXACT"); vo = e.verify(&toks[i], T, i); slice = e.verify_logits(T); e.commit(T); e.exact = false; v0 = i; }
        o = slice + (size_t)(i - v0) * e.NV;
        int ao = 0; for (uint32_t v = 0; v < e.NV; v++) if (o[v] > o[ao]) ao = v;
        if ((int)vo[i - v0] != ao) fprintf(stderr, "pos %d: GPU verify argmax %u != CPU argmax %d\n", i, vo[i - v0], ao);
      } else
      if (i < npf) { int r = i - lb; if (r % Engine::LOGROWS == 0) slice = e.pf_logits(r, std::min((int)Engine::LOGROWS, npf - i)); o = slice + (size_t)(r % Engine::LOGROWS) * e.NV; }
      else { e.feed(toks[i], i); o = e.rb_logits; }
      const float* r = &ref[(size_t)i * nv];
      if (dump) fwrite(o, 4, nv, dump);
      int ar = 0, ao = 0; double mr = -1e30, mo = -1e30;
      for (int v = 0; v < nv; v++) { if (r[v] > r[ar]) ar = v; if (o[v] > o[ao]) ao = v; mr = std::max(mr, (double)r[v]); mo = std::max(mo, (double)o[v]); maxdiff = std::max(maxdiff, (double)fabs(r[v] - o[v])); }
      double zr = 0, zo = 0; for (int v = 0; v < nv; v++) { zr += exp(r[v] - mr); zo += exp(o[v] - mo); }
      double kl = 0; for (int v = 0; v < nv; v++) { double lpr = r[v] - mr - log(zr), lpo = o[v] - mo - log(zo); kl += exp(lpr) * (lpr - lpo); }
      kl_sum += kl; kl_max = std::max(kl_max, kl); top1 += ar == ao;
      if (i >= npf && !vt && (int)e.state[0] != ao) fprintf(stderr, "pos %d: GPU argmax %u != CPU argmax %d\n", i, e.state[0], ao);
      if (i < 3 || ar != ao || kl > 0.05) fprintf(stderr, "pos %d: ref top %d (%.3f) ours %d (%.3f) KL %.5f\n", i, ar, r[ar], ao, o[ao], kl);
    }
    if (dump) fclose(dump);
    n -= skipped;
    printf("{\"positions\": %d, \"top1_agree\": %.4f, \"mean_kl\": %.6f, \"max_kl\": %.6f, \"max_abs_logit_diff\": %.4f}\n", n, (double)top1 / n, kl_sum / n, kl_max, maxdiff);
  } else if (cmd == "kld") {  // ours kld <model> <base.kld> [n_chunks] [bos_id]: llama.cpp --kl-divergence statistics, same positions
    FILE* f = fopen(argv[3], "rb"); if (!f) die("no .kld file");
    char magic[8]; uint32_t n_ctx; int32_t n_vocab, n_chunk;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "_logits_", 8) || fread(&n_ctx, 4, 1, f) != 1 || fread(&n_vocab, 4, 1, f) != 1 || fread(&n_chunk, 4, 1, f) != 1) die("bad .kld header");
    if (n_vocab != (int)e.NV) die("vocabulary mismatch");
    if (argc > 4) n_chunk = std::min(n_chunk, atoi(argv[4]));
    int bos = argc > 5 ? atoi(argv[5]) : e.bos;  // llama.cpp puts BOS at the start of each chunk when the model adds one
    std::vector<int32_t> toks((size_t)n_ctx * n_chunk);
    // the file holds tokens for all of its chunks; read ours, then skip to the log-prob section
    long tok_start = ftell(f); if (fread(toks.data(), 4, toks.size(), f) != toks.size()) die("short token read");
    int32_t file_chunks; fseek(f, 16, SEEK_SET);  // header: magic[8], n_ctx, n_vocab, n_chunk
    if (fread(&file_chunks, 4, 1, f) != 1) die("bad header");
    fseek(f, tok_start + (long)file_chunks * n_ctx * 4, SEEK_SET);
    const int first = n_ctx / 2, nscore = n_ctx - 1 - first, nv = 2 * ((n_vocab + 1) / 2) + 4;
    std::vector<uint16_t> base((size_t)nscore * nv);
    double s_nll = 0, s_nll2 = 0, s_nllb = 0, s_nllb2 = 0, s_kld = 0, s_kld2 = 0, s_dp2 = 0; long cnt = 0, same = 0;
    std::vector<float> klds;
    int c0 = getenv("OURS_KLD_FIRST") ? atoi(getenv("OURS_KLD_FIRST")) : 0;  // debugging: start at this chunk
    fseek(f, (long)c0 * base.size() * 2, SEEK_CUR);
    for (int c = c0; c < n_chunk; c++) {
      if (fread(base.data(), 2, base.size(), f) != base.size()) die("short log-prob read");
      const int32_t* t = &toks[(size_t)c * n_ctx];
      bool pfm = getenv("OURS_PREFILL") && n_ctx - 1 <= Engine::UB;  // whole chunk through the batched prefill
      e.allrows = true;
      if (pfm) { std::vector<int32_t> ct(t, t + n_ctx - 1); if (bos >= 0) ct[0] = bos; e.prefill(ct.data(), n_ctx - 1, 0, false); }
      const float* slice = nullptr;
      int vt = getenv("OURS_VERIFY") ? atoi(getenv("OURS_VERIFY")) : 0;  // whole chunk through verify passes of vt tokens
      std::vector<int32_t> ct(t, t + n_ctx); if (bos >= 0) ct[0] = bos;
      const float* vl = nullptr; int v0 = 0;
      for (int i = 0; i < (int)n_ctx - 1; i++) {
        if (vt && !pfm && i % vt == 0) { int T = std::min(vt, (int)n_ctx - 1 - i); e.verify(&ct[i], T, i); vl = e.verify_logits(T); v0 = i; }
        if (!pfm && !vt) e.feed(i == 0 && bos >= 0 ? bos : t[i], i);
        if (getenv("OURS_DEBUG")) {
          bool bad = false; for (uint32_t v = 0; v < e.NV && !bad; v++) bad = !std::isfinite(e.rb_logits[v]);
          if (bad) { fprintf(stderr, "chunk %d pos %d token %d: non-finite logits\n", c, i, t[i]); exit(2); }
        }
        if (i < first) continue;
        if (pfm && (i == first || (i - first) % Engine::LOGROWS == 0)) slice = e.pf_logits(i, std::min((int)Engine::LOGROWS, (int)n_ctx - 1 - i));
        const float* lo = pfm ? slice + (size_t)((i - first) % Engine::LOGROWS) * e.NV : vt ? vl + (size_t)(i - v0) * e.NV : e.rb_logits;
        const uint16_t* b = &base[(size_t)(i - first) * nv];
        float scale, minlp; memcpy(&scale, b, 4); memcpy(&minlp, b + 2, 4); b += 4;
        int tok = t[i + 1], imax = 0; float mx = lo[0];
        for (int v = 1; v < n_vocab; v++) if (lo[v] > mx) { mx = lo[v]; imax = v; }
        double se = 0; for (int v = 0; v < n_vocab; v++) se += expf(lo[v] - mx);
        float lse = log(se), nll = mx + lse - lo[tok], nllb = -(scale * b[tok] + minlp);
        double kl = 0; int imb = 0; float pbmax = 0;
        for (int v = 0; v < n_vocab; v++) {
          float plb = scale * b[v] + minlp;
          if (v == 0 || plb > pbmax) { pbmax = plb; imb = v; }
          if (plb > -16.f) kl += expf(plb) * (plb - lo[v] + mx + lse);
        }
        double dp = expf(-nll) - expf(-nllb);
        s_nll += nll; s_nll2 += (double)nll * nll; s_nllb += nllb; s_nllb2 += (double)nllb * nllb;
        s_kld += kl; s_kld2 += kl * kl; s_dp2 += dp * dp; cnt++; same += imax == imb; klds.push_back(kl);
      }
      fprintf(stderr, "chunk %d/%d  mean KLD %.6f  same top %.3f%%\n", c + 1, n_chunk, s_kld / cnt, 100.0 * same / cnt);
    }
    fclose(f);
    std::sort(klds.begin(), klds.end());
    auto pct = [&](double fr) { double p = fr * (klds.size() - 1); size_t ip = p; p -= ip; return (1 - p) * klds[ip] + p * klds[std::min(ip + 1, klds.size() - 1)]; };
    double ppl = exp(s_nll / cnt), pplb = exp(s_nllb / cnt);
    printf("{\"positions\": %ld, \"ppl\": %.6f, \"ppl_base\": %.6f, \"ppl_ratio\": %.6f, \"mean_kld\": %.6f, \"kld_p99\": %.6f, \"max_kld\": %.6f, "
           "\"rms_dp_pct\": %.3f, \"same_top_p_pct\": %.3f}\n", cnt, ppl, pplb, ppl / pplb, s_kld / cnt, pct(0.99), klds.back(), 100 * sqrt(s_dp2 / cnt), 100.0 * same / cnt);
  } else if (cmd == "hdump") {  // debugging: ours hdump <model> <ref.bin> <n> <out>: OURS_DUMP snapshots of every stage after each of n tokens
    if (!e.dump_bytes) die("set OURS_DUMP=1");
    FILE* f = fopen(argv[3], "rb"); int32_t nt, nv; fread(&nt, 4, 1, f); fread(&nv, 4, 1, f); std::vector<int32_t> toks(nt); fread(toks.data(), 4, nt, f); fclose(f);
    uint32_t n = atoi(argv[4]); FILE* o = fopen(argv[5], "wb");
    for (uint32_t i = 0; i < n; i++) { e.feed(toks[i], i); fwrite(e.dumpb.map, 1, e.stage.size() * e.dump_bytes, o); }
    fclose(o);
    for (auto& st : e.stage) printf("%s\n", st.c_str());
    fprintf(stderr, "dump_bytes %zu stages %zu offsets: x 0 q %zu k %zu v %zu att %zu ffn %zu lqkv %zu lconv %zu lz %zu lba %zu lout %zu\n", e.dump_bytes, e.stage.size(),
            e.q - e.x, e.k - e.x, e.v - e.x, e.att - e.x, e.ffn - e.x, e.lqkv - e.x, e.lconv - e.x, e.lz - e.x, e.lba - e.x, e.lout - e.x);
  } else if (cmd == "determinism") {  // ours determinism <model> <n_tokens> [passes]: the same input must give bit-identical logits
    uint32_t n = atoi(argv[3]), passes = argc > 4 ? atoi(argv[4]) : 3; std::vector<uint64_t> h0(n);
    std::vector<std::vector<uint64_t>> sh0(n);  // OURS_DUMP: per-stage hashes of pass 0
    for (uint32_t ps = 0; ps < passes; ps++) {
      uint32_t diff = 0, first = UINT32_MAX; bool reported = false;
      for (uint32_t i = 0; i < n; i++) {
        e.feed((i * 7919u + 13u) % (e.NV - 1000), i);
        if (e.dump_bytes && !reported && i > 0) {  // pos 0 snapshots hold leftovers from before the pass
          std::vector<uint64_t> sh(e.stage.size());
          for (size_t st = 0; st < sh.size(); st++) {
            uint64_t h = 1469598103934665603ull; const uint8_t* b = e.dumpb.map + st * e.dump_bytes;
            for (size_t j = 0; j < e.dump_bytes; j++) h = (h ^ b[j]) * 1099511628211ull;
            sh[st] = h;
          }
          if (ps == 0) sh0[i] = sh;
          else for (size_t st = 0; st < sh.size(); st++) if (sh[st] != sh0[i][st]) {
            printf("pass %u pos %u: first differing stage %zu of %zu (%s, layer ~%zu)\n", ps, i, st, sh.size(), e.stage[st].c_str(), st / 7);
            reported = true; break;
          }
        }
        uint64_t h = 1469598103934665603ull; const uint8_t* b = (const uint8_t*)e.rb_logits;
        for (size_t j = 0; j < (size_t)e.NV * 4; j++) h = (h ^ b[j]) * 1099511628211ull;
        if (ps == 0) h0[i] = h; else if (h != h0[i]) { diff++; if (first == UINT32_MAX) first = i; }
      }
      if (ps) printf("pass %u: %u of %u positions differ from pass 0 (first at %d)\n", ps, diff, n, first == UINT32_MAX ? -1 : (int)first);
      fflush(stdout);
    }
  } else if (cmd == "memtest") {  // ours memtest <model> <passes>: checksum the whole weight buffer repeatedly; any change = bad reads
    uint32_t passes = atoi(argv[3]), groups = 768; Buf out = alloc(groups * 8, SYS);
    VkCommandBuffer mc; VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, e.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK(vkAllocateCommandBuffers(dev, &ai, &mc)); std::swap(e.cb, mc);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VK(vkBeginCommandBuffer(e.cb, &bi));
    PC c{}; c.a[0] = e.weights.addr; c.a[1] = out.addr; c.u0 = e.used / 16; e.dispatch("checksum", groups, c);
    VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(e.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(e.cb));
    std::vector<uint32_t> ref; uint32_t bad = 0;
    for (uint32_t p = 0; p < passes; p++) {
      e.steps(1);
      std::vector<uint32_t> v((uint32_t*)out.map, (uint32_t*)out.map + groups * 2);
      if (p == 0) ref = v; else if (v != ref) { bad++; uint32_t g = 0; while (v[g] == ref[g]) g++; fprintf(stderr, "pass %u: checksum differs (workgroup %u)\n", p, g / 2); }
    }
    printf("{\"passes\": %u, \"bad_passes\": %u, \"bytes_per_pass\": %zu}\n", passes, bad, e.used);
  } else if (cmd == "profile") {  // ours profile <model> <n_prompt>: per-stage GPU time of one token, summed by kind
    uint32_t np = atoi(argv[3]);
    std::vector<int32_t> pt(np); for (uint32_t i = 0; i < np; i++) pt[i] = 1000 + i;
    if (np > 1) { e.prefill(pt.data(), np - 1, 0, false); } e.feed(pt[np - 1], np - 1);
    std::map<std::string, double> sum; double tot = 0; const int reps = 8;
    VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(phys, &pr);
    for (int r = 0; r < reps; r++) {
      e.steps(1);
      std::vector<uint64_t> ts(e.stage.size() + 1);
      // No WAIT_BIT: the queue is already idle, and RADV's wait polls forever if a faulted step never wrote a query.
      VK(vkGetQueryPoolResults(dev, e.qp, 0, ts.size(), ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT));
      for (size_t i = 0; i < e.stage.size(); i++) { double us = (ts[i + 1] - ts[i]) * pr.limits.timestampPeriod / 1e3 / reps; sum[e.stage[i]] += us; tot += us; }
    }
    for (auto& [k, v] : sum) printf("%-40s %8.1f us  %5.1f%%\n", k.c_str(), v, 100 * v / tot);
    printf("total %.2f ms\n", tot / 1e3);
  } else if (cmd == "pp") {  // ours pp <model> <n_prompt> [reps]: prompt processing speed (batched prefill from position 0)
    uint32_t np = atoi(argv[3]), reps = argc > 4 ? atoi(argv[4]) : 3; if (np > e.maxctx) die("n_prompt > max ctx");
    std::vector<int32_t> toks(np); for (uint32_t i = 0; i < np; i++) toks[i] = (i * 7919u + 13u) % (e.NV - 1000);
    e.prefill(toks.data(), np, 0);  // warm-up
    std::vector<double> ts;
    for (uint32_t r = 0; r < reps; r++) { double t = now(); e.prefill(toks.data(), np, 0); ts.push_back(now() - t); }
    std::sort(ts.begin(), ts.end()); double dt = ts[ts.size() / 2];
    printf("{\"n_prompt\": %u, \"seconds\": %.4f, \"tok_s\": %.2f, \"next_token\": %u}\n", np, dt, np / dt, e.state[0]);
    if (!e.pfprof.empty()) { double tot = 0; for (auto& [k, v] : e.pfprof) tot += v; for (auto& [k, v] : e.pfprof) fprintf(stderr, "%-40s %9.2f ms  %5.1f%%\n", k.c_str(), v / (reps + 1), 100 * v / tot); }
  } else if (cmd == "gen") {  // ours gen <model> <prompt.tok> <n_gen> [spec]: generation from a token-id file.
    // spec 1: n-gram prompt-lookup drafts; 2: draft model (OURS_DRAFT_MODEL); 3: n-gram when it matches, else draft model.
    std::vector<int32_t> prompt; { FILE* f = fopen(argv[3], "r"); if (!f) die("no prompt file"); int t; while (fscanf(f, "%d", &t) == 1) prompt.push_back(t); fclose(f); }
    uint32_t ng = atoi(argv[4]), spec = argc > 5 ? atoi(argv[5]) : 0;
    if (prompt.size() + ng + Engine::VMAX > e.maxctx) die("prompt + n_gen > max ctx");
    Generator G(e, spec, getenv("OURS_DRAFT_MODEL"));
    std::vector<int32_t> out;
    // OURS_TEMP > 0: sampled (OURS_TOP_P, OURS_TOP_K, OURS_SEED)
    float temp = getenv("OURS_TEMP") ? atof(getenv("OURS_TEMP")) : 0;
    Sampler smp(temp, getenv("OURS_TOP_P") ? atof(getenv("OURS_TOP_P")) : 1.0f, getenv("OURS_TOP_K") ? atoi(getenv("OURS_TOP_K")) : 0, getenv("OURS_SEED") ? atoll(getenv("OURS_SEED")) : 1,
                getenv("OURS_MIN_P") ? atof(getenv("OURS_MIN_P")) : 0.0f);
    auto st = G.generate(prompt, ng, [&](int32_t t) { out.push_back(t); return !(getenv("OURS_NO_EOS") == nullptr && t == e.eos); }, temp > 0 ? &smp : nullptr);
    if (const char* of = getenv("OURS_OUT")) { FILE* f = fopen(of, "w"); for (int32_t t : out) fprintf(f, "%d\n", t); fclose(f); }
    // tok_s: tokens made after the prefill's own first token, over the decode time
    printf("{\"n_prompt\": %zu, \"n_gen\": %u, \"prefill_s\": %.4f, \"seconds\": %.4f, \"tok_s\": %.2f, \"steps\": %u, \"verify_steps\": %u, \"drafted\": %u, \"accepted\": %u}\n",
           prompt.size(), st.made, st.prefill_s, st.decode_s, (st.made - 1) / st.decode_s, st.steps, st.vsteps, st.drafted, st.accepted);
  } else if (cmd == "pfsplit") {  // ours pfsplit <model> <n> <piece>: the prompt's last logits row, one prefill vs pieces of <piece>
    // tokens (piece > n: the prompt minus its last piece - n tokens, then those: a cached prefix + a short new part)
    const uint32_t n = atoi(argv[3]), pc = atoi(argv[4]); std::vector<int32_t> toks(n); for (uint32_t i = 0; i < n; i++) toks[i] = (i * 7919u + 13u) % (e.NV - 1000);
    e.prefill(toks.data(), n, 0); std::vector<float> a(e.logits_now(), e.logits_now() + e.NV); const uint32_t ta = e.state[0];
    double ts = 0;  // time of the short tail piece (piece > n)
    if (pc > n) { const uint32_t t = pc - n; e.prefill(toks.data(), n - t, 0, false); ts = now(); e.prefill(toks.data() + n - t, t, n - t, true); ts = now() - ts; }
    else for (uint32_t c = 0; c < n; c += pc) e.prefill(toks.data() + c, std::min(pc, n - c), c, c + pc >= n);
    const float* b = e.logits_now(); double md = 0; for (uint32_t v = 0; v < e.NV; v++) md = std::max(md, (double)fabs(a[v] - b[v]));
    printf("{\"n\": %u, \"piece\": %u, \"identical\": %s, \"max_abs_diff\": %.6g, \"pick\": [%u, %u], \"tail_s\": %.4f}\n", n, pc, md == 0 ? "true" : "false", md, ta, e.state[0], ts);
  } else if (cmd == "tfcheck") {  // ours tfcheck <model> <prompt.tok> <gen.tok>: is every generated token the plain decode step's
    // pick? (speculative output differs only where the batched verify numerics break a near-tie: small margins)
    auto rd = [&](const char* fn) { std::vector<int32_t> v; FILE* f = fopen(fn, "r"); if (!f) die("no token file"); int t; while (fscanf(f, "%d", &t) == 1) v.push_back(t); fclose(f); return v; };
    std::vector<int32_t> pr = rd(argv[3]), gn = rd(argv[4]);
    if (pr.size() + gn.size() + 1 > e.maxctx) die("too long");
    e.prefill(pr.data(), pr.size(), 0);
    uint32_t bad = 0; double worst = 0;
    for (size_t j = 0; j < gn.size(); j++) {
      if (j) e.feed(gn[j - 1], pr.size() + j - 1);
      const float* o = j ? e.rb_logits : nullptr;
      if (!j) { e.logits_now(); o = e.slot_logits(0); }
      uint32_t am = 0; for (uint32_t v = 1; v < e.NV; v++) if (o[v] > o[am]) am = v;
      if ((int32_t)am != gn[j]) { double m = o[am] - o[gn[j]]; bad++; worst = std::max(worst, m); fprintf(stderr, "gen %zu: token %d, plain pick %u, margin %.4f\n", j, gn[j], am, m); }
    }
    printf("{\"checked\": %zu, \"first_mismatch_margin\": %.4f, \"mismatch\": %u}\n", gn.size(), worst, bad);
  } else if (cmd == "vbench") {  // ours vbench <model> <ctx>: time of one verify pass per token count (vs one decode step)
    uint32_t np = atoi(argv[3]); std::vector<int32_t> toks(np + Engine::VMAX); for (uint32_t i = 0; i < toks.size(); i++) toks[i] = (i * 7919u + 13u) % (e.NV - 1000);
    e.prefill(toks.data(), np, 0);
    uint32_t only = argc > 4 ? atoi(argv[4]) : 0;  // ours vbench <model> <ctx> [T]: just this token count
    e.exact = getenv("OURS_EXACT");  // the exact form (greedy verify passes)
    for (uint32_t T = only ? only : 1; T <= (only ? only : Engine::VMAX); T++) {
      std::vector<double> ts;
      for (int r = 0; r < 12; r++) { double t = now(); if (T == 1) e.feed(toks[np], np); else e.verify(&toks[np], T, np); ts.push_back(now() - t); }
      std::sort(ts.begin(), ts.end());
      printf("T=%u  %.2f ms\n", T, ts[ts.size() / 2] * 1e3);
      if (e.vprof.count(T)) {
        auto& st = e.vstage[T]; std::vector<uint64_t> q(st.size() + 1); VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(phys, &pr);
        VK(vkGetQueryPoolResults(dev, e.vprof[T], 0, q.size(), q.size() * 8, q.data(), 8, VK_QUERY_RESULT_64_BIT));
        std::map<std::string, double> sum; for (size_t i = 0; i < st.size(); i++) sum[st[i]] += (q[i + 1] - q[i]) * pr.limits.timestampPeriod / 1e3;
        for (auto& [k, v] : sum) printf("   %-44s %8.1f us\n", k.c_str(), v);
      }
    }
  } else if (cmd == "bench") {
    uint32_t np = atoi(argv[3]), ng = atoi(argv[4]);
    std::vector<int32_t> pt(np); for (uint32_t i = 0; i < np; i++) pt[i] = 1000 + i;
    if (np > 1) e.prefill(pt.data(), np, 0); else e.feed(pt[0], 0);  // context depth np before generating
    e.steps(4);  // warm-up generation
    double t = now(); e.steps(ng); double dt = now() - t;
    printf("{\"n_prompt\": %u, \"n_gen\": %u, \"seconds\": %.4f, \"tok_s\": %.2f, \"final_pos\": %u}\n", np, ng, dt, ng / dt, e.state[1]);
    t = now(); for (int i = 0; i < 16; i++) e.steps(1); fprintf(stderr, "one-at-a-time: %.2f ms/token\n", (now() - t) / 16 * 1e3);
  }
  return 0;
}
