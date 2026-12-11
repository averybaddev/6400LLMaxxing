// Our engine v1: Qwen3-4B (Q4_K_M GGUF, weights repacked losslessly) on the RX 6400 only. Vulkan compute, decode path.
//   ours check <model.gguf> <ref_logits.bin>   compare logits with llama.cpp position by position
//   ours bench <model.gguf> <n_prompt> <n_gen>  greedy decode speed (prompt fed token by token in v1)
#include <vulkan/vulkan.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)
static void die(const char* m) { fprintf(stderr, "%s\n", m); exit(1); }

// ---- Model constants (Qwen3-4B), hard-coded by design ----
constexpr uint32_t D = 2560, F = 9728, NL = 36, NH = 32, NKV = 8, HD = 128, NV = 151936;
constexpr uint32_t GGML_F32 = 0, GGML_Q4_K = 12, GGML_Q6_K = 14;

// ---- Minimal GGUF reader ----
struct Tensor { uint32_t type; std::vector<uint64_t> ne; uint64_t off; };
struct Gguf {
  uint8_t* map = nullptr; size_t size = 0, data = 0; std::map<std::string, Tensor> t;
  size_t p = 0;
  template <class T> T rd() { T v; memcpy(&v, map + p, sizeof v); p += sizeof v; return v; }
  std::string str() { uint64_t n = rd<uint64_t>(); std::string s((char*)map + p, n); p += n; return s; }
  void skip(uint32_t type) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) { str(); return; }
    if (type == 9) { uint32_t et = rd<uint32_t>(); uint64_t n = rd<uint64_t>(); for (uint64_t i = 0; i < n; i++) skip(et); return; }
    p += sz[type];
  }
  void open(const char* path) {
    int fd = ::open(path, O_RDONLY); if (fd < 0) die("cannot open model");
    struct stat st; fstat(fd, &st); size = st.st_size;
    map = (uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (rd<uint32_t>() != 0x46554747) die("not a GGUF file");
    rd<uint32_t>(); uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>(); uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
      std::string k = str(); uint32_t ty = rd<uint32_t>();
      if (k == "general.alignment") { align = rd<uint32_t>(); continue; }
      skip(ty);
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
};

// ---- Vulkan ----
static VkDevice dev; static VkPhysicalDevice phys; static VkQueue queue;
struct Buf { VkBuffer b; VkDeviceMemory m; uint8_t* map; uint64_t addr; size_t size; };

static Buf alloc(size_t size, bool host) {
  Buf r{}; r.size = size;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = size;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VK(vkCreateBuffer(dev, &bi, nullptr, &r.b));
  VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, r.b, &req);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
  // Host-visible VRAM (ReBAR) lets us memcpy weights straight in; GPU reads are the same VRAM either way.
  VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                    : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++)
    if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want &&
        (host || !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))) type = i;
  if (type == UINT32_MAX) die("no suitable memory type");
  VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO}; fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi}; ai.allocationSize = req.size; ai.memoryTypeIndex = type;
  VK(vkAllocateMemory(dev, &ai, nullptr, &r.m)); VK(vkBindBufferMemory(dev, r.b, r.m, 0));
  if (host) VK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, (void**)&r.map));
  VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO}; da.buffer = r.b;
  r.addr = vkGetBufferDeviceAddress(dev, &da);
  return r;
}

struct PC { uint64_t a[8]; uint32_t u0, u1; };
static VkPipelineLayout playout;
static std::string spvDir;

static VkPipeline pipe(const std::string& name, std::vector<uint32_t> spec) {
  std::ifstream f(spvDir + "/" + name + ".spv", std::ios::binary);
  if (!f) die(("missing shader " + name).c_str());
  std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize = code.size(); si.pCode = (uint32_t*)code.data();
  VkShaderModule sm; VK(vkCreateShaderModule(dev, &si, nullptr, &sm));
  std::vector<VkSpecializationMapEntry> me;
  for (uint32_t i = 0; i < spec.size(); i++) me.push_back({i, 4 * i, 4});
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
struct Layer { Mat q, k, v, o, gate, up, down; uint64_t attn_norm, ffn_norm, q_norm, k_norm; };

struct Engine {
  Gguf g; Buf weights, kv, act, host; uint32_t maxctx;
  std::vector<Layer> L; Mat embd; uint64_t out_norm;
  uint64_t x, q, k, v, att, ffn, opart, mlpart, partial, logits_a, state_a; float* logits; uint32_t* state;
  static constexpr uint32_t SPLITS = 16;  // flash-decoding position splits: 8 KV heads x 16 = 128 workgroups float* logits; uint32_t* state;
  std::map<std::string, VkPipeline> P;
  VkCommandPool pool; VkCommandBuffer cb;
  VkQueryPool qp = VK_NULL_HANDLE; std::vector<std::string> stage; std::string cur;  // profiling: one timestamp per stage

  size_t used = 0;
  uint64_t place(size_t n) { size_t o = used; used = (used + n + 255) / 256 * 256; return weights.addr + o; }
  uint8_t* hostp(uint64_t a) { return weights.map + (a - weights.addr); }

  // Pass 1 (weights.map == nullptr) only counts bytes; pass 2 writes.
  uint64_t f32(const std::string& n, uint32_t len) {
    const Tensor& t = g.get(n); if (t.type != GGML_F32 || t.ne[0] != len) die(("bad f32 tensor " + n).c_str());
    uint64_t a = place(len * 4); if (weights.map) memcpy(hostp(a), g.ptr(t), len * 4); return a;
  }
  Mat mat(const std::string& n, uint32_t K, uint32_t rows) {
    const Tensor& t = g.get(n);
    if (t.ne[0] != K || t.ne[1] != rows) die(("bad shape " + n).c_str());
    Mat m{t.type, rows, K, 0, 0, 0}; size_t nb = (size_t)rows * (K / 256); const uint8_t* src = g.ptr(t);
    if (t.type == GGML_Q4_K) {  // block: d, dmin, scales[12] (16 B header) + qs[128]
      m.a0 = place(nb * 128); m.a1 = place(nb * 16);
      if (weights.map) for (size_t b = 0; b < nb; b++) {
        memcpy(hostp(m.a1) + b * 16, src + b * 144, 16); memcpy(hostp(m.a0) + b * 128, src + b * 144 + 16, 128);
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
    } else die(("unsupported type for " + n).c_str());
    return m;
  }
  void build() {
    used = 0; L.resize(NL);
    embd = mat("token_embd.weight", D, NV); out_norm = f32("output_norm.weight", D);
    for (uint32_t l = 0; l < NL; l++) {
      std::string b = "blk." + std::to_string(l) + ".";
      Layer& y = L[l];
      y.q = mat(b + "attn_q.weight", D, NH * HD); y.k = mat(b + "attn_k.weight", D, NKV * HD); y.v = mat(b + "attn_v.weight", D, NKV * HD);
      y.o = mat(b + "attn_output.weight", NH * HD, D);
      y.gate = mat(b + "ffn_gate.weight", D, F); y.up = mat(b + "ffn_up.weight", D, F); y.down = mat(b + "ffn_down.weight", F, D);
      y.attn_norm = f32(b + "attn_norm.weight", D); y.ffn_norm = f32(b + "ffn_norm.weight", D);
      y.q_norm = f32(b + "attn_q_norm.weight", HD); y.k_norm = f32(b + "attn_k_norm.weight", HD);
    }
  }

  void load(const char* path, uint32_t ctx) {
    maxctx = ctx; g.open(path);
    weights.map = nullptr; weights.addr = 0; build();  // measure
    size_t total = used; weights = alloc(total, true); build();  // write
    munmap(g.map, g.size);
    kv = alloc((size_t)2 * NL * NKV * maxctx * HD * 2, false);
    act = alloc(64 << 10 << 4, true);  // 1 MiB of activations, carved below
    size_t o = 0; auto carve = [&](size_t n) { uint64_t a = act.addr + o; o += (n * 4 + 255) / 256 * 256; return a; };
    x = carve(D); q = carve(NH * HD); k = carve(NKV * HD); v = carve(NKV * HD); att = carve(NH * HD); ffn = carve(F); opart = carve(SPLITS * NH * HD); mlpart = carve(SPLITS * NH * 2); partial = carve(8 * D);
    host = alloc(NV * 4 + (maxctx + 8) * 4, true);
    logits_a = host.addr; logits = (float*)host.map; state_a = host.addr + NV * 4; state = (uint32_t*)(host.map + NV * 4);
    fprintf(stderr, "weights %.1f MiB, KV cache %.1f MiB (ctx %u)\n", total / 1048576.0, kv.size / 1048576.0, maxctx);
  }

  // Launch shape per matrix kind: threads per row, rows per thread group, workgroup size. Overridable for tuning:
  // OURS_CFG="q4k4096_1=32,2,256;q4k9728_1=..."
  struct Cfg { uint32_t tpr, nr, wg, ks = 1, rb = 1; };
  std::map<std::string, Cfg> cfg;
  void pipelines() {
    for (bool q6 : {false, true}) for (uint32_t K : {D, NH * HD, F}) for (int mode = 0; mode < 3; mode++) {
      if (q6 && mode == 2) continue;
      cfg[key(q6, K, mode)] = q6 ? Cfg{8, 2, 256} : Cfg{16, 2, 256};
    }
    // Tuned on this card with tools/tune_matvec.py (2026-12-11)
    cfg["q4k2560_0"] = {4, 1, 512}; cfg["q4k4096_1"] = {64, 4, 256}; cfg["q4k9728_1"] = {4, 1, 512};
    cfg["q4k2560_2"] = {8, 1, 128}; cfg["q6k2560_0"] = {4, 1, 128, 1, 2}; cfg["q6k9728_1"] = {8, 2, 256, 1, 2};
    cfg["q4k9728_1"] = {4, 1, 256, 2};  // K split in 2: halves the 38 KB LDS input, twice the workgroups
    if (const char* o = getenv("OURS_CFG")) {
      std::string s = o; size_t p = 0;
      while (p < s.size()) {
        size_t e = s.find(';', p); if (e == std::string::npos) e = s.size();
        std::string item = s.substr(p, e - p); size_t eq = item.find('=');
        Cfg c; if (eq == std::string::npos || sscanf(item.c_str() + eq + 1, "%u,%u,%u,%u,%u", &c.tpr, &c.nr, &c.wg, &c.ks, &c.rb) < 3) die("bad OURS_CFG");
        if (!cfg.count(item.substr(0, eq))) die("unknown OURS_CFG key");
        cfg[item.substr(0, eq)] = c; p = e + 1;
      }
    }
    for (auto& [k, c] : cfg) {
      int mode = k.back() - '0'; uint32_t K = std::stoul(k.substr(3, k.find('_') - 3));
      bool norm = mode != 1, dual = mode == 2, add = mode == 1;  // 0: norm in, 1: add out, 2: norm + dual silu
      P[k] = pipe(k.substr(0, 3) == "q6k" ? "matvec_q6k_t" + std::to_string(c.tpr) : "matvec_q4k_t" + std::to_string(c.tpr), {c.wg, K, 0, c.nr, norm, dual, add, c.ks, c.rb});
      if (c.ks > 1 && (mode != 1 || K % (256 * c.ks))) die(("K split only for add-out kinds with whole blocks: " + k).c_str());
    }
    P["embed"] = pipe("embed", {}); P["qk_rope"] = pipe("qk_rope", {}); P["add_partials"] = pipe("add_partials", {}); P["attn_split"] = pipe("attn_split", {SPLITS, maxctx / SPLITS}); P["attn_merge"] = pipe("attn_merge", {SPLITS}); P["argmax"] = pipe("argmax", {});
  }
  static std::string key(bool q6, uint32_t K, int mode) { return std::string(q6 ? "q6k" : "q4k") + std::to_string(K) + "_" + std::to_string(mode); }

  void barrier() {
    if (qp && !cur.empty()) { vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, stage.size() + 1); stage.push_back(cur); cur.clear(); }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
  void dispatch(const char* p, uint32_t groups, PC pc) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P[p]);
    cur += (cur.empty() ? "" : "+") + std::string(p);
    pc.a[7] = state_a;
    vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, groups, 1, 1);
  }
  // mode 0: out = W norm(in); 1: out += W in; 2: out = silu(W norm(in)) * (W2 norm(in))
  void mv(const Mat& m, int mode, uint64_t in, uint64_t normw, uint64_t out, const Mat* m2 = nullptr) {
    bool q6 = m.type == GGML_Q6_K; PC pc{};
    pc.a[0] = m.a0; pc.a[1] = m.a1; pc.a[2] = q6 ? m.a2 : (m2 ? m2->a0 : 0); pc.a[3] = m2 ? m2->a1 : 0;
    pc.a[4] = in; pc.a[5] = normw; pc.a[6] = out; pc.u0 = m.rows;
    std::string k = key(q6, m.K, mode); const Cfg& c = cfg[k]; uint32_t per = c.wg / c.tpr * c.nr * c.rb;
    if (m.rows % per) die(("rows not divisible for " + k).c_str());
    if (c.ks > 1) {  // partial sums, then fold them into the residual
      pc.a[6] = partial; dispatch(k.c_str(), m.rows / per * c.ks, pc); barrier();
      PC r{}; r.a[0] = partial; r.a[1] = out; r.u0 = m.rows; r.u1 = c.ks; dispatch("add_partials", (m.rows + 255) / 256, r);
    } else dispatch(k.c_str(), m.rows / per, pc);
  }

  void record(bool profile = false) {
    if (profile) { VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 512; VK(vkCreateQueryPool(dev, &qi, nullptr, &qp)); }
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VK(vkAllocateCommandBuffers(dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    VK(vkBeginCommandBuffer(cb, &bi));
    if (qp) { vkCmdResetQueryPool(cb, qp, 0, 512); }
    barrier();  // orders this token after the previous submission of the same buffer
    if (qp) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    PC e{}; e.a[0] = embd.a0; e.a[1] = embd.a1; e.a[2] = embd.a2; e.a[3] = x; dispatch("embed", 1, e); barrier();
    const uint64_t kvl = (uint64_t)NKV * maxctx * HD * 2;  // bytes of K (or V) per layer
    for (uint32_t l = 0; l < NL; l++) {
      const Layer& y = L[l];
      mv(y.q, 0, x, y.attn_norm, q); mv(y.k, 0, x, y.attn_norm, k); mv(y.v, 0, x, y.attn_norm, v); barrier();  // q/k/v overlap
      PC r{}; r.a[0] = q; r.a[1] = k; r.a[2] = v; r.a[3] = y.q_norm; r.a[4] = y.k_norm; r.a[5] = kv.addr + (2 * l) * kvl; r.a[6] = kv.addr + (2 * l + 1) * kvl; r.u0 = maxctx;
      dispatch("qk_rope", 48, r); barrier();
      PC a{}; a.a[0] = q; a.a[1] = r.a[5]; a.a[2] = r.a[6]; a.a[3] = opart; a.a[4] = mlpart; a.a[5] = att; a.u0 = maxctx;
      dispatch("attn_split", NKV * SPLITS, a); barrier();
      dispatch("attn_merge", NH, a); barrier();
      mv(y.o, 1, att, 0, x); barrier();
      mv(y.gate, 2, x, y.ffn_norm, ffn, &y.up); barrier();
      mv(y.down, 1, ffn, 0, x); barrier();
    }
    mv(embd, 0, x, out_norm, logits_a); barrier();  // tied embeddings: token_embd is also the LM head
    PC am{}; am.a[0] = logits_a; am.u0 = NV; dispatch("argmax", 1, am); barrier();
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
  }
  void feed(uint32_t token, uint32_t pos) { state[0] = token; state[1] = pos; state[2 + pos] = token; steps(1); }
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
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.subgroupSizeControl = VK_TRUE; f13.computeFullSubgroups = VK_TRUE;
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

int main(int argc, char** argv) {
  if (argc < 4) die("usage: ours check <model> <ref.bin> | ours bench <model> <n_prompt> <n_gen>");
  std::string exe = argv[0]; spvDir = exe.substr(0, exe.rfind('/') + 1) + "shaders";
  std::string cmd = argv[1];
  init_vulkan();
  Engine e; double t0 = now(); e.load(argv[2], 4096); e.pipelines(); e.record(cmd == "profile");
  fprintf(stderr, "loaded in %.2f s\n", now() - t0);

  if (cmd == "check") {
    FILE* f = fopen(argv[3], "rb"); if (!f) die("no ref file");
    int32_t n, nv; fread(&n, 4, 1, f); fread(&nv, 4, 1, f);
    std::vector<int32_t> toks(n); fread(toks.data(), 4, n, f);
    std::vector<float> ref((size_t)n * nv); fread(ref.data(), 4, ref.size(), f); fclose(f);
    int top1 = 0; double kl_sum = 0, kl_max = 0, maxdiff = 0;
    for (int i = 0; i < n; i++) {
      e.feed(toks[i], i);
      // One sequential copy out of VRAM: the CPU reads host-visible VRAM uncached, so many passes over it took 1.6 s per position.
      static std::vector<float> lo(NV); memcpy(lo.data(), e.logits, NV * 4);
      const float* r = &ref[(size_t)i * nv]; const float* o = lo.data();
      int ar = 0, ao = 0; double mr = -1e30, mo = -1e30;
      for (int v = 0; v < nv; v++) { if (r[v] > r[ar]) ar = v; if (o[v] > o[ao]) ao = v; mr = std::max(mr, (double)r[v]); mo = std::max(mo, (double)o[v]); maxdiff = std::max(maxdiff, (double)fabs(r[v] - o[v])); }
      double zr = 0, zo = 0; for (int v = 0; v < nv; v++) { zr += exp(r[v] - mr); zo += exp(o[v] - mo); }
      double kl = 0; for (int v = 0; v < nv; v++) { double lpr = r[v] - mr - log(zr), lpo = o[v] - mo - log(zo); kl += exp(lpr) * (lpr - lpo); }
      kl_sum += kl; kl_max = std::max(kl_max, kl); top1 += ar == ao;
      if ((int)e.state[0] != ao) fprintf(stderr, "pos %d: GPU argmax %u != CPU argmax %d\n", i, e.state[0], ao);
      if (i < 3 || ar != ao) fprintf(stderr, "pos %d: ref top %d (%.3f) ours %d (%.3f) KL %.5f\n", i, ar, r[ar], ao, o[ao], kl);
    }
    printf("{\"positions\": %d, \"top1_agree\": %.4f, \"mean_kl\": %.6f, \"max_kl\": %.6f, \"max_abs_logit_diff\": %.4f}\n", n, (double)top1 / n, kl_sum / n, kl_max, maxdiff);
  } else if (cmd == "profile") {  // ours profile <model> <n_prompt>: per-stage GPU time of one token, summed by kind
    uint32_t np = atoi(argv[3]);
    for (uint32_t i = 0; i < np; i++) e.feed(1000 + i, i);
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
  } else if (cmd == "bench") {
    uint32_t np = atoi(argv[3]), ng = atoi(argv[4]);
    for (uint32_t i = 0; i < np; i++) e.feed(1000 + i, i);  // v1 prefill = decode steps
    e.steps(4);  // warm-up generation
    double t = now(); e.steps(ng); double dt = now() - t;
    printf("{\"n_prompt\": %u, \"n_gen\": %u, \"seconds\": %.4f, \"tok_s\": %.2f, \"final_pos\": %u}\n", np, ng, dt, ng / dt, e.state[1]);
    t = now(); for (int i = 0; i < 16; i++) e.steps(1); fprintf(stderr, "one-at-a-time: %.2f ms/token\n", (now() - t) / 16 * 1e3);
  }
  return 0;
}
