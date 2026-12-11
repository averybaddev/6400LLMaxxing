// Step 0 microbenchmarks for the RX 6400 only: VRAM bandwidth, cache-size sweep, FP32 / packed FP16 / int8 dot4 throughput.
// Usage: vkmicro <shader_dir> [out.json]
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)

static VkDevice dev; static VkPhysicalDevice phys; static VkQueue queue; static uint32_t qfam;
static VkCommandPool pool; static VkQueryPool qpool; static double tsPeriodNs;
static VkDescriptorSetLayout dsl; static VkPipelineLayout pl; static VkDescriptorPool dpool; static VkDescriptorSet ds;
static std::string shaderDir; static double lastWall;

struct Buf { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; };

static Buf makeBuf(VkDeviceSize size) {
  Buf r{}; r.size = size;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = size;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VK(vkCreateBuffer(dev, &bi, nullptr, &r.b));
  VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, r.b, &req);
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)  // pure device-local (not host-visible BAR) VRAM
    if ((req.memoryTypeBits & (1u << i)) && mp.memoryTypes[i].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { type = i; break; }
  if (type == UINT32_MAX) { fprintf(stderr, "no device-local memory type\n"); exit(1); }
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = req.size; ai.memoryTypeIndex = type;
  VK(vkAllocateMemory(dev, &ai, nullptr, &r.m)); VK(vkBindBufferMemory(dev, r.b, r.m, 0));
  return r;
}

static VkPipeline makePipe(const char* name, uint32_t wg, uint32_t wave) {
  std::ifstream f(shaderDir + "/" + name + ".spv", std::ios::binary);
  if (!f) { fprintf(stderr, "missing shader %s\n", name); exit(1); }
  std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
  VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize = code.size(); si.pCode = (uint32_t*)code.data();
  VkShaderModule sm; VK(vkCreateShaderModule(dev, &si, nullptr, &sm));
  VkSpecializationMapEntry me{0, 0, 4}; VkSpecializationInfo spec{1, &me, 4, &wg};
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo ss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; ss.requiredSubgroupSize = wave;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &ss, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &spec};
  ci.layout = pl;
  VkPipeline p; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
  vkDestroyShaderModule(dev, sm, nullptr);
  return p;
}

// Runs one dispatch, returns GPU time in seconds (timestamps around the dispatch only).
static double run(VkPipeline p, uint32_t groups, uint32_t n, uint32_t iters, uint32_t dispatches = 1) {
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(cb, &bi));
  vkCmdResetQueryPool(cb, qpool, 0, 2);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
  uint32_t pc[2] = {n, iters}; vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
  for (uint32_t d = 0; d < dispatches; d++) vkCmdDispatch(cb, groups, 1, 1);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
  VK(vkEndCommandBuffer(cb));
  VkSubmitInfo s{VK_STRUCTURE_TYPE_SUBMIT_INFO}; s.commandBufferCount = 1; s.pCommandBuffers = &cb;
  auto w0 = std::chrono::steady_clock::now();
  VK(vkQueueSubmit(queue, 1, &s, VK_NULL_HANDLE)); VK(vkQueueWaitIdle(queue));
  lastWall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  uint64_t t[2]; VK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  vkFreeCommandBuffers(dev, pool, 1, &cb);
  return (t[1] - t[0]) * tsPeriodNs * 1e-9;
}

struct Stat { double best, median, worst; };
static Stat rep(VkPipeline p, uint32_t groups, uint32_t n, uint32_t iters, int reps = 7, uint32_t dispatches = 1) {
  run(p, groups, n, iters, dispatches);  // warm-up (also ramps clocks)
  std::vector<double> v; for (int i = 0; i < reps; i++) v.push_back(run(p, groups, n, iters, dispatches));
  std::sort(v.begin(), v.end()); return {v.front(), v[v.size() / 2], v.back()};
}

static std::string sysfs(const std::string& path) {
  std::ifstream f(path); std::string s, line; while (std::getline(f, line)) s += (s.empty() ? "" : " | ") + line; return s;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: vkmicro <shader_dir> [out.json]\n"); return 1; }
  shaderDir = argv[1]; const char* out = argc > 2 ? argv[2] : nullptr;

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
  VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
  std::vector<VkPhysicalDevice> pds(nd); vkEnumeratePhysicalDevices(inst, &nd, pds.data());
  VkPhysicalDeviceProperties props{};
  for (auto d : pds) { vkGetPhysicalDeviceProperties(d, &props); if (strstr(props.deviceName, "RX 6400")) { phys = d; break; } }
  if (!phys) { fprintf(stderr, "RX 6400 not found\n"); return 1; }  // single target by design
  tsPeriodNs = props.limits.timestampPeriod;

  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
  for (qfam = 0; qfam < nq; qfam++) if ((qf[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[qfam].timestampValidBits) break;

  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
  vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
  double vramTotal = 0, vramBudget = 0, vramUsed = 0;
  for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++)
    if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      vramTotal = mp2.memoryProperties.memoryHeaps[i].size / 1048576.0; vramBudget = budget.heapBudget[i] / 1048576.0; vramUsed = budget.heapUsage[i] / 1048576.0; break;
    }

  float prio = 1; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.subgroupSizeControl = VK_TRUE; f13.computeFullSubgroups = VK_TRUE; f13.shaderIntegerDotProduct = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.shaderFloat16 = VK_TRUE; f12.hostQueryReset = VK_TRUE;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f12}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  VK(vkCreateDevice(phys, &dci, nullptr, &dev)); vkGetDeviceQueue(dev, qfam, 0, &queue);

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = qfam; VK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 2; VK(vkCreateQueryPool(dev, &qpi, nullptr, &qpool));

  VkDescriptorSetLayoutBinding bnd[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 2; dli.pBindings = bnd; VK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
  VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps; VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool));
  VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl}; VK(vkAllocateDescriptorSets(dev, &dsa, &ds));

  // Two 512 MiB buffers: far beyond the 16 MB Infinity Cache, and fits beside a loaded lane model.
  const VkDeviceSize BUF = 512ull << 20;
  Buf A = makeBuf(BUF), B = makeBuf(BUF);
  VkDescriptorBufferInfo dbi[2] = {{A.b, 0, VK_WHOLE_SIZE}, {B.b, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet w[2] = {};
  for (int i = 0; i < 2; i++) { w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &dbi[i]; }
  vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);

  const std::string card = "/sys/class/drm/card1/device/";  // RX 6400 is card1 on this server
  std::string hw = card + "hwmon/";
  for (auto& e : std::filesystem::directory_iterator(hw)) { hw = e.path().string() + "/"; break; }  // hwmonN number changes per boot
  std::string sclkBefore = sysfs(card + "pp_dpm_sclk"), mclkBefore = sysfs(card + "pp_dpm_mclk");

  FILE* js = out ? fopen(out, "w") : stdout;
  fprintf(js, "{\n  \"device\": \"%s\", \"driver_version\": %u, \"timestamp_period_ns\": %.3f,\n", props.deviceName, props.driverVersion, tsPeriodNs);
  fprintf(js, "  \"vram_mib\": {\"total\": %.0f, \"budget\": %.0f, \"used_by_process\": %.0f, \"sysfs_used\": %s},\n", vramTotal, vramBudget, vramUsed, sysfs(card + "mem_info_vram_used").c_str());
  fprintf(js, "  \"perf_level\": \"%s\", \"power_cap_uw\": \"%s\", \"temp_mC_before\": \"%s\",\n", sysfs(card + "power_dpm_force_performance_level").c_str(), sysfs(hw + "power1_cap").c_str(), sysfs(hw + "temp1_input").c_str());
  fprintf(js, "  \"sclk_before\": \"%s\", \"mclk_before\": \"%s\",\n", sclkBefore.c_str(), mclkBefore.c_str());

  if (getenv("VKMICRO_CLOCKCHECK")) {  // GPU timestamps vs. wall clock on a long dispatch
    VkPipeline f = makePipe("fp32", 256, 32);
    for (uint32_t it : {1u << 16, 1u << 18}) { double g = run(f, 768, 0, it); fprintf(stderr, "iters %u gpu %.4f s wall %.4f s -> %.3f TFLOPS(wall)\n", it, g, lastWall, 768 * 256.0 * it * 32 / lastWall / 1e12); }
    return 0;
  }
  const uint32_t n16 = BUF / 16;  // uvec4 elements
  for (uint32_t wave : {32u, 64u}) {
    VkPipeline pr = makePipe("read", 256, wave), pw = makePipe("write", 256, wave), pc = makePipe("copy", 256, wave);
    fprintf(js, "  \"wave%u\": {\n    \"bandwidth_GBps\": {\n", wave);
    for (uint32_t groups : {96u, 192u, 384u, 768u, 1536u}) {
      Stat r = rep(pr, groups, n16, 1), wr = rep(pw, groups, n16, 1), c = rep(pc, groups, n16, 1);
      fprintf(js, "      \"groups%u\": {\"read\": [%.1f, %.1f, %.1f], \"write\": [%.1f, %.1f, %.1f], \"copy\": [%.1f, %.1f, %.1f]}%s\n", groups,
              BUF / r.best / 1e9, BUF / r.median / 1e9, BUF / r.worst / 1e9, BUF / wr.best / 1e9, BUF / wr.median / 1e9, BUF / wr.worst / 1e9,
              2 * BUF / c.best / 1e9, 2 * BUF / c.median / 1e9, 2 * BUF / c.worst / 1e9, groups == 1536 ? "" : ",");
    }
    fprintf(js, "    },\n    \"read_sweep_GBps\": {");  // working set vs. read bandwidth: knee shows the Infinity Cache size
    bool first = true;
    for (uint64_t kib = 256; kib <= (512u << 10); kib *= 2) {
      // One pass per dispatch: a loop inside the shader lets each wave re-read its own small slice, which fakes cache hits.
      uint32_t n = kib * 1024 / 16, iters = std::max<uint64_t>(1, (1ull << 30) / (kib * 1024));
      uint32_t groups = std::min<uint32_t>(768, std::max<uint32_t>(1, n / 256));
      Stat r = rep(pr, groups, n, 1, 5, iters);
      fprintf(js, "%s\"%lluKiB\": %.1f", first ? "" : ", ", (unsigned long long)kib, (double)kib * 1024 * iters / r.median / 1e9); first = false;
    }
    fprintf(js, "},\n");
    VkPipeline f32 = makePipe("fp32", 256, wave), f16 = makePipe("fp16", 256, wave), d4 = makePipe("dot4", 256, wave);
    const uint32_t G = 12 * 64, IT = 4096; double threads = G * 256.0;  // 12 CUs, plenty of waves each
    Stat a = rep(f32, G, 0, IT), b = rep(f16, G, 0, IT), c = rep(d4, G, 0, IT);
    fprintf(js, "    \"compute_TOPS\": {\"fp32_fma\": %.3f, \"fp16_packed_fma\": %.3f, \"int8_dot4\": %.3f}\n  },\n",
            threads * IT * 32 / a.median / 1e12, threads * IT * 64 / b.median / 1e12, threads * IT * 128 / c.median / 1e12);
    for (auto p : {pr, pw, pc, f32, f16, d4}) vkDestroyPipeline(dev, p, nullptr);
  }
  fprintf(js, "  \"sclk_after\": \"%s\", \"temp_mC_after\": \"%s\"\n}\n", sysfs(card + "pp_dpm_sclk").c_str(), sysfs(hw + "temp1_input").c_str());
  if (out) fclose(js);
  vkDeviceWaitIdle(dev);
  return 0;
}
