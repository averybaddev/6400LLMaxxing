// KV cache access (per layer, K and V alike). f16: [heads][ctx][KVHD] halves. KV8: int8 [heads][ctx][KVHD], then f16 scales
// [heads][ctx][KVHD / 32] (absmax / 127 per 32 dims) right after the int8 block. row = head * ctx + position. NKVH = number of KV heads.
layout(constant_id = 9) const bool KV8 = false;
layout(constant_id = 11) const uint KVHD = 128;  // head dim
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U2 { uvec2 v[]; };
uint pk8(uint w, uint i, float sc) {  // bytes 2i, 2i+1 of w (signed int8) as two packed halves times sc
  return packHalf2x16(vec2(bitfieldExtract(int(w), int(16 * i), 8), bitfieldExtract(int(w), int(16 * i + 8), 8)) * sc);
}
float kvscale(uint64_t base, uint ctx, uint nkvh, uint row, uint grp) { return float(F16(base + uint64_t(nkvh) * ctx * KVHD).v[row * (KVHD / 32) + grp]); }
uvec4 kload(uint64_t base, uint ctx, uint nkvh, uint row, uint i) {  // dims 8i .. 8i+7 as 8 packed halves
  if (!KV8) return U4(base).v[row * (KVHD / 8) + i];
  uvec2 w = U2(base).v[row * (KVHD / 8) + i]; float sc = kvscale(base, ctx, nkvh, row, i / 4);
  return uvec4(pk8(w.x, 0, sc), pk8(w.x, 1, sc), pk8(w.y, 0, sc), pk8(w.y, 1, sc));
}
uint vload(uint64_t base, uint ctx, uint nkvh, uint row, uint d2) {  // dims 2 d2, 2 d2 + 1 as 2 packed halves
  if (!KV8) return U32(base).v[row * (KVHD / 2) + d2];
  return pk8(U32(base).v[row * (KVHD / 4) + d2 / 2], d2 & 1u, kvscale(base, ctx, nkvh, row, d2 / 16));
}
// Float loaders for the decode kernel: dims 8i .. 8i+7 as two vec4 (scale NOT applied: returned in sc, so the caller can
// scale the 8-dim score piece once); V dims 2 d2, 2 d2 + 1 with the scale applied.
vec4 i8x4(uint w) { return vec4(ivec4(bitfieldExtract(int(w), 0, 8), bitfieldExtract(int(w), 8, 8), bitfieldExtract(int(w), 16, 8), bitfieldExtract(int(w), 24, 8))); }
void kloadf(uint64_t base, uint ctx, uint nkvh, uint row, uint i, out vec4 k0, out vec4 k1, out float sc) {
  if (!KV8) { uvec4 u = U4(base).v[row * (KVHD / 8) + i]; k0 = vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y)); k1 = vec4(unpackHalf2x16(u.z), unpackHalf2x16(u.w)); sc = 1.0; return; }
  uvec2 w = U2(base).v[row * (KVHD / 8) + i]; k0 = i8x4(w.x); k1 = i8x4(w.y); sc = kvscale(base, ctx, nkvh, row, i / 4);
}
vec2 vloadf(uint64_t base, uint ctx, uint nkvh, uint row, uint d2) {
  if (!KV8) return unpackHalf2x16(U32(base).v[row * (KVHD / 2) + d2]);
  uint w = U32(base).v[row * (KVHD / 4) + d2 / 2] >> (16 * (d2 & 1u));
  return vec2(bitfieldExtract(int(w), 0, 8), bitfieldExtract(int(w), 8, 8)) * kvscale(base, ctx, nkvh, row, d2 / 16);
}
// Writer: 32 consecutive lanes hold the 32 dims of one scale group (lane d = dim). All lanes of the subgroup must call it.
void kvstore(uint64_t base, uint ctx, uint nkvh, uint row, uint d, float y) {
  if (!KV8) { F16(base).v[row * KVHD + d] = float16_t(y); return; }
  float sc = subgroupClusteredMax(abs(y), 32) / 127.0;
  int q = int(round(y * (sc > 0.0 ? 1.0 / sc : 0.0)));
  uint w = subgroupClusteredOr(uint(q & 0xFF) << (8 * (d & 3u)), 4);
  if ((d & 3u) == 0u) U32(base).v[row * (KVHD / 4) + d / 4] = w;
  if ((d & 31u) == 0u) F16(base + uint64_t(nkvh) * ctx * KVHD).v[row * (KVHD / 32) + d / 32] = float16_t(sc);
}
