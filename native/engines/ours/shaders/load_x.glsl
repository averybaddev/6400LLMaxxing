// Loads this workgroup's slice of the input vector (K / KS long) into LDS; optionally RMS-normalizes it (each workgroup
// redoes the 10-40 KB norm from cache; norm only with KS == 1).
// Q8: stores it as int8 per 32 values (absmax / 127 scale, as llama.cpp's q8_1) so the matvec can use dot4.
shared float red[16];
// NC > 1 (Q8 only): NC input columns, column c at a4 + c * K floats, each stored at offset c * XW / XD / X16.
const uint XW = K / KS / 4, XD = K / KS / 32, X16 = K / KS / 16;
layout(constant_id = 11) const uint GMAX = 8;  // max columns per LDS group (engine: 16 where the LDS fits)
const uint CPG = NC < GMAX ? NC : GMAX;  // columns per group in LDS: larger NC loops over groups (weights re-read)
#ifdef Q8
shared uvec4 xq4[CPG * XW / 4];  // 16 int8 values per uvec4 (the kernels read 16 consecutive positions at once)
shared float xd[CPG * XD];     // scale per 32 values
shared float xs16[CPG * X16];  // scale * sum of the 16 int8 values: the exact sum the dot4 path sees
#else
shared vec4 xs[K / KS / 4];
#endif
void load_x(uint64_t xa, uint64_t ga, uint slice, uint cg) {  // cg = first column of this group
  V4 X = V4(xa); uint tid = gl_LocalInvocationID.x; float ss = 0.0;
  const uint off = slice * (K / KS / 4);
#ifdef Q8
  if (PRE) {  // already quantized (quant_rows): a4 = int8 [NC][K], a5 = scales [NC][K/32], a8 = scale * sum per 16 [NC][K/16]
    U32 Qi = U32(pc.a4); F32 Di = F32(pc.a5), Si = F32(pc.a8);
    for (uint i = tid; i < CPG * XW; i += WG) xq4[i >> 2][i & 3] = Qi.v[min(cg + i / XW, NC - 1u) * (K / 4) + off + i % XW];
    for (uint i = tid; i < CPG * XD; i += WG) xd[i] = Di.v[min(cg + i / XD, NC - 1u) * (K / 32) + off / 8 + i % XD];
    for (uint i = tid; i < CPG * X16; i += WG) xs16[i] = Si.v[min(cg + i / X16, NC - 1u) * (K / 16) + off / 4 + i % X16];
  } else
  for (uint col = 0; col < CPG; col++) {
  const uint xo = (cg + col) * (K / 4);
  float sc = 1.0;
  if (IN_NORM) {
    ss = 0.0;
    for (uint i = tid; i < K / 4; i += WG) { vec4 v = X.v[xo + i]; ss += dot(v, v); }
    ss = subgroupAdd(ss);
    if (col > 0) barrier();  // every thread has read the previous column's red[]
    if (subgroupElect()) red[gl_SubgroupID] = ss;
    barrier();
    float tot = 0.0; for (uint s = 0; s < gl_NumSubgroups; s++) tot += red[s];
    sc = inversesqrt(tot / float(K) + pc.f0);
  }
  V4 G = V4(ga);
  // 8 consecutive lanes hold one 32-value block; K / KS / 4 is a multiple of 8, so whole clusters leave the loop together.
  for (uint i = tid; i < K / KS / 4; i += WG) {
    vec4 v = X.v[xo + off + i];
    if (IN_NORM) v *= sc * G.v[i];
    vec4 a = abs(v);
    float d = subgroupClusteredMax(max(max(a.x, a.y), max(a.z, a.w)), 8) / 127.0;
    ivec4 q = ivec4(round(v * (d > 0.0 ? 1.0 / d : 0.0)));
    xq4[(col * XW + i) >> 2][i & 3] = uint(q.x & 0xFF) | (uint(q.y & 0xFF) << 8) | (uint(q.z & 0xFF) << 16) | (uint(q.w & 0xFF) << 24);
    int s = subgroupClusteredAdd(q.x + q.y + q.z + q.w, 4);
    if ((i & 3u) == 0u) xs16[col * X16 + (i >> 2)] = d * float(s);
    if ((i & 7u) == 0u) xd[col * XD + (i >> 3)] = d;
  }
  }
#else
  for (uint i = tid; i < K / KS / 4; i += WG) { vec4 v = X.v[off + i]; xs[i] = v; ss += dot(v, v); }
  if (IN_NORM) {
    ss = subgroupAdd(ss);
    if (subgroupElect()) red[gl_SubgroupID] = ss;
    barrier();
    float tot = 0.0; for (uint s = 0; s < gl_NumSubgroups; s++) tot += red[s];
    float sc = inversesqrt(tot / float(K) + pc.f0);
    V4 G = V4(ga);
    for (uint i = tid; i < K / 4; i += WG) xs[i] *= sc * G.v[i];
  }
#endif
  barrier();
}
