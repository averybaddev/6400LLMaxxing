// Loads this workgroup's slice of the input vector (K / KS long) into LDS; optionally RMS-normalizes it (each workgroup
// redoes the 10-40 KB norm from cache; norm only with KS == 1).
// Q8: stores it as int8 per 32 values (absmax / 127 scale, as llama.cpp's q8_1) so the matvec can use dot4.
shared float red[16];
#ifdef Q8
shared uint xq[K / KS / 4];      // 4 int8 values per uint
shared float xd[K / KS / 32];    // scale per 32 values
shared float xs16[K / KS / 16];  // scale * sum of the 16 int8 values: the exact sum the dot4 path sees
#else
shared vec4 xs[K / KS / 4];
#endif
void load_x(uint64_t xa, uint64_t ga, uint slice) {
  V4 X = V4(xa); uint tid = gl_LocalInvocationID.x; float ss = 0.0;
  const uint off = slice * (K / KS / 4);
#ifdef Q8
  float sc = 1.0;
  if (IN_NORM) {
    for (uint i = tid; i < K / 4; i += WG) { vec4 v = X.v[i]; ss += dot(v, v); }
    ss = subgroupAdd(ss);
    if (subgroupElect()) red[gl_SubgroupID] = ss;
    barrier();
    float tot = 0.0; for (uint s = 0; s < gl_NumSubgroups; s++) tot += red[s];
    sc = inversesqrt(tot / float(K) + pc.f0);
  }
  V4 G = V4(ga);
  // 8 consecutive lanes hold one 32-value block; K / KS / 4 is a multiple of 8, so whole clusters leave the loop together.
  for (uint i = tid; i < K / KS / 4; i += WG) {
    vec4 v = X.v[off + i];
    if (IN_NORM) v *= sc * G.v[i];
    vec4 a = abs(v);
    float d = subgroupClusteredMax(max(max(a.x, a.y), max(a.z, a.w)), 8) / 127.0;
    ivec4 q = ivec4(round(v * (d > 0.0 ? 1.0 / d : 0.0)));
    xq[i] = uint(q.x & 0xFF) | (uint(q.y & 0xFF) << 8) | (uint(q.z & 0xFF) << 16) | (uint(q.w & 0xFF) << 24);
    int s = subgroupClusteredAdd(q.x + q.y + q.z + q.w, 4);
    if ((i & 3u) == 0u) xs16[i >> 2] = d * float(s);
    if ((i & 7u) == 0u) xd[i >> 3] = d;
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
