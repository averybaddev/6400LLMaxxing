// Loads this workgroup's slice of the input vector (K / KS long) into LDS; optionally RMS-normalizes it (each workgroup
// redoes the 10-40 KB norm from cache; norm only with KS == 1).
shared vec4 xs[K / KS / 4];
shared float red[16];
void load_x(uint64_t xa, uint64_t ga, uint slice) {
  V4 X = V4(xa); uint tid = gl_LocalInvocationID.x; float ss = 0.0;
  const uint off = slice * (K / KS / 4);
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
  barrier();
}
