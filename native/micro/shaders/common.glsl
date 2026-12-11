layout(local_size_x_id=0) in;   // workgroup size set by spec constant
layout(push_constant) uniform P { uint n; uint iters; } p;
