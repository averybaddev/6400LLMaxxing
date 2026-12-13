#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_basic : require
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
// a0..a8: buffer addresses (a7 is always the state buffer: [0] token, [1] pos, [2 + p] token at position p),
// u0..u3: small ints, f0/f1: floats (f0 = RMS norm epsilon wherever a norm is applied).
layout(push_constant) uniform PC { uint64_t a0, a1, a2, a3, a4, a5, a6, a7, a8; uint u0, u1, u2, u3; float f0, f1; } pc;
vec4 b4(uint u) { return vec4(u & 0xFFu, (u >> 8) & 0xFFu, (u >> 16) & 0xFFu, u >> 24); }
// Server slots, paged KV pool: the cache holds pool cells; position p of slot s lives in cell PT[s][p >> PGB] << PGB | p % 2^PGB.
// State words (a7) from XO: [XO] current slot; [XO + 1 + 3t ..] row t of a multi-slot pass (token, pos, slot); [XO + 49 ..] page
// tables [slot][NPMAX]. MULTI: each row of the pass is its own sequence (token, position and slot from the row table).
layout(constant_id = 20) const uint XO = 0;
layout(constant_id = 21) const uint NPMAX = 1;
layout(constant_id = 22) const uint PGB = 8;
layout(constant_id = 23) const bool MULTI = false;
uint st_slot(uint t) { return MULTI ? U32(pc.a7).v[XO + 3u + 3u * t] : U32(pc.a7).v[XO]; }
uint st_pos(uint t) { return MULTI ? U32(pc.a7).v[XO + 2u + 3u * t] : U32(pc.a7).v[1] + t; }
uint cell(uint s, uint p) { return (U32(pc.a7).v[XO + 49u + s * NPMAX + (p >> PGB)] << PGB) | (p & ((1u << PGB) - 1u)); }
