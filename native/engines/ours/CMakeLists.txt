set(SPV)
foreach(s matvec_q4k matvec_q6k embed qk_rope attn_split attn_merge add_partials argmax checksum quant_rows attn_prefill attn_dec gdn_conv gdn_step gdn_prep gdn_scan norm_add ple_comb softcap)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/${s}.spv)
  file(GLOB inc ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl)
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
    COMMAND glslc --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${s}.comp -o ${out}
    DEPENDS shaders/${s}.comp ${inc})
  list(APPEND SPV ${out})
endforeach()
# Threads-per-row variants of the matvec kernels (a compile-time constant), picked per matrix shape at load time.
foreach(t 4 8 16 32 64)
  foreach(k q4k q6k)
    set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/matvec_${k}_t${t}.spv)
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
      COMMAND glslc --target-env=vulkan1.3 -O -DTPR=${t}u ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matvec_${k}.comp -o ${out}
      DEPENDS shaders/matvec_${k}.comp ${inc})
    list(APPEND SPV ${out})
    set(out8 ${CMAKE_CURRENT_BINARY_DIR}/shaders/matvec_${k}_t${t}_q8.spv)  # int8 input + dot4 variant
    add_custom_command(OUTPUT ${out8}
      COMMAND glslc --target-env=vulkan1.3 -O -DTPR=${t}u -DQ8 ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matvec_${k}.comp -o ${out8}
      DEPENDS shaders/matvec_${k}.comp ${inc} ${out})
    list(APPEND SPV ${out8})
  endforeach()
  # Q5_K: the Q4_K kernel with the fifth bits (-DQ5K)
  foreach(v "" "_q8")
    set(out5 ${CMAKE_CURRENT_BINARY_DIR}/shaders/matvec_q5k_t${t}${v}.spv)
    if(v STREQUAL "_q8")
      set(q8flag -DQ8)
    else()
      set(q8flag "")
    endif()
    add_custom_command(OUTPUT ${out5}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
      COMMAND glslc --target-env=vulkan1.3 -O -DTPR=${t}u -DQ5K ${q8flag} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matvec_q4k.comp -o ${out5}
      DEPENDS shaders/matvec_q4k.comp ${inc})
    list(APPEND SPV ${out5})
  endforeach()
endforeach()
# prefill GEMM per weight type
foreach(q q4k:4 q6k:6 q3k:3 q10:1 q20:2 q40:5 q80:8 q5k:7)
  string(REPLACE ":" ";" qq ${q})
  list(GET qq 0 name)
  list(GET qq 1 qt)
  foreach(tile 4x4 4x8 8x4 8x8)  # threads' output micro-tile TM x TN
    string(REPLACE "x" ";" tt ${tile})
    list(GET tt 0 tm)
    list(GET tt 1 tn)
    set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/gemm_${name}_${tile}.spv)
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
      COMMAND glslc --target-env=vulkan1.3 -O -DQT=${qt} -DTM=${tm} -DTN=${tn} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm.comp -o ${out}
      DEPENDS shaders/gemm.comp ${inc})
    list(APPEND SPV ${out})
  endforeach()
endforeach()
# Gemma 4 decode attention, per head dim (subgroup cluster sizes are compile-time)
foreach(kh 256 512)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/attn_pf_${kh}.spv)  # prompt attention (Gemma 4, Qwen3.5)
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
    COMMAND glslc --target-env=vulkan1.3 -O -DKH=${kh} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/attn_pf.comp -o ${out}
    DEPENDS shaders/attn_pf.comp ${inc})
  list(APPEND SPV ${out})
  set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/attn_g_${kh}.spv)
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
    COMMAND glslc --target-env=vulkan1.3 -O -DKH=${kh} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/attn_g.comp -o ${out}
    DEPENDS shaders/attn_g.comp ${inc})
  list(APPEND SPV ${out})
endforeach()
# Q1_0 / Q2_0 / Q4_0 / Q8_0 matvec (int8 input only)
foreach(t 4 8 16 32 64)
  foreach(q 1 2 4 8)
    set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/matvec_q${q}0_t${t}.spv)
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
      COMMAND glslc --target-env=vulkan1.3 -O -DTPR=${t}u -DQT=${q} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matvec_lowbit.comp -o ${out}
      DEPENDS shaders/matvec_lowbit.comp ${inc})
    list(APPEND SPV ${out})
  endforeach()
  # Q3_K matvec (int8 input only; named like the int8 variants of the other k-quants)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/matvec_q3k_t${t}_q8.spv)
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
    COMMAND glslc --target-env=vulkan1.3 -O -DTPR=${t}u ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matvec_q3k.comp -o ${out}
    DEPENDS shaders/matvec_q3k.comp ${inc})
  list(APPEND SPV ${out})
endforeach()
add_custom_target(ours_shaders ALL DEPENDS ${SPV})
add_executable(ours ours.cpp)
target_compile_options(ours PRIVATE -O2 -Wall)
target_link_libraries(ours Vulkan::Vulkan)
add_dependencies(ours ours_shaders)
# OpenAI-compatible server (Step 5): same engine + libllama (tokenizer, chat template) + cpp-httplib, from the baseline checkout
set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../llamacpp)
if(EXISTS ${LLAMA_DIR}/build/bin/libllama-common.so AND EXISTS ${LLAMA_DIR}/src/vendor/cpp-httplib/httplib.cpp)
  add_executable(ours-server ours.cpp ${LLAMA_DIR}/src/vendor/cpp-httplib/httplib.cpp)
  target_compile_definitions(ours-server PRIVATE OURS_SERVER)
  target_compile_options(ours-server PRIVATE -O2)
  target_include_directories(ours-server PRIVATE ${LLAMA_DIR}/src/include ${LLAMA_DIR}/src/common ${LLAMA_DIR}/src/ggml/include ${LLAMA_DIR}/src/vendor/cpp-httplib ${LLAMA_DIR}/src/vendor ${LLAMA_DIR}/src/tools/mtmd)
  target_link_libraries(ours-server Vulkan::Vulkan ${LLAMA_DIR}/build/bin/libllama-common.so ${LLAMA_DIR}/build/bin/libllama.so ${LLAMA_DIR}/build/bin/libmtmd.so pthread)
  set_target_properties(ours-server PROPERTIES BUILD_RPATH ${LLAMA_DIR}/build/bin)
  add_dependencies(ours-server ours_shaders)
else()
  message(WARNING "ours-server skipped: no built llama.cpp in ${LLAMA_DIR} (clone it into src/ and run build.sh; see README, Quick start). Only ours is built.")
endif()
