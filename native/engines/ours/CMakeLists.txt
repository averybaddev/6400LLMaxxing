set(SPV)
foreach(s matvec_q4k matvec_q6k embed qk_rope attn_split attn_merge add_partials argmax checksum)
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
endforeach()
# Q1_0 / Q2_0 matvec (int8 input only)
foreach(t 4 8 16 32 64)
  foreach(q 1 2)
    set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/matvec_q${q}0_t${t}.spv)
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
      COMMAND glslc --target-env=vulkan1.3 -O -DTPR=${t}u -DQT=${q} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/matvec_lowbit.comp -o ${out}
      DEPENDS shaders/matvec_lowbit.comp ${inc})
    list(APPEND SPV ${out})
  endforeach()
endforeach()
add_custom_target(ours_shaders ALL DEPENDS ${SPV})
add_executable(ours ours.cpp)
target_compile_options(ours PRIVATE -O2 -Wall)
target_link_libraries(ours Vulkan::Vulkan)
add_dependencies(ours ours_shaders)
