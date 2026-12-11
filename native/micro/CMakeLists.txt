cmake_minimum_required(VERSION 3.20)
project(rx6400_micro CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Vulkan REQUIRED)
set(SPV)
foreach(s read write copy fp32 fp16 dot4)
  set(out ${CMAKE_CURRENT_BINARY_DIR}/shaders/${s}.spv)
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
    COMMAND glslc --target-env=vulkan1.3 -O ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${s}.comp -o ${out}
    DEPENDS shaders/${s}.comp shaders/common.glsl)
  list(APPEND SPV ${out})
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV})
add_executable(vkmicro vkmicro.cpp)
target_compile_options(vkmicro PRIVATE -O2 -Wall)
target_link_libraries(vkmicro Vulkan::Vulkan)
