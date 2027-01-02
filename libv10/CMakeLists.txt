# libv10 -- Vega 10 (MI25, gfx900, wave64) kernel library for Radiance.
#
# Built in-tree when RAD_GPU_TARGETS includes gfx900, or standalone against an installed radiance:
#   cmake -S libv10 -B build -DCMAKE_PREFIX_PATH=/opt/radiance -DRAD_GPU_TARGETS=gfx900
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libv10 LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(V10_GPU_TARGETS "^gfx900")
if(NOT V10_GPU_TARGETS)
  message(STATUS "libv10: Vega 10 (gfx900) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(V10_HIP_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemma4_fused.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_had_quant_i8g.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_quant_fp8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_fp8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_attn_paged.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_attn_dense.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gdn_prefill.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gdn_decode.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_w4a8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_w8a8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_mxfp4.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_iqr.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_logits_vocab.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_logits_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_w2a8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gemm_bias_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_vocab_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_collectives.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_moe.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_audio_misc.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/v10_gen_ops.hip
)

set(V10_DECL_SRCS
  v10_rows.cpp
  v10_shapes.cpp
  v10_iqr_layout.cpp
)

rad_add_plugin(libv10 kernels
  SOURCES     ${V10_DECL_SRCS}
  HIP_SOURCES ${V10_HIP_SRCS}
  GPU_TARGETS ${V10_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

target_include_directories(libv10 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)

string(REPLACE ";" " " V10_BUILD_TARGET "${V10_GPU_TARGETS}")
target_compile_definitions(libv10 PRIVATE V10_BUILD_TARGET="${V10_BUILD_TARGET}")
set_target_properties(libv10 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
