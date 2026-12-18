# Cambricon MLU provider.
#
# Registers a PrivateUse1 backend named "mlu": the runtime, the kernel host
# integration and the BANG C device code all live under this directory, so no
# InfiniTrain source file is modified. BANG C sources are compiled by cncc with
# a custom command; host sources are ordinary C++ compiled by the selected host
# compiler.

find_program(CNCC_EXECUTABLE cncc HINTS "${NEUWARE_HOME}/bin" REQUIRED)
find_library(CNRT_LIBRARY cnrt HINTS "${NEUWARE_HOME}/lib64" REQUIRED)

# CNNL ships separately from the base Neuware image. When it is missing the
# provider retains the host GEMM fallback and does not compile the CNNL matmul path.
option(INFINITRAIN_MLU_WITH_CNNL "Enable the CNNL handle and BF16 linear matmul" ON)
if(INFINITRAIN_MLU_WITH_CNNL)
  find_library(CNNL_LIBRARY cnnl HINTS "${NEUWARE_HOME}/lib64")
  if(NOT CNNL_LIBRARY OR NOT EXISTS "${NEUWARE_HOME}/include/cnnl.h")
    message(WARNING
      "CNNL was not found under ${NEUWARE_HOME}; configuring without BLAS "
      "handle support. Install CNNL and reconfigure to enable it.")
    set(INFINITRAIN_MLU_WITH_CNNL OFF)
  endif()
endif()

# CNCL: the Cambricon collective communication library (the MLU analogue of
# NCCL). When present, the CnclImpl in src/core/ccl/ is compiled and registered
# as the kPrivateUse1 CCL backend, enabling single-process multi-card DP via
# the framework's ProcessGroup / DDP path. When absent the build still produces
# a working single-card runtime.
option(INFINITRAIN_MLU_WITH_CNCL "Compile the CNCL collective communication backend" ON)
if(INFINITRAIN_MLU_WITH_CNCL)
  find_library(CNCL_LIBRARY cncl HINTS "${NEUWARE_HOME}/lib64")
  if(NOT CNCL_LIBRARY OR NOT EXISTS "${NEUWARE_HOME}/include/cncl.h")
    message(WARNING
      "CNCL was not found under ${NEUWARE_HOME}; configuring without "
      "multi-card collective support. Install CNCL and reconfigure to "
      "enable data parallelism.")
    set(INFINITRAIN_MLU_WITH_CNCL OFF)
  endif()
endif()

# BANG C target architecture; empty lets cncc use its default.
set(MLU_ARCH "" CACHE STRING "BANG C target arch, for example mtp_592")

# ------------------------------------------------------------------------------
# Runtime, registration entry and kernel host integration (host compiler)
# ------------------------------------------------------------------------------
set(MLU_BACKEND_SOURCES
  src/backend.cc
  src/runtime/mlu_runtime_common.cc
  src/runtime/mlu_guard_impl.cc
  src/core/ccl/cncl_common.cc
  src/core/ccl/cncl_impl.cc
  src/kernels/no_op.cc
  src/kernels/fill.cc
  src/kernels/cast.cc
  src/kernels/accumulate_grad.cc
  src/kernels/elementwise.cc
  src/kernels/embedding.cc
  src/kernels/layernorm.cc
  src/kernels/softmax.cc
  src/kernels/cross_entropy.cc
  src/kernels/routing.cc
  src/kernels/axis.cc
  src/kernels/transform.cc
  src/kernels/split.cc
  src/kernels/reduction.cc
  src/kernels/gather.cc
  src/kernels/vocab_parallel_cross_entropy.cc
  src/kernels/concat.cc
  src/kernels/linear.cc
)

# linear.cc 的 GEMM 目前在主机上算（见该文件头部）。不指定构建类型时它是按 -O0 编译的，而官方 batch 下
# 主机 GEMM 占了单步的大半时间。这里单独把这一个文件按 -O3 编译并关闭 FMA 收缩：关闭收缩后优化只是把
# 同样的乘加向量化，k 方向的累加顺序不变，结果与 -O0 逐位一致。
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/kernels/linear.cc PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off")
endif()

add_library(infini_train_mlu STATIC ${MLU_BACKEND_SOURCES})
add_library(InfiniTrain::Backend::MLU ALIAS infini_train_mlu)

# Only include/infini_train_mlu is public: examples and tools consume the
# registration entry point, never the provider's internal layout. Internal
# headers (common/, runtime/, kernels/) resolve against src/, which stays
# PRIVATE and is added explicitly by the targets that need it.
target_include_directories(infini_train_mlu
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${INFINITRAIN_SOURCE_DIR}"
)
target_include_directories(infini_train_mlu SYSTEM PRIVATE
    "${NEUWARE_HOME}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bang_host"
)

target_link_libraries(infini_train_mlu PUBLIC
  InfiniTrain::infini_train
  ${CNRT_LIBRARY}
)

if(INFINITRAIN_MLU_WITH_CNNL)
  target_compile_definitions(infini_train_mlu PRIVATE USE_CNNL=1)
  target_link_libraries(infini_train_mlu PRIVATE ${CNNL_LIBRARY})
endif()

# CNCL: compile CnclImpl under USE_CNCL and link libcncl. The static
# registration in cncl_impl.cc registers a CclImpl for kPrivateUse1, which is
# only discovered if this TU is linked --whole-archive; that is handled by the
# MLUExecutable interface below.
if(INFINITRAIN_MLU_WITH_CNCL)
  target_compile_definitions(infini_train_mlu PUBLIC USE_CNCL=1)
  target_link_libraries(infini_train_mlu PUBLIC ${CNCL_LIBRARY})
endif()

# ------------------------------------------------------------------------------
# BANG C kernels (*.mlu): CMake has no BANG C language, so cncc is invoked
# directly and the resulting objects form their own archive.
# ------------------------------------------------------------------------------
file(GLOB MLU_KERNEL_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.mlu")

set(MLU_KERNEL_OBJECTS)
foreach(src ${MLU_KERNEL_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  set(obj "${CMAKE_CURRENT_BINARY_DIR}/${name}.o")
  set(arch_flags)
  if(MLU_ARCH)
    list(APPEND arch_flags --bang-mlu-arch=${MLU_ARCH})
  endif()
  add_custom_command(
    OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E env NEUWARE_HOME=${NEUWARE_HOME}
      ${CNCC_EXECUTABLE} -std=c++17 -fPIC -c ${src} -o ${obj} ${arch_flags}
      "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
      "-I${NEUWARE_HOME}/include"
    DEPENDS ${src}
      "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mlu_kernel_api.h"
    COMMENT "cncc ${name}.mlu"
    VERBATIM
  )
  list(APPEND MLU_KERNEL_OBJECTS ${obj})
endforeach()

add_library(infini_train_mlu_kernels STATIC ${MLU_KERNEL_OBJECTS})
set_target_properties(infini_train_mlu_kernels PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(infini_train_mlu_kernels PUBLIC infini_train_mlu)

# Static registrations (framework, CPU kernels, MLU runtime and MLU kernels) are
# only discovered through global initialization, so final executables must link
# them whole-archive. Reuse the framework helper instead of spelling out the
# link-group rules here.
add_library(infini_train_backend_mlu_executable INTERFACE)
add_library(InfiniTrain::Backend::MLUExecutable ALIAS
  infini_train_backend_mlu_executable)
link_infini_train_exe(infini_train_backend_mlu_executable
  EXTRA_ARCHIVES infini_train_mlu infini_train_mlu_kernels)

if(BUILD_TEST)
  block(SCOPE_FOR VARIABLES)
    set(PROJECT_SOURCE_DIR "${INFINITRAIN_SOURCE_DIR}")
    infini_train_add_privateuse1_test_suites(
      BACKEND_NAME mlu
      DEVICE_INDEX 0
      LINK_LIBRARIES InfiniTrain::Backend::MLUExecutable
      BACKEND_HEADER "infini_train_mlu/backend.h"
      BACKEND_REGISTRAR infini_train::backends::mlu::RegisterBackend
      TEST_TIMEOUT 300
      RUN_SERIAL
    )
  endblock()
endif()

if(INFINITRAIN_BACKENDS_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
