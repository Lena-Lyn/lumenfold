# Build the pinned C++ grammar library with this project's compiler and ABI.
# The Python wheel's static library may use an incompatible GCC LTO version.
include(FetchContent)
FetchContent_Declare(lumenfold_xgrammar
  GIT_REPOSITORY https://github.com/mlc-ai/xgrammar.git
  GIT_TAG bc09a30ec10ba30a6c1ab0c79eaeba3ca518d11f # v0.2.6
  GIT_SUBMODULES 3rdparty/dlpack
  SOURCE_SUBDIR lumenfold-no-upstream-build)
FetchContent_MakeAvailable(lumenfold_xgrammar)
# Extend the pinned XML schema converter with Muse's namespaced parameter tags.
# Apply on existing build trees too, and fail if the pinned source has drifted.
set(muse_patch "${CMAKE_CURRENT_LIST_DIR}/patches/xgrammar-muse-atem.patch")
execute_process(COMMAND git apply --reverse --check "${muse_patch}"
  WORKING_DIRECTORY "${lumenfold_xgrammar_SOURCE_DIR}" RESULT_VARIABLE muse_applied
  OUTPUT_QUIET ERROR_QUIET)
if(NOT muse_applied EQUAL 0)
  execute_process(COMMAND git apply "${muse_patch}"
    WORKING_DIRECTORY "${lumenfold_xgrammar_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)
endif()
file(GLOB_RECURSE LUMENFOLD_XGRAMMAR_SOURCES CONFIGURE_DEPENDS
  "${lumenfold_xgrammar_SOURCE_DIR}/cpp/*.cc")
list(FILTER LUMENFOLD_XGRAMMAR_SOURCES EXCLUDE REGEX "/tvm_ffi/")
add_library(lumenfold_xgrammar STATIC EXCLUDE_FROM_ALL ${LUMENFOLD_XGRAMMAR_SOURCES})
set_target_properties(lumenfold_xgrammar PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(lumenfold_xgrammar SYSTEM PUBLIC
  "${lumenfold_xgrammar_SOURCE_DIR}/include"
  "${lumenfold_xgrammar_SOURCE_DIR}/3rdparty/dlpack/include"
  PRIVATE "${lumenfold_xgrammar_SOURCE_DIR}/3rdparty/picojson")
target_compile_definitions(lumenfold_xgrammar PRIVATE
  XGRAMMAR_ENABLE_CPPTRACE=0 XGRAMMAR_ENABLE_INTERNAL_CHECK=0)
target_link_libraries(lumenfold_xgrammar PUBLIC Threads::Threads)

install(FILES "${lumenfold_xgrammar_SOURCE_DIR}/LICENSE"
  DESTINATION lumenfold/licenses/xgrammar COMPONENT serve)
install(FILES "${lumenfold_xgrammar_SOURCE_DIR}/3rdparty/dlpack/LICENSE"
  DESTINATION lumenfold/licenses/dlpack COMPONENT serve)
file(READ "${lumenfold_xgrammar_SOURCE_DIR}/3rdparty/picojson/picojson.h" picojson_header)
string(FIND "${picojson_header}" "*/" picojson_notice_end)
math(EXPR picojson_notice_length "${picojson_notice_end} + 2")
string(SUBSTRING "${picojson_header}" 0 ${picojson_notice_length} picojson_notice)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/picojson-LICENSE" "${picojson_notice}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/picojson-LICENSE"
  DESTINATION lumenfold/licenses/picojson COMPONENT serve)
