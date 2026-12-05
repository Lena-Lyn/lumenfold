include(FetchContent)
find_program(LUMENFOLD_CARGO_EXECUTABLE cargo REQUIRED)
FetchContent_Declare(lumenfold_llguidance
  GIT_REPOSITORY https://github.com/guidance-ai/llguidance.git
  GIT_TAG dbaf504d498b6aeede06ae57adc6f7c2c4848c59 # v1.8.0
  SOURCE_SUBDIR lumenfold-no-upstream-build)
FetchContent_MakeAvailable(lumenfold_llguidance)
set(llguidance_build "${CMAKE_CURRENT_BINARY_DIR}/llguidance")
set(llguidance_archive "${llguidance_build}/release/libllguidance.a")
add_custom_command(OUTPUT "${llguidance_archive}"
  COMMAND "${LUMENFOLD_CARGO_EXECUTABLE}" build --locked --release -p llguidance
          --manifest-path "${lumenfold_llguidance_SOURCE_DIR}/Cargo.toml"
          --target-dir "${llguidance_build}"
  DEPENDS "${lumenfold_llguidance_SOURCE_DIR}/Cargo.lock"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  COMMENT "Building pinned llguidance JSON Schema backend" VERBATIM)
add_custom_target(lumenfold_llguidance_build DEPENDS "${llguidance_archive}")
add_library(lumenfold_llguidance STATIC IMPORTED GLOBAL)
set_target_properties(lumenfold_llguidance PROPERTIES
  IMPORTED_LOCATION "${llguidance_archive}"
  INTERFACE_INCLUDE_DIRECTORIES "${lumenfold_llguidance_SOURCE_DIR}/parser")
add_dependencies(lumenfold_llguidance lumenfold_llguidance_build)
target_link_libraries(lumenfold_llguidance INTERFACE Threads::Threads ${CMAKE_DL_LIBS} m)
install(FILES "${lumenfold_llguidance_SOURCE_DIR}/LICENSE"
  DESTINATION lumenfold/licenses/llguidance COMPONENT serve)
