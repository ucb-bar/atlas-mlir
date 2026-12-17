cmake_minimum_required(VERSION 3.22)
project(atlas_mlir LANGUAGES CXX C)

# An editable pip install ships only the Python packages; the tools come from
# the separate CMake build in the root README.
if(SKBUILD_STATE STREQUAL "editable")
  return()
endif()

option(ATLAS_ENABLE_TESTS "Build the host runtime libraries and the tests" ON)

find_package(MLIR REQUIRED CONFIG)
set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard")
set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})
list(APPEND CMAKE_MODULE_PATH ${MLIR_CMAKE_DIR} ${LLVM_CMAKE_DIR})
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include ${PROJECT_BINARY_DIR}/include)
separate_arguments(ATLAS_LLVM_DEFINITIONS NATIVE_COMMAND "${LLVM_DEFINITIONS}")
add_definitions(${ATLAS_LLVM_DEFINITIONS})
file(READ "${PROJECT_SOURCE_DIR}/runtime/selected-host-map.json" ATLAS_HOST_MAP)
string(JSON ATLAS_IMEM_BYTES GET "${ATLAS_HOST_MAP}" imem_capacity_bytes)
string(JSON ATLAS_DMA_COMMAND_SLOTS GET "${ATLAS_HOST_MAP}" dma_command_slots)
configure_file(include/Atlas/AtlasTargetConfig.h.in
  include/Atlas/AtlasTargetConfig.h @ONLY)
add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
if(SKBUILD)
  # The wheel installs only this component: atlas-opt and atlas-emit with every
  # non-system shared library they load, plus the scripts and files atlascc
  # runs, in the source layout.
  set(wheel COMPONENT atlas-wheel)
  set_target_properties(atlas-opt atlas-emit PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  install(TARGETS atlas-opt atlas-emit RUNTIME DESTINATION atlas_mlir/bin ${wheel})
  # A wheel cannot hold symlinks, so each library is copied once under the
  # name the loader asks for. The build-tree binaries still carry the
  # toolchain's RPATH, so this finds the C++ runtime they were linked against
  # rather than an older system one.
  install(CODE "set(atlas_llvm_library_dir \"${LLVM_LIBRARY_DIR}\")
                set(atlas_strip \"${CMAKE_STRIP}\")
                set(atlas_smoke_source \"${PROJECT_SOURCE_DIR}/test/examples/virtual_fp8_two_layer_mlp.mlir\")" ${wheel})
  install(CODE [[
    # A tool can print --help yet crash when an incompatible compiler/LLVM ABI
    # first parses MLIR. Refuse to publish such a wheel.
    execute_process(COMMAND "$<TARGET_FILE:atlas-opt>" --atlas-compile
      "${atlas_smoke_source}" -o "${CMAKE_INSTALL_PREFIX}/atlas-smoke.mlir"
      RESULT_VARIABLE smoke_status ERROR_VARIABLE smoke_error)
    if(NOT smoke_status EQUAL 0)
      message(FATAL_ERROR "Atlas compiler smoke test failed (${smoke_status}). Use the C/C++ compiler belonging to the LLVM installation (activate its conda environment). ${smoke_error}")
    endif()
    execute_process(COMMAND "$<TARGET_FILE:atlas-emit>" "${CMAKE_INSTALL_PREFIX}/atlas-smoke.mlir"
      RESULT_VARIABLE smoke_status OUTPUT_QUIET ERROR_VARIABLE smoke_error)
    file(REMOVE "${CMAKE_INSTALL_PREFIX}/atlas-smoke.mlir")
    if(NOT smoke_status EQUAL 0)
      message(FATAL_ERROR "Atlas emitter smoke test failed: ${smoke_error}")
    endif()
    file(GET_RUNTIME_DEPENDENCIES
      EXECUTABLES "$<TARGET_FILE:atlas-opt>" "$<TARGET_FILE:atlas-emit>"
      DIRECTORIES "${atlas_llvm_library_dir}"
      PRE_EXCLUDE_REGEXES "^ld-linux" "^lib(c|m|dl|rt|pthread)\\.so"
      POST_EXCLUDE_REGEXES "^/lib" "^/usr/lib"
      RESOLVED_DEPENDENCIES_VAR libraries
      UNRESOLVED_DEPENDENCIES_VAR missing)
    if(missing)
      message(FATAL_ERROR "atlas-opt needs libraries that were not found: ${missing}")
    endif()
    file(MAKE_DIRECTORY "${CMAKE_INSTALL_PREFIX}/atlas_mlir/lib")
    foreach(library IN LISTS libraries)
      get_filename_component(name "${library}" NAME)
      file(REAL_PATH "${library}" source)
      set(destination "${CMAKE_INSTALL_PREFIX}/atlas_mlir/lib/${name}")
      message(STATUS "Bundling: ${destination}")
      file(COPY_FILE "${source}" "${destination}")
      if(CMAKE_INSTALL_DO_STRIP AND atlas_strip)
        execute_process(COMMAND "${atlas_strip}" --strip-unneeded "${destination}"
                        COMMAND_ERROR_IS_FATAL ANY)
      endif()
    endforeach()
  ]] ${wheel})
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  if(NOT EXISTS "${PROJECT_SOURCE_DIR}/.git" AND EXISTS "${PROJECT_SOURCE_DIR}/SOURCE_REVISION")
    file(READ "${PROJECT_SOURCE_DIR}/SOURCE_REVISION" ATLAS_SOURCE_REVISION)
    string(STRIP "${ATLAS_SOURCE_REVISION}" ATLAS_SOURCE_REVISION)
    set(ATLAS_SOURCE_DIRTY 0)
  else()
    execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      OUTPUT_VARIABLE ATLAS_SOURCE_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND git diff --quiet --ignore-submodules=all HEAD -- .
      ":(exclude,icase)*hammer*" ":(exclude,icase)*vlsi*"
      ":(exclude,icase)*tstech16c*" ":(exclude,icase)*tstech16i*"
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      RESULT_VARIABLE ATLAS_SOURCE_DIRTY)
  endif()
  set(share atlas_mlir/share)
  install(FILES test/examples/virtual_fp8_two_layer_mlp.mlir DESTINATION ${share}/test/examples ${wheel})
  install(FILES merlin-oot.json DESTINATION ${share} ${wheel})
  install(DIRECTORY global-opt DESTINATION ${share} ${wheel}
    FILES_MATCHING PATTERN "*.json" PATTERN "*.py")
  install(DIRECTORY tools/ DESTINATION ${share}/tools ${wheel}
    FILES_MATCHING PATTERN "*.py"
    PATTERN "profile_partial_output_dma.py" EXCLUDE
    PATTERN "profile_quantized_panels.py" EXCLUDE)
  install(FILES docs/selected-variant-inventory.json DESTINATION ${share}/docs ${wheel})
  install(DIRECTORY runtime/ DESTINATION ${share}/runtime ${wheel}
    FILES_MATCHING PATTERN "*.c" PATTERN "*.h" PATTERN "*.json"
    PATTERN "*.S" PATTERN "*.ld")
  install(FILES examples/handoff/captured_attention_mlp/start.S
    examples/handoff/captured_attention_mlp/link.ld
    DESTINATION ${share}/examples/handoff/captured_attention_mlp ${wheel})
  install(FILES test/examples/captured_mlp32_linalg.mlir
    test/examples/captured_mlp32_arguments.json
    test/examples/captured_mlp32_weights.safetensors
    DESTINATION ${share}/test/examples ${wheel})
  install(CODE "execute_process(COMMAND \"${Python3_EXECUTABLE}\" \"${PROJECT_SOURCE_DIR}/ci/write_build_record.py\"
    --package \"\${CMAKE_INSTALL_PREFIX}/atlas_mlir\"
    --revision \"${ATLAS_SOURCE_REVISION}\" --dirty \"${ATLAS_SOURCE_DIRTY}\"
    --llvm \"${LLVM_PACKAGE_VERSION}\" --compiler \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\"
    COMMAND_ERROR_IS_FATAL ANY)" ${wheel})
endif()

if(NOT ATLAS_ENABLE_TESTS)
  return()
endif()
add_subdirectory(runtime)

enable_testing()
add_subdirectory(test)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
# The reference model is penguin-perfmodel (ucb-ee194-tapeout/penguin-perfmodel at the pin in
# python/atlas_mlir/exactness/penguin_model.py), built with `cargo build --release --features rtl-numerics`.
set(ATLAS_PENGUIN_ROOT "" CACHE PATH
  "penguin-perfmodel checkout at the pinned commit, built with --features rtl-numerics, required for CTest")
if("${ATLAS_PENGUIN_ROOT}" STREQUAL "" OR
    NOT EXISTS "${ATLAS_PENGUIN_ROOT}/target/release/npu-model-rs")
  message(FATAL_ERROR
    "CTest requires -DATLAS_PENGUIN_ROOT=/path/to/penguin-perfmodel with target/release/npu-model-rs built "
    "(cargo build --release --features rtl-numerics).")
endif()
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -I -c
    "import sys, os; sys.path.insert(0, sys.argv[1]); os.environ['ATLAS_PENGUIN_ROOT'] = sys.argv[2]; import penguin_model; penguin_model.penguin_identity()"
    "${PROJECT_SOURCE_DIR}/python/atlas_mlir/exactness" "${ATLAS_PENGUIN_ROOT}"
  RESULT_VARIABLE atlas_model_identity_result
  OUTPUT_VARIABLE atlas_model_identity_output
  ERROR_VARIABLE atlas_model_identity_error
  TIMEOUT 60)
if(NOT "${atlas_model_identity_result}" STREQUAL "0")
  message(FATAL_ERROR
    "ATLAS_PENGUIN_ROOT=${ATLAS_PENGUIN_ROOT} is not a clean penguin-perfmodel checkout at the pinned commit "
    "with an rtl-numerics release build.\n"
    "${atlas_model_identity_output}${atlas_model_identity_error}")
endif()
# Modules in test/merlin-frontend-api-tests.txt run on penguin-perfmodel or need no model, but they import the Merlin
# frontend API that Merlin removed before every pinned revision. They are
# registered, with the label merlin-frontend-api, only when ATLAS_MERLIN_FRONTEND_SRC names a Merlin src folder that
# still has that API.
set(ATLAS_MERLIN_FRONTEND_SRC "" CACHE PATH
  "Merlin src folder with merlin.compiler.frontend.inputs, for the tests in test/merlin-frontend-api-tests.txt")
file(STRINGS ${PROJECT_SOURCE_DIR}/test/merlin-frontend-api-tests.txt atlas_merlin_api_tests REGEX "^test_")
if("${ATLAS_MERLIN_FRONTEND_SRC}" STREQUAL "")
  list(LENGTH atlas_merlin_api_tests atlas_merlin_api_count)
  message(STATUS "Skipping ${atlas_merlin_api_count} test modules that need the removed Merlin frontend API "
                 "(set ATLAS_MERLIN_FRONTEND_SRC to run them)")
elseif(NOT EXISTS "${ATLAS_MERLIN_FRONTEND_SRC}/merlin/compiler/frontend/inputs.py")
  message(FATAL_ERROR "ATLAS_MERLIN_FRONTEND_SRC=${ATLAS_MERLIN_FRONTEND_SRC} has no merlin/compiler/frontend/inputs.py.")
endif()
# One test per Python test module, run from its suite directory, with the
# compiler and adapter packages importable. Modules with test functions or pytest
# fixtures use pytest; the rest are unittest suites.
file(GLOB atlas_python_tests CONFIGURE_DEPENDS
  ${PROJECT_SOURCE_DIR}/test/test_*.py
  ${PROJECT_SOURCE_DIR}/tests/test_*.py
  ${PROJECT_SOURCE_DIR}/tests/oot/test_*.py
  ${PROJECT_SOURCE_DIR}/python/atlas_mlir_native/elf_build/test_*.py
  ${PROJECT_SOURCE_DIR}/adapter/tests/test_*.py)
set(atlas_python_paths
  PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/python
  PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/adapter
  PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/test
  PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}
  PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/tools
  PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/python/atlas_mlir/exactness
  "ATLAS_PENGUIN_ROOT=set:${ATLAS_PENGUIN_ROOT}")
file(STRINGS ${PROJECT_SOURCE_DIR}/test/merlin-application-api-tests.txt atlas_merlin_application_api_tests REGEX "^test_")
foreach(test_file IN LISTS atlas_python_tests)
  get_filename_component(module ${test_file} NAME_WE)
  get_filename_component(test_dir ${test_file} DIRECTORY)
  set(test_name atlas-python-${module})
  if(NOT test_dir STREQUAL "${PROJECT_SOURCE_DIR}/test")
    file(RELATIVE_PATH suite "${PROJECT_SOURCE_DIR}" "${test_dir}")
    string(REPLACE "/" "-" suite "${suite}")
    set(test_name atlas-python-${suite}-${module})
  endif()
  if(module IN_LIST atlas_merlin_application_api_tests)
    continue()
  endif()
  list(FIND atlas_merlin_api_tests ${module} atlas_merlin_api_index)
  if(NOT atlas_merlin_api_index EQUAL -1 AND "${ATLAS_MERLIN_FRONTEND_SRC}" STREQUAL "")
    continue()
  endif()
  file(STRINGS ${test_file} unittest_suite REGEX "unittest\\.TestCase")
  file(STRINGS ${test_file} pytest_suite REGEX "^def test_")
  file(STRINGS ${test_file} pytest_fixtures REGEX "^@pytest\\.fixture")
  if(unittest_suite AND NOT pytest_suite AND NOT pytest_fixtures)
    set(runner unittest -v ${module})
  else()
    set(runner pytest -v -rs -p no:cacheprovider ${module}.py)
  endif()
  add_test(NAME ${test_name}
    COMMAND ${Python3_EXECUTABLE} -m ${runner}
    WORKING_DIRECTORY ${test_dir})
  set_tests_properties(${test_name} PROPERTIES
    ENVIRONMENT ATLAS_OOT_BIN_DIR=$<TARGET_FILE_DIR:atlas-opt>
    ENVIRONMENT_MODIFICATION
      "${atlas_python_paths}")
  if(NOT atlas_merlin_api_index EQUAL -1)
    set_tests_properties(${test_name} PROPERTIES LABELS merlin-frontend-api)
    set_property(TEST ${test_name} APPEND PROPERTY ENVIRONMENT_MODIFICATION
      "PYTHONPATH=path_list_prepend:${ATLAS_MERLIN_FRONTEND_SRC}")
  endif()
endforeach()
