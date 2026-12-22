cmake_minimum_required(VERSION 3.16)
project(greedyspeedy VERSION 1.1.0 LANGUAGES C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(BUILD_SHARED_LIBS "Build greedyspeedy as a shared library" OFF)
option(GS_BUILD_FUZZERS "Build Clang libFuzzer harnesses" OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(GS_SOURCES
  src/sha256.c src/dict.c src/ac.c src/pack.c src/decode.c src/train.c src/rank_data.c)
add_library(greedyspeedy ${GS_SOURCES})
target_include_directories(greedyspeedy PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE src)
if(MSVC)
  target_compile_options(greedyspeedy PRIVATE /W3)
else()
  target_compile_options(greedyspeedy PRIVATE -O3 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)
endif()
if(NOT WIN32)
  find_package(Threads REQUIRED)
  target_link_libraries(greedyspeedy PUBLIC Threads::Threads)
endif()
if(WIN32 AND BUILD_SHARED_LIBS)
  set_target_properties(greedyspeedy PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
set_target_properties(greedyspeedy PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  POSITION_INDEPENDENT_CODE ON)

add_executable(gs_cli tools/gs_cli.c)
target_link_libraries(gs_cli PRIVATE greedyspeedy)
add_executable(gs_mbs bench/gs_mbs.c)
target_link_libraries(gs_mbs PRIVATE greedyspeedy)
add_executable(gs_mt bench/gs_mt.c)
target_link_libraries(gs_mt PRIVATE greedyspeedy)
add_executable(gs_bench bench/gs_bench.c)
target_link_libraries(gs_bench PRIVATE greedyspeedy)

enable_testing()
add_executable(test_gs tests/test_gs.c)
target_link_libraries(test_gs PRIVATE greedyspeedy)
target_include_directories(test_gs PRIVATE include src)
add_test(NAME gs_tests COMMAND test_gs)

if(GS_BUILD_FUZZERS)
  if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "GS_BUILD_FUZZERS requires Clang (libFuzzer)")
  endif()
  # Separate coverage-instrumented copy of the library for the fuzz targets.
  add_library(greedyspeedy_fuzz STATIC ${GS_SOURCES})
  target_include_directories(greedyspeedy_fuzz PUBLIC include PRIVATE src)
  target_compile_options(greedyspeedy_fuzz PRIVATE
    -fsanitize=fuzzer-no-link,address,undefined -fno-omit-frame-pointer -g)
  if(NOT WIN32)
    target_link_libraries(greedyspeedy_fuzz PUBLIC Threads::Threads)
  endif()
  foreach(fuzz_name fuzz_dict fuzz_pack fuzz_decode)
    add_executable(${fuzz_name} fuzz/${fuzz_name}.c)
    target_include_directories(${fuzz_name} PRIVATE include fuzz)
    target_compile_options(${fuzz_name} PRIVATE
      -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -g)
    target_link_options(${fuzz_name} PRIVATE -fsanitize=fuzzer,address,undefined)
    target_link_libraries(${fuzz_name} PRIVATE greedyspeedy_fuzz)
  endforeach()
endif()

install(TARGETS greedyspeedy gs_cli gs_mbs gs_mt
  EXPORT greedyspeedyTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES include/greedyspeedy.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT greedyspeedyTargets
  FILE greedyspeedyTargets.cmake
  NAMESPACE greedyspeedy::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/greedyspeedy)
configure_package_config_file(
  cmake/greedyspeedyConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/greedyspeedyConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/greedyspeedy)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/greedyspeedyConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/greedyspeedyConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/greedyspeedyConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/greedyspeedy)
if(WIN32)
  set(GS_PC_LIBS_PRIVATE "")
else()
  set(GS_PC_LIBS_PRIVATE "-pthread")
endif()
if(NOT IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
  string(REGEX REPLACE "[^/]+" ".." GS_PC_PREFIX_REL "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
else()
  set(GS_PC_PREFIX_REL "")
endif()
if(GS_PC_PREFIX_REL)
  set(GS_PC_PREFIX_LINE "prefix=\${pcfiledir}/${GS_PC_PREFIX_REL}")
else()
  set(GS_PC_PREFIX_LINE "prefix=${CMAKE_INSTALL_PREFIX}")
endif()
configure_file(greedyspeedy.pc.in ${CMAKE_CURRENT_BINARY_DIR}/greedyspeedy.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/greedyspeedy.pc
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
