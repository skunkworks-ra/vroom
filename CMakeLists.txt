cmake_minimum_required(VERSION 3.22)
project(vroom VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# =============================================================================
# Backend options (forwarded to nuFFTkokkos sub-project)
# =============================================================================
option(VROOM_ENABLE_OPENMP        "Enable OpenMP Kokkos backend"                    ON)
option(VROOM_ENABLE_CUDA          "Enable CUDA Kokkos backend"                      OFF)
option(VROOM_REQUIRE_SYSTEM_DEPS  "Require Kokkos/KokkosFFT from system; no downloads" OFF)

if(VROOM_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(NUFFTKOKKOS_ENABLE_CUDA   ON  CACHE BOOL "" FORCE)
    set(NUFFTKOKKOS_ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
else()
    set(NUFFTKOKKOS_ENABLE_OPENMP ${VROOM_ENABLE_OPENMP} CACHE BOOL "" FORCE)
    set(NUFFTKOKKOS_ENABLE_CUDA   OFF CACHE BOOL "" FORCE)
endif()

# Disable nuFFTkokkos tests/benchmarks from this parent build
set(NUFFTKOKKOS_ENABLE_TESTS          OFF CACHE BOOL "" FORCE)
set(NUFFTKOKKOS_ENABLE_BENCHMARKS     OFF CACHE BOOL "" FORCE)
set(NUFFTKOKKOS_REQUIRE_SYSTEM_DEPS   ${VROOM_REQUIRE_SYSTEM_DEPS} CACHE BOOL "" FORCE)

# =============================================================================
# Reuse already-downloaded Kokkos / KokkosFFT sources (avoids re-clone)
# =============================================================================
set(_DEPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/nuFFTkokkos/build/_deps")
if(EXISTS "${_DEPS_DIR}/kokkos-src/CMakeLists.txt")
    set(FETCHCONTENT_SOURCE_DIR_KOKKOS "${_DEPS_DIR}/kokkos-src" CACHE PATH "")
endif()
if(EXISTS "${_DEPS_DIR}/kokkosfft-src/CMakeLists.txt")
    set(FETCHCONTENT_SOURCE_DIR_KOKKOSFFT "${_DEPS_DIR}/kokkosfft-src" CACHE PATH "")
endif()

add_subdirectory(nuFFTkokkos)

# =============================================================================
# Dependencies
# =============================================================================
find_package(PkgConfig REQUIRED)
pkg_check_modules(CFITSIO REQUIRED IMPORTED_TARGET cfitsio)

# =============================================================================
# vroom_kokkos — Kokkos RM-synthesis + RM-CLEAN, no CUDA required
# =============================================================================
add_executable(vroom_kokkos
    src/vroom_kokkos.cpp
    src/io.cpp
)
target_include_directories(vroom_kokkos PRIVATE
    include
)
target_link_libraries(vroom_kokkos PRIVATE
    nufftkokkos
    PkgConfig::CFITSIO
)

if(VROOM_ENABLE_CUDA)
    set_source_files_properties(src/vroom_kokkos.cpp src/io.cpp
        TARGET_DIRECTORY vroom_kokkos PROPERTIES LANGUAGE CUDA)
endif()

message(STATUS "")
message(STATUS "  vroom_kokkos build summary")
message(STATUS "  OpenMP: ${VROOM_ENABLE_OPENMP}")
message(STATUS "  CUDA:   ${VROOM_ENABLE_CUDA}")
message(STATUS "")

# =============================================================================
# Installation
# =============================================================================
install(TARGETS vroom_kokkos
    RUNTIME DESTINATION bin
)

install(FILES README.md
    DESTINATION share/doc/vroom
)
