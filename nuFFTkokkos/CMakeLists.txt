cmake_minimum_required(VERSION 3.22)
project(nuFFTkokkos VERSION 0.2.0 LANGUAGES CXX)

# =============================================================================
# Build options
# =============================================================================
option(NUFFTKOKKOS_ENABLE_TESTS        "Build accuracy tests"                      ON)
option(NUFFTKOKKOS_ENABLE_BENCHMARKS   "Build benchmark executables"              ON)
option(NUFFTKOKKOS_ENABLE_OPENMP       "Enable Kokkos OpenMP backend"             ON)
option(NUFFTKOKKOS_ENABLE_CUDA         "Enable Kokkos CUDA backend"               OFF)
option(NUFFTKOKKOS_ENABLE_HIP          "Enable Kokkos HIP backend"                OFF)
option(NUFFTKOKKOS_REQUIRE_SYSTEM_DEPS "Require Kokkos/KokkosFFT from system; no FetchContent" OFF)

# Kokkos 5+ requires C++20; let parent set the standard if it already has one,
# otherwise default to 20 so CUDA builds work out of the box.
if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA language support — must be enabled before FetchContent builds Kokkos
if(NUFFTKOKKOS_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD})
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# =============================================================================
# Kokkos backend configuration — set before FetchContent builds Kokkos
# =============================================================================
set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "")

if(NUFFTKOKKOS_ENABLE_OPENMP)
    set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "")
endif()

if(NUFFTKOKKOS_ENABLE_CUDA)
    set(Kokkos_ENABLE_CUDA            ON CACHE BOOL "")
    set(Kokkos_ENABLE_CUDA_LAMBDA     ON CACHE BOOL "")
    # Architecture: set via -DKokkos_ARCH_ADA89=ON (RTX 4060) or
    # Kokkos_ARCH_AMPERE86=ON (RTX 30xx), etc.
    if(NOT DEFINED Kokkos_ARCH_ADA89 AND NOT DEFINED Kokkos_ARCH_AMPERE86
       AND NOT DEFINED Kokkos_ARCH_VOLTA70 AND NOT DEFINED Kokkos_ARCH_HOPPER90)
        message(WARNING "No Kokkos GPU arch set. Pass e.g. -DKokkos_ARCH_ADA89=ON")
    endif()
endif()

if(NUFFTKOKKOS_ENABLE_HIP)
    set(Kokkos_ENABLE_HIP ON CACHE BOOL "")
endif()

# =============================================================================
# Find Kokkos (package-friendly: system deps first, then FetchContent)
# =============================================================================
# Tracks whether any dependency was FetchContent'd into the build tree —
# install/export is only generated when all deps are system-provided.
set(NUFFTKOKKOS_DEPS_FETCHED FALSE)

if(NUFFTKOKKOS_REQUIRE_SYSTEM_DEPS)
    # Strict mode: only use system/user-provided Kokkos
    find_package(Kokkos REQUIRED CONFIG)
    message(STATUS "Using Kokkos from: ${Kokkos_DIR}")
else()
    # Try system first, fall back to FetchContent
    # (NOTFOUND left in the cache by an earlier probe must not count as "set")
    if(DEFINED Kokkos_DIR AND Kokkos_DIR)
        find_package(Kokkos REQUIRED CONFIG)
        message(STATUS "Using Kokkos from: ${Kokkos_DIR}")
    else()
        find_package(Kokkos CONFIG QUIET)
        if(Kokkos_FOUND)
            message(STATUS "Found system Kokkos")
        else()
            message(STATUS "Kokkos not found; using FetchContent (git clone)")
            include(FetchContent)
            FetchContent_Declare(
                kokkos
                GIT_REPOSITORY https://github.com/kokkos/kokkos.git
                GIT_TAG        4.6.01
                GIT_SHALLOW    TRUE
            )
            FetchContent_MakeAvailable(kokkos)
            set(Kokkos_DIR "${kokkos_BINARY_DIR}")
            set(NUFFTKOKKOS_DEPS_FETCHED TRUE)
        endif()
    endif()
endif()

# =============================================================================
# Find or Fetch KokkosFFT
#
# KokkosFFT dispatches to:
#   Serial / OpenMP  →  FFTW3       (system install, found by KokkosFFT)
#   CUDA             →  cuFFT       (no extra dep beyond CUDA toolkit)
#   HIP              →  rocFFT      (no extra dep beyond ROCm)
# =============================================================================

set(KokkosFFT_ENABLE_INTERNAL_KOKKOS OFF CACHE BOOL "")
set(KokkosFFT_ENABLE_TESTS           OFF CACHE BOOL "")
set(KokkosFFT_ENABLE_EXAMPLES        OFF CACHE BOOL "")
set(KokkosFFT_ENABLE_BENCHMARK       OFF CACHE BOOL "")

if(NUFFTKOKKOS_REQUIRE_SYSTEM_DEPS)
    # Strict mode: only use system KokkosFFT
    find_package(KokkosFFT REQUIRED CONFIG)
    message(STATUS "Using KokkosFFT from: ${KokkosFFT_DIR}")
else()
    # Try system first, fall back to FetchContent
    if(DEFINED KokkosFFT_DIR AND KokkosFFT_DIR)
        find_package(KokkosFFT REQUIRED CONFIG)
        message(STATUS "Using KokkosFFT from: ${KokkosFFT_DIR}")
    else()
        find_package(KokkosFFT CONFIG QUIET)
        if(KokkosFFT_FOUND)
            message(STATUS "Found system KokkosFFT")
        else()
            message(STATUS "KokkosFFT not found; using FetchContent (git clone)")
            include(FetchContent)
            FetchContent_Declare(
                kokkosfft
                GIT_REPOSITORY https://github.com/kokkos/kokkos-fft.git
                GIT_TAG        v1.0.0
                GIT_SHALLOW    TRUE
            )
            FetchContent_MakeAvailable(kokkosfft)
            set(NUFFTKOKKOS_DEPS_FETCHED TRUE)
        endif()
    endif()
endif()

# =============================================================================
# Header-only library target
# =============================================================================
add_library(nufftkokkos INTERFACE)
target_include_directories(nufftkokkos INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(nufftkokkos INTERFACE
    Kokkos::kokkos
    KokkosFFT::fft
)

# When CUDA is on, source files including nufftkokkos headers must be
# compiled as CUDA.  Downstream targets should either use .cu files or
# set_source_files_properties(...  PROPERTIES LANGUAGE CUDA).
if(NUFFTKOKKOS_ENABLE_CUDA)
    target_compile_options(nufftkokkos INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:-expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
endif()

# =============================================================================
# Helper macro: mark a target's sources as CUDA when CUDA is enabled
# =============================================================================
macro(nufftkokkos_set_cuda_language target)
    if(NUFFTKOKKOS_ENABLE_CUDA)
        get_target_property(_srcs ${target} SOURCES)
        set_source_files_properties(${_srcs} TARGET_DIRECTORY ${target} PROPERTIES LANGUAGE CUDA)
    endif()
endmacro()

# =============================================================================
# Tests
# =============================================================================
if(NUFFTKOKKOS_ENABLE_TESTS)
    add_executable(test_nufft1d tests/test_nufft1d.cpp)
    target_link_libraries(test_nufft1d PRIVATE nufftkokkos)
    nufftkokkos_set_cuda_language(test_nufft1d)

    add_executable(test_nufft1d_batch tests/test_nufft1d_batch.cpp)
    target_link_libraries(test_nufft1d_batch PRIVATE nufftkokkos)
    nufftkokkos_set_cuda_language(test_nufft1d_batch)

    add_executable(test_rm_synthesis tests/test_rm_synthesis.cpp)
    target_link_libraries(test_rm_synthesis PRIVATE nufftkokkos)
    nufftkokkos_set_cuda_language(test_rm_synthesis)
endif()

# =============================================================================
# Benchmarks
# =============================================================================
if(NUFFTKOKKOS_ENABLE_BENCHMARKS)
    add_executable(bench_nufft1d benchmarks/bench_nufft1d.cpp)
    target_link_libraries(bench_nufft1d PRIVATE nufftkokkos)
    nufftkokkos_set_cuda_language(bench_nufft1d)
endif()

# =============================================================================
# Install / export
#
# Only generated when Kokkos and KokkosFFT are system-provided: an exported
# target that links FetchContent'd build-tree dependencies cannot be consumed
# by downstream projects. Use -DNUFFTKOKKOS_REQUIRE_SYSTEM_DEPS=ON (or system
# installs of both deps) to produce an installable package.
# =============================================================================
if(NOT NUFFTKOKKOS_DEPS_FETCHED)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS nufftkokkos EXPORT nuFFTkokkosTargets)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT nuFFTkokkosTargets
        FILE nuFFTkokkosTargets.cmake
        NAMESPACE nuFFTkokkos::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nuFFTkokkos)

    configure_package_config_file(
        cmake/nuFFTkokkosConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/nuFFTkokkosConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nuFFTkokkos)
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/nuFFTkokkosConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
        ARCH_INDEPENDENT)
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/nuFFTkokkosConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/nuFFTkokkosConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/nuFFTkokkos)
else()
    message(STATUS "nuFFTkokkos: install/export disabled (Kokkos/KokkosFFT were FetchContent'd)")
endif()
