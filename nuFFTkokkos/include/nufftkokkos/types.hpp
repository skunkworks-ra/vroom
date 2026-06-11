// types.hpp — Core type definitions and parameter computation for nuFFTkokkos
//
// This header defines the vocabulary types used throughout the library:
//   - Kokkos View aliases for real and complex arrays
//   - User-facing NufftOptions (tolerance, oversampling factor)
//   - Internal NufftParams computed from options (kernel width, beta, fine grid)
//
// The NUFFT accuracy is controlled by three coupled parameters:
//   σ (upsampfac) — oversampling ratio, typically 2.0
//   w (nspread)   — ES kernel width in grid points
//   β (beta)      — ES kernel shape parameter
//
// Given a user tolerance ε, we choose w and β so that the approximation
// error is O(ε). The formulas here follow the analysis in:
//   Barnett, Magland, af Klinteberg, "A parallel nonuniform fast Fourier
//   transform library based on an exponential of semicircle kernel", 2019.
#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include <cmath>
#include <algorithm>

namespace nufftkokkos {

// ---------------------------------------------------------------------------
// Execution / memory space aliases — default to whatever Kokkos was built with
// ---------------------------------------------------------------------------
using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace  = ExecSpace::memory_space;
using HostSpace = Kokkos::HostSpace;

// ---------------------------------------------------------------------------
// 1-D View types
// ---------------------------------------------------------------------------
using RealView        = Kokkos::View<double*,                    MemSpace>;
using ComplexView     = Kokkos::View<Kokkos::complex<double>*,   MemSpace>;
using RealHostView    = Kokkos::View<double*,                    HostSpace>;
using ComplexHostView = Kokkos::View<Kokkos::complex<double>*,   HostSpace>;

// ---------------------------------------------------------------------------
// 2-D View types for batch transforms — LayoutRight (row-major) so that the
// second axis (the transform / frequency axis) is contiguous in memory.
// This matches what cuFFT / FFTW expect for batched 1-D FFTs along axis=-1.
//
// Indexing: data(batch_idx, freq_idx)  →  offset = batch_idx * ncols + freq_idx
// ---------------------------------------------------------------------------
using RealView2D        = Kokkos::View<double**,                    Kokkos::LayoutRight, MemSpace>;
using ComplexView2D     = Kokkos::View<Kokkos::complex<double>**,   Kokkos::LayoutRight, MemSpace>;
using RealHostView2D    = Kokkos::View<double**,                    Kokkos::LayoutRight, HostSpace>;
using ComplexHostView2D = Kokkos::View<Kokkos::complex<double>**,   Kokkos::LayoutRight, HostSpace>;

// ---------------------------------------------------------------------------
// User-facing options
// ---------------------------------------------------------------------------

/// Options controlling accuracy and performance of the NUFFT.
struct NufftOptions {
    double tol       = 1e-6;   ///< Requested relative tolerance (e.g. 1e-6)
    double upsampfac = 2.0;    ///< Oversampling factor σ. 2.0 is standard.
    int    debug     = 0;      ///< >0 prints diagnostic info to stdout
};

// ---------------------------------------------------------------------------
// Internal parameters (computed from options + problem size)
// ---------------------------------------------------------------------------

/// Internal parameters derived from NufftOptions and the number of modes N.
struct NufftParams {
    int    nspread;     ///< Kernel width (# of grid points the kernel touches)
    double beta;        ///< ES kernel shape parameter
    double upsampfac;   ///< Oversampling factor (copied from options)
    int    nf;          ///< Fine (upsampled) grid size
};

/// Compute internal parameters from user options and the number of output modes.
///
/// The kernel width w is set to roughly ⌈-log₁₀(ε)⌉ (minimum 2), and
/// β = 2.30 · w which is near-optimal for σ = 2.0.  The fine grid size
/// is rounded up to the next even integer ≥ σN and ≥ 2w.
inline NufftParams compute_params(int N, const NufftOptions& opts) {
    NufftParams p;
    p.upsampfac = opts.upsampfac;

    // Kernel width: more digits of accuracy → wider kernel.
    // The +2 safety margin ensures the actual error is well within 10×tol
    // for any M; without it the aliasing error just barely exceeds the budget
    // for the tightest tolerances with large point counts.
    double log_tol = -std::log10(std::max(opts.tol, 1e-16));
    p.nspread = std::max(2, static_cast<int>(std::ceil(log_tol)) + 2);

    // ES kernel shape parameter (optimal for σ ≈ 2.0)
    p.beta = 2.30 * p.nspread;

    // Fine grid size: round up to even, ensure room for the kernel
    int nf_raw = static_cast<int>(std::ceil(opts.upsampfac * N));
    p.nf = (nf_raw % 2 == 0) ? nf_raw : nf_raw + 1;
    if (p.nf < 2 * p.nspread) p.nf = 2 * p.nspread;

    return p;
}

} // namespace nufftkokkos
