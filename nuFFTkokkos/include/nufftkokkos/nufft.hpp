// nufft.hpp — Public API for 1-D nonuniform FFT (Types 1 and 2)
//
// Single-transform entry points:
//
//   nufft1d1  — Type-1 (nonuniform → uniform)
//     f(k) = Σ_j  c_j · exp(sign · i · k · x_j)     k = −N/2 … N/2−1
//
//   nufft1d2  — Type-2 (uniform → nonuniform)
//     c_j  = Σ_k  f(k) · exp(sign · i · k · x_j)    j = 0 … M−1
//
// Batched entry points (ntransf transforms, same x for all):
//
//   nufft1d1_batch — c is [ntransf, M], f is [ntransf, N] (LayoutRight 2-D Views)
//   nufft1d2_batch — f is [ntransf, N], c is [ntransf, M]
//
// All x_j must be in [−π, π].  Sign is +1 or −1.
//
// The batched API is efficient because:
//   • x_rescaled is computed once and shared
//   • Spreading and deconvolution use MDRangePolicy over (ntransf × M/N)
//   • The FFT is a single KokkosFFT batched call (→ one cuFFT plan on CUDA)
#pragma once

#include "types.hpp"
#include "kernels.hpp"
#include "spreading.hpp"
#include "fft_wrapper.hpp"
#include "deconvolution.hpp"

namespace nufftkokkos {

// ---------------------------------------------------------------------------
// Single transform — Type-1
// ---------------------------------------------------------------------------

/// 1-D NUFFT Type-1: nonuniform points → uniform Fourier modes.
inline void nufft1d1(
    int                M,
    const RealView&    x,
    const ComplexView& c,
    int                sign,
    int                N,
    const ComplexView& f,
    const NufftOptions& opts = NufftOptions())
{
    NufftParams params = compute_params(N, opts);

    if (opts.debug) {
        printf("[nufft1d1] M=%d  N=%d  nf=%d  nspread=%d  beta=%.2f\n",
               M, N, params.nf, params.nspread, params.beta);
    }

    RealView x_scaled("x_scaled", M);
    rescale_points(x, x_scaled, params.nf);

    ComplexView grid("fine_grid", params.nf);
    spread_type1(x_scaled, c, grid, params);

    fft_1d(grid, params.nf, sign);

    deconvolve_type1(grid, f, N, params);
}

// ---------------------------------------------------------------------------
// Single transform — Type-2
// ---------------------------------------------------------------------------

/// 1-D NUFFT Type-2: uniform Fourier modes → nonuniform points.
inline void nufft1d2(
    int                M,
    const RealView&    x,
    const ComplexView& c,
    int                sign,
    int                N,
    const ComplexView& f,
    const NufftOptions& opts = NufftOptions())
{
    NufftParams params = compute_params(N, opts);

    if (opts.debug) {
        printf("[nufft1d2] M=%d  N=%d  nf=%d  nspread=%d  beta=%.2f\n",
               M, N, params.nf, params.nspread, params.beta);
    }

    ComplexView grid("fine_grid", params.nf);
    amplify_type2(f, grid, N, params);

    fft_1d(grid, params.nf, sign);

    RealView x_scaled("x_scaled", M);
    rescale_points(x, x_scaled, params.nf);

    interpolate_type2(x_scaled, grid, c, params);
}

// ---------------------------------------------------------------------------
// Batch transform — Type-1
// ---------------------------------------------------------------------------

/// Batched 1-D NUFFT Type-1: ntransf transforms sharing the same x.
///
/// @param M       number of nonuniform source points
/// @param x       locations in [−π, π]                (1-D, length M)
/// @param c       complex strengths [ntransf, M]       (2-D LayoutRight)
/// @param sign    +1 or −1
/// @param N       number of output Fourier modes per transform
/// @param f       output modes [ntransf, N]            (2-D LayoutRight)
/// @param ntransf number of simultaneous transforms
/// @param opts    accuracy / performance knobs
inline void nufft1d1_batch(
    int                  M,
    const RealView&      x,
    const ComplexView2D& c,
    int                  sign,
    int                  N,
    const ComplexView2D& f,
    int                  ntransf,
    const NufftOptions&  opts = NufftOptions())
{
    NufftParams params = compute_params(N, opts);

    if (opts.debug) {
        printf("[nufft1d1_batch] M=%d  N=%d  ntransf=%d  nf=%d  nspread=%d  beta=%.2f\n",
               M, N, ntransf, params.nf, params.nspread, params.beta);
    }

    // Rescale x once — shared by all ntransf transforms
    RealView x_scaled("x_scaled", M);
    rescale_points(x, x_scaled, params.nf);

    // Spread: each transform gets its own fine grid row
    ComplexView2D grids("fine_grids", ntransf, params.nf);
    spread_type1_batch(x_scaled, c, grids, params, ntransf);

    // Batched FFT along axis=-1 (the nf dimension)
    fft_1d_batch(grids, ntransf, params.nf, sign);

    // Deconvolve and extract N modes for all transforms
    deconvolve_type1_batch(grids, f, N, params, ntransf);
}

// ---------------------------------------------------------------------------
// Batch transform — Type-2
// ---------------------------------------------------------------------------

/// Batched 1-D NUFFT Type-2: ntransf transforms sharing the same x.
///
/// @param M       number of nonuniform target points
/// @param x       locations in [−π, π]                (1-D, length M)
/// @param c       output values [ntransf, M]           (2-D LayoutRight)
/// @param sign    +1 or −1
/// @param N       number of input Fourier modes per transform
/// @param f       input modes [ntransf, N]             (2-D LayoutRight)
/// @param ntransf number of simultaneous transforms
/// @param opts    accuracy / performance knobs
inline void nufft1d2_batch(
    int                  M,
    const RealView&      x,
    const ComplexView2D& c,
    int                  sign,
    int                  N,
    const ComplexView2D& f,
    int                  ntransf,
    const NufftOptions&  opts = NufftOptions())
{
    NufftParams params = compute_params(N, opts);

    if (opts.debug) {
        printf("[nufft1d2_batch] M=%d  N=%d  ntransf=%d  nf=%d  nspread=%d  beta=%.2f\n",
               M, N, ntransf, params.nf, params.nspread, params.beta);
    }

    // Amplify and scatter modes onto ntransf fine grids
    ComplexView2D grids("fine_grids", ntransf, params.nf);
    amplify_type2_batch(f, grids, N, params, ntransf);

    // Batched FFT
    fft_1d_batch(grids, ntransf, params.nf, sign);

    // Rescale x once
    RealView x_scaled("x_scaled", M);
    rescale_points(x, x_scaled, params.nf);

    // Interpolate at nonuniform locations for all transforms
    interpolate_type2_batch(x_scaled, grids, c, params, ntransf);
}

} // namespace nufftkokkos
