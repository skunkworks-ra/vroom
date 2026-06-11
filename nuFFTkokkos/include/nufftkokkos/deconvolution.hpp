// deconvolution.hpp — Fourier-space correction for the spreading kernel
//
// After spreading and FFT, each Fourier mode is attenuated by the FT of
// the ES kernel: F̃(k) = F(k) · φ̂(k).  Deconvolution recovers F(k) by
// dividing out φ̂(k).
//
// There are two operations:
//
//   deconvolve_type1 (after FFT):
//     For each output mode k ∈ {−N/2, …, N/2−1}:
//       f_out[k] = grid[idx(k)] / (nf · φ̂(k))
//     where idx(k) maps the centred frequency to the FFT output index.
//
//   amplify_type2 (before IFFT):
//     For each input mode k:
//       grid[idx(k)] = f_in[k] / φ̂(k)
//     with the rest of the fine grid zero-padded.
//
// The 1/nf factor in Type-1 accounts for the un-normalised FFT (FFTW
// convention).
#pragma once

#include "types.hpp"
#include "kernels.hpp"
#include <Kokkos_Core.hpp>

namespace nufftkokkos {

/// Type-1 deconvolution: extract N centred modes from the fine grid and
/// divide each by the kernel FT.
///
/// @param grid    fine grid after FFT (size nf)
/// @param output  output modes (size N, centred: index 0 → k = −N/2)
/// @param N       number of output modes
/// @param params  internal NUFFT parameters
inline void deconvolve_type1(
    const ComplexView& grid,
    const ComplexView& output,
    int N,
    const NufftParams& params)
{
    const int    nf   = params.nf;
    const double beta = params.beta;
    const int    ns   = params.nspread;

    // Pre-compute 1/φ̂(k) on the host (this is O(N) and not on the hot path)
    Kokkos::View<double*, HostSpace> deconv_h("deconv_h", N);
    for (int i = 0; i < N; ++i) {
        int k = i - N / 2;
        double phi_hat = es_kernel_ft(k, nf, beta, ns);
        deconv_h(i) = 1.0 / phi_hat;
    }

    // Copy correction factors to the execution space
    Kokkos::View<double*, MemSpace> deconv("deconv", N);
    Kokkos::deep_copy(deconv, deconv_h);

    // Parallel extraction + correction
    Kokkos::parallel_for("deconvolve_type1",
        Kokkos::RangePolicy<ExecSpace>(0, N),
        KOKKOS_LAMBDA(const int i) {
            const int k   = i - N / 2;
            // Map centred freq to FFT index: k≥0 → k, k<0 → k+nf
            const int idx = (k >= 0) ? k : k + nf;
            // G(k) = Φ(k)·f(k) → f(k) = G(k)/Φ(k) = G(k)·deconv(k).
            // No extra 1/nf: FFTW is unnormalised, but that cancels exactly
            // against the same factor in the spreading→DFT chain.
            output(i) = grid(idx) * deconv(i);
        });
    Kokkos::fence();
}

/// Type-2 amplification: deconvolve input modes and scatter onto fine grid
/// (zero-padded).
///
/// @param input   input modes (size N, centred)
/// @param grid    output fine grid (size nf, zeroed then filled)
/// @param N       number of input modes
/// @param params  internal NUFFT parameters
inline void amplify_type2(
    const ComplexView& input,
    const ComplexView& grid,
    int N,
    const NufftParams& params)
{
    const int    nf   = params.nf;
    const double beta = params.beta;
    const int    ns   = params.nspread;

    // Zero the fine grid (zero-padding for the modes outside [−N/2, N/2−1])
    Kokkos::deep_copy(grid, Kokkos::complex<double>(0.0, 0.0));

    // Pre-compute 1/φ̂(k)
    Kokkos::View<double*, HostSpace> deconv_h("deconv_h", N);
    for (int i = 0; i < N; ++i) {
        int k = i - N / 2;
        deconv_h(i) = 1.0 / es_kernel_ft(k, nf, beta, ns);
    }
    Kokkos::View<double*, MemSpace> deconv("deconv", N);
    Kokkos::deep_copy(deconv, deconv_h);

    Kokkos::parallel_for("amplify_type2",
        Kokkos::RangePolicy<ExecSpace>(0, N),
        KOKKOS_LAMBDA(const int i) {
            const int k   = i - N / 2;
            const int idx = (k >= 0) ? k : k + nf;
            grid(idx) = input(i) * deconv(i);
        });
    Kokkos::fence();
}

/// Batch Type-1 deconvolution: extract N modes from ntransf fine grids.
///
/// grid is [ntransf, nf], output is [ntransf, N] (both LayoutRight).
/// Deconvolution factors deconv[N] are the same for all transforms — they
/// are computed on the host once and copied to device before the parallel loop.
inline void deconvolve_type1_batch(
    const ComplexView2D& grid,
    const ComplexView2D& output,
    int N,
    const NufftParams& params,
    int ntransf)
{
    const int    nf   = params.nf;
    const double beta = params.beta;
    const int    ns   = params.nspread;

    // Precompute 1/φ̂(k) on host — O(N), not on the hot path
    Kokkos::View<double*, HostSpace> deconv_h("deconv_h", N);
    for (int i = 0; i < N; ++i) {
        int k = i - N / 2;
        deconv_h(i) = 1.0 / es_kernel_ft(k, nf, beta, ns);
    }
    Kokkos::View<double*, MemSpace> deconv("deconv", N);
    Kokkos::deep_copy(deconv, deconv_h);

    using Policy = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>;
    Kokkos::parallel_for("deconvolve_type1_batch",
        Policy({0, 0}, {ntransf, N}),
        KOKKOS_LAMBDA(const int t, const int i) {
            const int k   = i - N / 2;
            const int idx = (k >= 0) ? k : k + nf;
            output(t, i)  = grid(t, idx) * deconv(i);
        });
    Kokkos::fence();
}

/// Batch Type-2 amplification: deconvolve input modes and scatter onto ntransf
/// fine grids (zero-padded).
///
/// input is [ntransf, N], grid is [ntransf, nf] (both LayoutRight).
inline void amplify_type2_batch(
    const ComplexView2D& input,
    const ComplexView2D& grid,
    int N,
    const NufftParams& params,
    int ntransf)
{
    const int    nf   = params.nf;
    const double beta = params.beta;
    const int    ns   = params.nspread;

    Kokkos::deep_copy(grid, Kokkos::complex<double>(0.0, 0.0));

    Kokkos::View<double*, HostSpace> deconv_h("deconv_h", N);
    for (int i = 0; i < N; ++i) {
        int k = i - N / 2;
        deconv_h(i) = 1.0 / es_kernel_ft(k, nf, beta, ns);
    }
    Kokkos::View<double*, MemSpace> deconv("deconv", N);
    Kokkos::deep_copy(deconv, deconv_h);

    using Policy = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>;
    Kokkos::parallel_for("amplify_type2_batch",
        Policy({0, 0}, {ntransf, N}),
        KOKKOS_LAMBDA(const int t, const int i) {
            const int k   = i - N / 2;
            const int idx = (k >= 0) ? k : k + nf;
            grid(t, idx)  = input(t, i) * deconv(i);
        });
    Kokkos::fence();
}

} // namespace nufftkokkos
