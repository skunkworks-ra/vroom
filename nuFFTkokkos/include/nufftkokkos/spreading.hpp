// spreading.hpp — Spreading (Type-1) and interpolation (Type-2) operations
//
// These are the compute-intensive kernels of the NUFFT.  They map between
// non-uniformly-sampled point data and a fine uniform grid.
//
// Type-1 (spreading / adjoint):
//   For each nonuniform point (x_j, c_j), add c_j · φ(m − x̃_j) to nearby
//   grid cells.  Multiple points may hit the same cell, so we use atomics.
//
// Type-2 (interpolation):
//   For each nonuniform point x_j, gather the weighted sum
//     c_j = Σ_m  grid[m] · φ(m − x̃_j)
//   over the kernel support.  Each output is independent → no atomics needed.
//
// Both kernels iterate over the M nonuniform points in a Kokkos parallel_for
// with an inner serial loop over the w kernel entries.  This is efficient
// when M ≫ w (the typical case).
#pragma once

#include "types.hpp"
#include "kernels.hpp"
#include <Kokkos_Core.hpp>

namespace nufftkokkos {

// ---------------------------------------------------------------------------
// Point rescaling
// ---------------------------------------------------------------------------

/// Rescale nonuniform points from the mathematical domain [−π, π] to the
/// fine-grid index domain [0, nf).
///
/// The mapping is:  x̃ = (x + π) · nf / (2π)
///
/// After rescaling, grid index 0 corresponds to x = −π and nf to x = +π.
inline void rescale_points(const RealView& x_in, const RealView& x_out, int nf) {
    const int M = x_in.extent(0);
    const double scale = static_cast<double>(nf) / (2.0 * M_PI);  // maps [−π,π] → [−nf/2, nf/2)

    Kokkos::parallel_for("rescale_points",
        Kokkos::RangePolicy<ExecSpace>(0, M),
        KOKKOS_LAMBDA(const int j) {
            // Map x ∈ [−π, π] → x̃ ∈ [−nf/2, nf/2).
            // No +π shift: x=0 lands at grid index 0, negatives wrap via modulo.
            // This ensures exp(−2πikx̃/nf) = exp(−ikx), with no extra phase factor.
            x_out(j) = x_in(j) * scale;
        });
    Kokkos::fence();
}

// ---------------------------------------------------------------------------
// Type-1 spreading
// ---------------------------------------------------------------------------

/// Spread nonuniform point strengths onto the fine grid (Type-1).
///
/// For each source point j:
///   grid[m] += c_j · φ(m − x̃_j)     for m in the kernel support
///
/// Uses Kokkos::atomic_add because distinct threads may write to the same
/// grid cell.  On CPUs with OpenMP this compiles to omp atomic; on GPUs
/// it compiles to atomicAdd.
inline void spread_type1(
    const RealView&    x_rescaled,
    const ComplexView& strengths,
    const ComplexView& grid,
    const NufftParams& params)
{
    const int    M    = x_rescaled.extent(0);
    const int    nf   = params.nf;
    const int    ns   = params.nspread;
    const double beta = params.beta;

    // Zero the grid
    Kokkos::deep_copy(grid, Kokkos::complex<double>(0.0, 0.0));

    Kokkos::parallel_for("spread_type1",
        Kokkos::RangePolicy<ExecSpace>(0, M),
        KOKKOS_LAMBDA(const int j) {
            const double                  xj = x_rescaled(j);
            const Kokkos::complex<double> cj = strengths(j);

            // Floor-based kernel centering: the leftmost grid point of the
            // kernel support is  i1 = ceil(x̃_j − ns/2) = floor(x̃_j − ns/2) + 1.
            //
            // Using floating-point 0.5*ns (not integer ns/2) is essential for
            // correctness with odd ns: integer division truncates, causing the
            // window to shift by one cell for x̃_j with fractional part < 0.5.
            const int i1 = static_cast<int>(Kokkos::floor(xj - 0.5 * ns)) + 1;

            for (int dx = 0; dx < ns; ++dx) {
                const int    m    = i1 + dx;
                const double dist = static_cast<double>(m) - xj;
                const double ker  = es_kernel(dist, beta, ns);

                // Periodic wrap into [0, nf)
                const int mg = ((m % nf) + nf) % nf;

                Kokkos::atomic_add(&grid(mg).real(), cj.real() * ker);
                Kokkos::atomic_add(&grid(mg).imag(), cj.imag() * ker);
            }
        });
    Kokkos::fence();
}

// ---------------------------------------------------------------------------
// Type-2 interpolation
// ---------------------------------------------------------------------------

/// Interpolate from the fine grid at nonuniform locations (Type-2).
///
/// For each target point j:
///   output_j = Σ_m  grid[m] · φ(m − x̃_j)
///
/// Each output point is independent, so no atomics are needed — this is
/// embarrassingly parallel and typically bandwidth-limited on GPUs.
inline void interpolate_type2(
    const RealView&    x_rescaled,
    const ComplexView& grid,
    const ComplexView& output,
    const NufftParams& params)
{
    const int    M    = x_rescaled.extent(0);
    const int    nf   = params.nf;
    const int    ns   = params.nspread;
    const double beta = params.beta;

    Kokkos::parallel_for("interpolate_type2",
        Kokkos::RangePolicy<ExecSpace>(0, M),
        KOKKOS_LAMBDA(const int j) {
            const double xj = x_rescaled(j);
            // Floor-based centering — mirrors spread_type1 exactly.
            // Use 0.5*ns (floating-point) so odd ns is handled correctly.
            const int i1 = static_cast<int>(Kokkos::floor(xj - 0.5 * ns)) + 1;

            Kokkos::complex<double> val(0.0, 0.0);
            for (int dx = 0; dx < ns; ++dx) {
                const int    m    = i1 + dx;
                const double dist = static_cast<double>(m) - xj;
                const double ker  = es_kernel(dist, beta, ns);
                const int    mg   = ((m % nf) + nf) % nf;
                val += grid(mg) * ker;
            }
            output(j) = val;
        });
    Kokkos::fence();
}

// ---------------------------------------------------------------------------
// Batch Type-1 spreading
// ---------------------------------------------------------------------------

/// Spread ntransf sets of strengths onto ntransf fine grids (Type-1 batch).
///
/// All transforms share the same rescaled nonuniform points x_rescaled [M].
/// strengths is [ntransf, M] (LayoutRight) and grid is [ntransf, nf].
///
/// The MDRangePolicy iterates over (t, j) pairs so both the batch dimension
/// and the point dimension are parallelised.  Atomics on grid(t, mg) are
/// independent across t, so there is no cross-transform contention.
inline void spread_type1_batch(
    const RealView&     x_rescaled,
    const ComplexView2D& strengths,
    const ComplexView2D& grid,
    const NufftParams&  params,
    int                 ntransf)
{
    const int    M    = x_rescaled.extent(0);
    const int    nf   = params.nf;
    const int    ns   = params.nspread;
    const double beta = params.beta;

    // Zero all ntransf grids
    Kokkos::deep_copy(grid, Kokkos::complex<double>(0.0, 0.0));

    using Policy = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>;
    Kokkos::parallel_for("spread_type1_batch",
        Policy({0, 0}, {ntransf, M}),
        KOKKOS_LAMBDA(const int t, const int j) {
            const double                  xj = x_rescaled(j);
            const Kokkos::complex<double> cj = strengths(t, j);
            const int i1 = static_cast<int>(Kokkos::floor(xj - 0.5 * ns)) + 1;

            for (int dx = 0; dx < ns; ++dx) {
                const int    m    = i1 + dx;
                const double dist = static_cast<double>(m) - xj;
                const double ker  = es_kernel(dist, beta, ns);
                const int    mg   = ((m % nf) + nf) % nf;

                Kokkos::atomic_add(&grid(t, mg).real(), cj.real() * ker);
                Kokkos::atomic_add(&grid(t, mg).imag(), cj.imag() * ker);
            }
        });
    Kokkos::fence();
}

// ---------------------------------------------------------------------------
// Batch Type-2 interpolation
// ---------------------------------------------------------------------------

/// Interpolate from ntransf fine grids at shared nonuniform locations (Type-2 batch).
///
/// grid is [ntransf, nf], output is [ntransf, M] (LayoutRight).
/// Each output(t, j) is independent — no atomics needed.
inline void interpolate_type2_batch(
    const RealView&     x_rescaled,
    const ComplexView2D& grid,
    const ComplexView2D& output,
    const NufftParams&  params,
    int                 ntransf)
{
    const int    M    = x_rescaled.extent(0);
    const int    nf   = params.nf;
    const int    ns   = params.nspread;
    const double beta = params.beta;

    using Policy = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>;
    Kokkos::parallel_for("interpolate_type2_batch",
        Policy({0, 0}, {ntransf, M}),
        KOKKOS_LAMBDA(const int t, const int j) {
            const double xj = x_rescaled(j);
            const int i1 = static_cast<int>(Kokkos::floor(xj - 0.5 * ns)) + 1;

            Kokkos::complex<double> val(0.0, 0.0);
            for (int dx = 0; dx < ns; ++dx) {
                const int    m    = i1 + dx;
                const double dist = static_cast<double>(m) - xj;
                const double ker  = es_kernel(dist, beta, ns);
                const int    mg   = ((m % nf) + nf) % nf;
                val += grid(t, mg) * ker;
            }
            output(t, j) = val;
        });
    Kokkos::fence();
}

} // namespace nufftkokkos
