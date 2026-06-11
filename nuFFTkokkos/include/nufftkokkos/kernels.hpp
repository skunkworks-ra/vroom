// kernels.hpp — Exponential-of-semicircle (ES) kernel and its Fourier transform
//
// The ES kernel, introduced by Barnett (2021), is the spreading/interpolation
// kernel used by modern NUFFT libraries.  It is defined as:
//
//   φ(z) = exp(β · (√(1 − (2z/w)²) − 1))   for |z| ≤ w/2
//         = 0                                  otherwise
//
// Key properties:
//   • Smooth, compactly supported → small spreading width w
//   • Its Fourier transform is known in closed form (via I₀ Bessel function)
//     → enables exact deconvolution (no iterative correction needed)
//   • Near-optimal: for a given w, the choice β ≈ 2.30·w minimises the
//     max aliasing error when σ = 2.0
//
// The Fourier transform of φ is:
//
//   φ̂(ξ) ∝ exp(−β) · I₀(√(β² − (wξ/2)²))    when |wξ/2| < β
//         ∝ exp(−β) · J₀(√((wξ/2)² − β²))     when |wξ/2| > β
//
// where I₀ is the modified Bessel function of the first kind and J₀ is
// the ordinary Bessel function.  We evaluate these via their rapidly
// convergent Taylor series.
#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <cmath>

namespace nufftkokkos {

// ---------------------------------------------------------------------------
// ES kernel — device-callable
// ---------------------------------------------------------------------------

/// Evaluate the ES kernel at distance z from the kernel centre.
///
/// @param z     signed distance from kernel centre (grid units)
/// @param beta  shape parameter β
/// @param w     full kernel width w (integer)
/// @return      φ(z)
KOKKOS_INLINE_FUNCTION
double es_kernel(double z, double beta, int w) {
    const double hw = 0.5 * w;
    if (Kokkos::abs(z) >= hw) return 0.0;

    const double r = 2.0 * z / w;          // normalised to (−1, 1)
    double arg = 1.0 - r * r;
    if (arg <= 0.0) return 0.0;            // guard FP edge case

    return Kokkos::exp(beta * (Kokkos::sqrt(arg) - 1.0));
}

// ---------------------------------------------------------------------------
// Fourier transform of ES kernel — host-only (used in deconvolution setup)
// ---------------------------------------------------------------------------

// 32-point Gauss-Legendre nodes and weights on [−1, 1].
//
// These are the standard tabulated values.  With 32 points the quadrature
// integrates degree-≤63 polynomials exactly; in practice the ES kernel's
// cosine transform converges to full double precision for ns ≤ 14.
static const double GL_NODES[32] = {
    -0.99726386184948156, -0.98561151154526834, -0.96476225558750643,
    -0.93490607593773969, -0.89632115576605213, -0.84936761373257132,
    -0.79448379596794241, -0.73218211874028969, -0.66304426693021520,
    -0.58771575724076233, -0.50689990893222939, -0.42135127613063535,
    -0.33186860228212765, -0.23928736225213707, -0.14447196158279649,
    -0.04830766568773832,  0.04830766568773832,  0.14447196158279649,
     0.23928736225213707,  0.33186860228212765,  0.42135127613063535,
     0.50689990893222939,  0.58771575724076233,  0.66304426693021520,
     0.73218211874028969,  0.79448379596794241,  0.84936761373257132,
     0.89632115576605213,  0.93490607593773969,  0.96476225558750643,
     0.98561151154526834,  0.99726386184948156
};
static const double GL_WEIGHTS[32] = {
    0.00701861000947009, 0.01627439473090567, 0.02539206530926206,
    0.03427386291302143, 0.04283589802222668, 0.05099805926237617,
    0.05868409347853554, 0.06582222277636184, 0.07234579410884850,
    0.07819389578707031, 0.08331192422694676, 0.08765209300440381,
    0.09117387869576388, 0.09384439908080457, 0.09563872007927485,
    0.09654008851472780, 0.09654008851472780, 0.09563872007927485,
    0.09384439908080457, 0.09117387869576388, 0.08765209300440381,
    0.08331192422694676, 0.07819389578707031, 0.07234579410884850,
    0.06582222277636184, 0.05868409347853554, 0.05099805926237617,
    0.04283589802222668, 0.03427386291302143, 0.02539206530926206,
    0.01627439473090567, 0.00701861000947009
};

/// Evaluate the FT of the ES kernel at frequency index k (centred convention).
///
/// We compute the cosine transform directly by 32-point Gauss-Legendre
/// quadrature on [−w/2, w/2]:
///
///   φ̂(ξ) = ∫_{−w/2}^{w/2} φ(z) · cos(ξz) dz
///          = (w/2) · Σ_i wᵢ · φ(w/2 · tᵢ) · cos(ξ · w/2 · tᵢ)
///
/// where tᵢ ∈ (−1, 1) are the GL nodes and wᵢ are the GL weights.
///
/// @param k     centred integer frequency (−N/2 … N/2−1)
/// @param nf    fine-grid size
/// @param beta  ES shape parameter β
/// @param w     kernel width
/// @return      φ̂ evaluated at the frequency corresponding to mode k
inline double es_kernel_ft(int k, int nf, double beta, int w) {
    const double xi     = 2.0 * M_PI * k / static_cast<double>(nf);
    const double half_w = 0.5 * static_cast<double>(w);

    double sum = 0.0;
    for (int i = 0; i < 32; ++i) {
        const double t   = GL_NODES[i];      // node on (−1, 1)
        const double z   = half_w * t;       // physical position in (−w/2, w/2)
        const double arg = 1.0 - t * t;      // = 1 − (2z/w)²
        // φ(z) > 0 iff arg > 0; guard against floating-point underflow at
        // the boundary where arg ≈ 0.
        if (arg <= 0.0) continue;
        const double phi = std::exp(beta * (std::sqrt(arg) - 1.0));
        sum += GL_WEIGHTS[i] * phi * std::cos(xi * z);
    }
    // Jacobian of the change of variables dt→dz = half_w.
    return sum * half_w;
}

} // namespace nufftkokkos
