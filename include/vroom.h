#ifndef VROOM_H
#define VROOM_H

#include <cstddef>

// ============================================================================
// CONFIGURATION & DATA STRUCTURES
// ============================================================================

struct CubeInfo {
    int nfreq;      // Number of frequency channels
    int ny;         // Spatial Y dimension
    int nx;         // Spatial X dimension
    size_t npix;    // Total pixels (ny * nx)
    size_t nelems;  // Total elements (nfreq * ny * nx)
};

struct FaradayConfig {
    float phi_min;      // Minimum Faraday depth [rad/m²]
    float phi_max;      // Maximum Faraday depth [rad/m²]
    float dphi;         // Faraday depth resolution [rad/m²]
    int nphi;           // Number of Faraday depth channels
};

struct CleanConfig {
    float gain;             // Loop gain (typically 0.1)
    float threshold_rel;    // Stopping threshold as fraction of initial peak
    int max_iter;           // Maximum iterations per pixel
};

// Theoretical RMSF (same for all pixels if uniform weighting)
struct RMSF {
    float* rmsf_real;       // RMSF real part [nphi]
    float* rmsf_imag;       // RMSF imaginary part [nphi]
    float* rmsf_amp;        // |RMSF| [nphi]
    float fwhm;             // FWHM of main lobe [rad/m²]
    float max_scale;        // Maximum recoverable scale
};

#endif // VROOM_H
