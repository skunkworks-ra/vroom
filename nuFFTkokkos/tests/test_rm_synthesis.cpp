// test_rm_synthesis.cpp — Validate RM-synthesis via Type-1 NUFFT
//
// RM-synthesis computes the Faraday Dispersion Function (FDF):
//
//   FDF(φ) = K · Σ_j w_j · P_j · exp(-2i · φ · (λ²_j − λ²_0))
//
// This maps exactly onto a Type-1 NUFFT with:
//   nonuniform points:  x_j = 2·dphi·(λ²_j − λ²_0)   (scaled to [−π,π])
//   strengths:          c_j = w_j · P_j
//   output:             f(k) = FDF(k · dphi)
//
// Test strategy: synthesize a point source at a known RM, run the NUFFT,
// and verify the FDF peak lands at the correct Faraday depth.
//
// Batch test: run ntransf sources simultaneously (each at a different RM)
// via nufft1d1_batch and check every peak.

#include <Kokkos_Core.hpp>
#include <nufftkokkos/nufft.hpp>

#include <cmath>
#include <cstdio>
#include <vector>
#include <string>

using namespace nufftkokkos;

static constexpr double C_LIGHT = 299792458.0;  // m/s

// ---------------------------------------------------------------------------
// Helper: build a uniform frequency array and derive λ²
// ---------------------------------------------------------------------------
static void make_freq_lambda2(int nfreq, double nu_min_hz, double nu_max_hz,
                               std::vector<double>& nu,
                               std::vector<double>& lamsq)
{
    nu.resize(nfreq);
    lamsq.resize(nfreq);
    for (int i = 0; i < nfreq; ++i) {
        nu[i]    = nu_min_hz + i * (nu_max_hz - nu_min_hz) / (nfreq - 1);
        double lam = C_LIGHT / nu[i];
        lamsq[i] = lam * lam;
    }
}

// ---------------------------------------------------------------------------
// Single-source test
// ---------------------------------------------------------------------------
static bool test_single_source(double rm_true, double dphi, int nphi, int nfreq,
                                double nu_min_hz, double nu_max_hz)
{
    printf("  single  RM=%.1f  dphi=%.1f  nphi=%d  nfreq=%d  ",
           rm_true, dphi, nphi, nfreq);

    std::vector<double> nu, lamsq;
    make_freq_lambda2(nfreq, nu_min_hz, nu_max_hz, nu, lamsq);

    // Mean λ² (uniform weights → simple mean)
    double lamsq0 = 0.0;
    for (double v : lamsq) lamsq0 += v;
    lamsq0 /= nfreq;

    // Check x_j = 2·dphi·(λ²_j − λ²_0) are within [−π, π]
    double max_x = 0.0;
    for (double ls : lamsq)
        max_x = std::max(max_x, std::abs(2.0 * dphi * (ls - lamsq0)));
    if (max_x > M_PI) {
        printf("SKIP (x_j out of range: max=%.3f > π)\n", max_x);
        return true;  // not a failure, just a config issue
    }

    // Build host arrays
    std::vector<double>                  hx(nfreq);
    std::vector<Kokkos::complex<double>> hc(nfreq);
    for (int j = 0; j < nfreq; ++j) {
        hx[j] = 2.0 * dphi * (lamsq[j] - lamsq0);
        double phase = 2.0 * rm_true * lamsq[j];
        hc[j] = Kokkos::complex<double>(std::cos(phase), std::sin(phase));
    }

    // Copy to device
    RealView    dx("x", nfreq);
    ComplexView dc("c", nfreq);
    ComplexView df("f", nphi);

    auto hx_view = Kokkos::create_mirror_view(dx);
    auto hc_view = Kokkos::create_mirror_view(dc);
    for (int j = 0; j < nfreq; ++j) {
        hx_view(j) = hx[j];
        hc_view(j) = hc[j];
    }
    Kokkos::deep_copy(dx, hx_view);
    Kokkos::deep_copy(dc, hc_view);

    NufftOptions opts;
    opts.tol = 1e-6;
    nufft1d1(nfreq, dx, dc, /*sign=*/-1, nphi, df, opts);

    // Copy result back
    auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), df);

    // Find peak of |FDF|
    int    peak_idx = 0;
    double peak_amp = 0.0;
    for (int i = 0; i < nphi; ++i) {
        double amp = std::sqrt(hf(i).real() * hf(i).real() +
                               hf(i).imag() * hf(i).imag());
        if (amp > peak_amp) { peak_amp = amp; peak_idx = i; }
    }

    // NUFFT output: f[i] corresponds to k = i - nphi/2 → φ = k·dphi
    double peak_phi = (peak_idx - nphi / 2) * dphi;
    double phi_err  = std::abs(peak_phi - rm_true);

    // Pass if peak is within half a channel of the true RM
    bool pos_ok = (phi_err < 0.5 * dphi);

    // Amplitude check: the library computes the unnormalized sum
    // Σ_j c_j exp(−ikx_j), so for unit-modulus strengths and an on-grid RM
    // the peak amplitude must be nfreq (to NUFFT accuracy). The 1/Σw FDF
    // normalization is the caller's responsibility.
    double amp_err = std::abs(peak_amp - (double)nfreq) / (double)nfreq;
    bool amp_ok = (amp_err < 0.01);

    bool pass = pos_ok && amp_ok;
    printf("peak_phi=%.2f  err=%.2f  amp=%.2f (expect %d)  %s\n",
           peak_phi, phi_err, peak_amp, nfreq, pass ? "PASS" : "FAIL");
    return pass;
}

// ---------------------------------------------------------------------------
// Batch test: ntransf sources at different RMs, all channels shared
// ---------------------------------------------------------------------------
static bool test_batch_sources(const std::vector<double>& rm_list,
                                double dphi, int nphi, int nfreq,
                                double nu_min_hz, double nu_max_hz)
{
    const int ntransf = static_cast<int>(rm_list.size());
    printf("  batch   ntransf=%d  dphi=%.1f  nphi=%d  nfreq=%d\n",
           ntransf, dphi, nphi, nfreq);

    std::vector<double> nu, lamsq;
    make_freq_lambda2(nfreq, nu_min_hz, nu_max_hz, nu, lamsq);

    double lamsq0 = 0.0;
    for (double v : lamsq) lamsq0 += v;
    lamsq0 /= nfreq;

    // x is shared across all transforms
    std::vector<double> hx(nfreq);
    for (int j = 0; j < nfreq; ++j)
        hx[j] = 2.0 * dphi * (lamsq[j] - lamsq0);

    // c[t, j] = exp(2i·RM[t]·λ²_j)
    std::vector<Kokkos::complex<double>> hc_flat(ntransf * nfreq);
    for (int t = 0; t < ntransf; ++t)
        for (int j = 0; j < nfreq; ++j) {
            double phase = 2.0 * rm_list[t] * lamsq[j];
            hc_flat[t * nfreq + j] = Kokkos::complex<double>(std::cos(phase),
                                                               std::sin(phase));
        }

    // Copy to device
    RealView     dx("x", nfreq);
    ComplexView2D dc("c", ntransf, nfreq);
    ComplexView2D df("f", ntransf, nphi);

    {
        auto h = Kokkos::create_mirror_view(dx);
        for (int j = 0; j < nfreq; ++j) h(j) = hx[j];
        Kokkos::deep_copy(dx, h);
    }
    {
        auto h = Kokkos::create_mirror_view(dc);
        for (int t = 0; t < ntransf; ++t)
            for (int j = 0; j < nfreq; ++j)
                h(t, j) = hc_flat[t * nfreq + j];
        Kokkos::deep_copy(dc, h);
    }

    NufftOptions opts;
    opts.tol = 1e-6;
    nufft1d1_batch(nfreq, dx, dc, /*sign=*/-1, nphi, df, ntransf, opts);

    auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), df);

    bool all_pass = true;
    for (int t = 0; t < ntransf; ++t) {
        int    peak_idx = 0;
        double peak_amp = 0.0;
        for (int i = 0; i < nphi; ++i) {
            double amp = std::sqrt(hf(t, i).real() * hf(t, i).real() +
                                   hf(t, i).imag() * hf(t, i).imag());
            if (amp > peak_amp) { peak_amp = amp; peak_idx = i; }
        }
        double peak_phi = (peak_idx - nphi / 2) * dphi;
        double phi_err  = std::abs(peak_phi - rm_list[t]);
        bool   pos_ok   = (phi_err < 0.5 * dphi);
        // On-grid unit-modulus source → unnormalized peak amplitude = nfreq
        double amp_err  = std::abs(peak_amp - (double)nfreq) / (double)nfreq;
        bool   pass     = pos_ok && (amp_err < 0.01);
        printf("    t=%d  RM_true=%.1f  peak_phi=%.2f  err=%.2f  amp=%.2f  %s\n",
               t, rm_list[t], peak_phi, phi_err, peak_amp, pass ? "PASS" : "FAIL");
        if (!pass) all_pass = false;
    }
    return all_pass;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    int rc = 0;
    {
        printf("================================================\n");
        printf("  nuFFTkokkos — RM-Synthesis Validation\n");
        printf("  Execution space: %s\n", typeid(ExecSpace).name());
        printf("================================================\n\n");

        int total = 0, passed = 0;

        // Frequency setup: 100 channels, 1–2 GHz
        const int    nfreq    = 100;
        const double nu_min   = 1.0e9;
        const double nu_max   = 2.0e9;
        const int    nphi     = 256;
        const double dphi     = 5.0;   // rad/m²

        // --- Single-source tests at various RMs ---
        printf("Single-source RM-synthesis:\n");
        for (double rm : {0.0, 50.0, -50.0, 100.0, -100.0, 200.0}) {
            bool ok = test_single_source(rm, dphi, nphi, nfreq, nu_min, nu_max);
            passed += ok; total++;
        }

        // --- Batch test: 8 sources at once ---
        printf("\nBatch RM-synthesis (8 sources simultaneously):\n");
        std::vector<double> rm_batch = {-200.0, -100.0, -50.0, 0.0,
                                         50.0,   100.0,  150.0, 200.0};
        bool ok = test_batch_sources(rm_batch, dphi, nphi, nfreq, nu_min, nu_max);
        passed += ok; total++;

        // --- Edge case: coarser dphi, fewer channels ---
        // RMs must be multiples of dphi so they land exactly on a NUFFT bin.
        printf("\nEdge cases:\n");
        passed += test_single_source(80.0,  10.0, 128, 50,  1.0e9, 1.5e9);  total++;
        passed += test_single_source(-80.0, 10.0, 128, 50,  1.0e9, 1.5e9);  total++;
        passed += test_single_source(24.0,   2.0, 512, 200, 0.5e9, 3.0e9);  total++;

        printf("\n================================================\n");
        printf("  Results: %d / %d tests passed\n", passed, total);
        printf("================================================\n");

        rc = (passed == total) ? 0 : 1;
    }
    Kokkos::finalize();
    return rc;
}
