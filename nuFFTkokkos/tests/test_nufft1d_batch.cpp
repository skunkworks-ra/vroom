// test_nufft1d_batch.cpp — Accuracy tests for the batched 1-D NUFFT API
//
// Two verification strategies:
//
//   1. Consistency: nufft1d1_batch result for transform t must match
//      nufft1d1 called individually with the same x and c[t].
//
//   2. Direct: each batch output is compared against brute-force O(MN)
//      summation to verify numerical accuracy.
#include <Kokkos_Core.hpp>
#include <nufftkokkos/nufft.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <string>

using namespace nufftkokkos;

// ---------------------------------------------------------------------------
// Direct reference implementations (host, O(MN))
// ---------------------------------------------------------------------------

static std::vector<Kokkos::complex<double>> direct_type1(
    const std::vector<double>& x,
    const std::vector<Kokkos::complex<double>>& c,
    int sign, int N)
{
    const int M = static_cast<int>(x.size());
    std::vector<Kokkos::complex<double>> f(N);
    for (int i = 0; i < N; ++i) {
        int k = i - N / 2;
        Kokkos::complex<double> sum(0.0, 0.0);
        for (int j = 0; j < M; ++j) {
            double phase = sign * k * x[j];
            sum += c[j] * Kokkos::complex<double>(std::cos(phase), std::sin(phase));
        }
        f[i] = sum;
    }
    return f;
}

static std::vector<Kokkos::complex<double>> direct_type2(
    const std::vector<double>& x,
    const std::vector<Kokkos::complex<double>>& fk,
    int sign, int N)
{
    const int M = static_cast<int>(x.size());
    std::vector<Kokkos::complex<double>> c(M);
    for (int j = 0; j < M; ++j) {
        Kokkos::complex<double> sum(0.0, 0.0);
        for (int i = 0; i < N; ++i) {
            int k = i - N / 2;
            double phase = sign * k * x[j];
            sum += fk[i] * Kokkos::complex<double>(std::cos(phase), std::sin(phase));
        }
        c[j] = sum;
    }
    return c;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static double rel_l2(
    const std::vector<Kokkos::complex<double>>& a,
    const std::vector<Kokkos::complex<double>>& b)
{
    double err = 0.0, nrm = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        auto d = a[i] - b[i];
        err += d.real() * d.real() + d.imag() * d.imag();
        nrm += b[i].real() * b[i].real() + b[i].imag() * b[i].imag();
    }
    return std::sqrt(err / std::max(nrm, 1e-300));
}

// Copy std::vector<double> → RealView
static RealView to_device_real(const std::vector<double>& v, const std::string& name) {
    RealView d(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
}

// Copy std::vector<complex> → ComplexView (1-D)
static ComplexView to_device_cx(const std::vector<Kokkos::complex<double>>& v,
                                const std::string& name) {
    ComplexView d(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
}

// Extract row t from ComplexView2D → std::vector<complex>
static std::vector<Kokkos::complex<double>> row_to_host(
    const ComplexView2D& d, int t)
{
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
    std::vector<Kokkos::complex<double>> v(h.extent(1));
    for (size_t i = 0; i < v.size(); ++i) v[i] = h(t, i);
    return v;
}

// Copy ComplexView → std::vector
static std::vector<Kokkos::complex<double>> to_host_cx(const ComplexView& d) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
    std::vector<Kokkos::complex<double>> v(h.extent(0));
    for (size_t i = 0; i < v.size(); ++i) v[i] = h(i);
    return v;
}

// ---------------------------------------------------------------------------
// Test: batch Type-1 consistency with individual calls
// ---------------------------------------------------------------------------
// For each transform t, the batch result must match a single-transform call.

static bool test_type1_batch_vs_single(double tol, int M, int N, int ntransf, int sign) {
    printf("  Type-1 batch  M=%-4d N=%-4d ntransf=%-3d sign=%+d tol=%.0e  ",
           M, N, ntransf, sign, tol);

    std::mt19937 rng(42 + N + M + ntransf);
    std::uniform_real_distribution<double> xd(-M_PI, M_PI), cd(-1.0, 1.0);

    // Shared nonuniform points
    std::vector<double> hx(M);
    for (auto& v : hx) v = xd(rng);

    // Per-transform strengths [ntransf, M]
    std::vector<std::vector<Kokkos::complex<double>>> hc(ntransf, std::vector<Kokkos::complex<double>>(M));
    for (auto& row : hc)
        for (auto& v : row) v = Kokkos::complex<double>(cd(rng), cd(rng));

    // Build 2-D device views
    RealView dx = to_device_real(hx, "x");

    ComplexView2D dc2d(Kokkos::view_alloc("c_batch", Kokkos::WithoutInitializing), ntransf, M);
    ComplexView2D df2d(Kokkos::view_alloc("f_batch", Kokkos::WithoutInitializing), ntransf, N);
    {
        auto hc2d = Kokkos::create_mirror_view(dc2d);
        for (int t = 0; t < ntransf; ++t)
            for (int j = 0; j < M; ++j)
                hc2d(t, j) = hc[t][j];
        Kokkos::deep_copy(dc2d, hc2d);
    }

    NufftOptions opts;
    opts.tol = tol;

    // Run batch transform
    nufft1d1_batch(M, dx, dc2d, sign, N, df2d, ntransf, opts);

    // Compare each row against individual nufft1d1
    double max_err = 0.0;
    for (int t = 0; t < ntransf; ++t) {
        auto dc1 = to_device_cx(hc[t], "c_single");
        ComplexView df1("f_single", N);
        nufft1d1(M, dx, dc1, sign, N, df1, opts);

        auto batch_row  = row_to_host(df2d, t);
        auto single_row = to_host_cx(df1);
        double err = rel_l2(batch_row, single_row);
        if (err > max_err) max_err = err;
    }

    // Consistency threshold: batch and single should agree to ~machine epsilon
    bool pass = (max_err < 1e-12);
    printf("max_err_vs_single = %.2e  %s\n", max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// ---------------------------------------------------------------------------
// Test: batch Type-1 accuracy vs direct summation
// ---------------------------------------------------------------------------

static bool test_type1_batch_vs_direct(double tol, int M, int N, int ntransf, int sign) {
    printf("  Type-1 batch  M=%-4d N=%-4d ntransf=%-3d sign=%+d tol=%.0e  ",
           M, N, ntransf, sign, tol);

    std::mt19937 rng(77 + N + M + ntransf);
    std::uniform_real_distribution<double> xd(-M_PI, M_PI), cd(-1.0, 1.0);

    std::vector<double> hx(M);
    for (auto& v : hx) v = xd(rng);

    std::vector<std::vector<Kokkos::complex<double>>> hc(ntransf,
        std::vector<Kokkos::complex<double>>(M));
    for (auto& row : hc)
        for (auto& v : row) v = Kokkos::complex<double>(cd(rng), cd(rng));

    RealView dx = to_device_real(hx, "x");

    ComplexView2D dc2d(Kokkos::view_alloc("c_batch", Kokkos::WithoutInitializing), ntransf, M);
    ComplexView2D df2d(Kokkos::view_alloc("f_batch", Kokkos::WithoutInitializing), ntransf, N);
    {
        auto hc2d = Kokkos::create_mirror_view(dc2d);
        for (int t = 0; t < ntransf; ++t)
            for (int j = 0; j < M; ++j)
                hc2d(t, j) = hc[t][j];
        Kokkos::deep_copy(dc2d, hc2d);
    }

    NufftOptions opts;
    opts.tol = tol;
    nufft1d1_batch(M, dx, dc2d, sign, N, df2d, ntransf, opts);

    double max_err = 0.0;
    for (int t = 0; t < ntransf; ++t) {
        auto result   = row_to_host(df2d, t);
        auto expected = direct_type1(hx, hc[t], sign, N);
        double err = rel_l2(result, expected);
        if (err > max_err) max_err = err;
    }

    bool pass = (max_err < 10.0 * tol);
    printf("max_err_vs_direct = %.2e  %s\n", max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// ---------------------------------------------------------------------------
// Test: batch Type-2 consistency with individual calls
// ---------------------------------------------------------------------------

static bool test_type2_batch_vs_single(double tol, int M, int N, int ntransf, int sign) {
    printf("  Type-2 batch  M=%-4d N=%-4d ntransf=%-3d sign=%+d tol=%.0e  ",
           M, N, ntransf, sign, tol);

    std::mt19937 rng(55 + N + M + ntransf);
    std::uniform_real_distribution<double> xd(-M_PI, M_PI), fd(-1.0, 1.0);

    std::vector<double> hx(M);
    for (auto& v : hx) v = xd(rng);

    std::vector<std::vector<Kokkos::complex<double>>> hf(ntransf,
        std::vector<Kokkos::complex<double>>(N));
    for (auto& row : hf)
        for (auto& v : row) v = Kokkos::complex<double>(fd(rng), fd(rng));

    RealView dx = to_device_real(hx, "x");

    ComplexView2D df2d(Kokkos::view_alloc("f_batch", Kokkos::WithoutInitializing), ntransf, N);
    ComplexView2D dc2d(Kokkos::view_alloc("c_batch", Kokkos::WithoutInitializing), ntransf, M);
    {
        auto hf2d = Kokkos::create_mirror_view(df2d);
        for (int t = 0; t < ntransf; ++t)
            for (int i = 0; i < N; ++i)
                hf2d(t, i) = hf[t][i];
        Kokkos::deep_copy(df2d, hf2d);
    }

    NufftOptions opts;
    opts.tol = tol;
    nufft1d2_batch(M, dx, dc2d, sign, N, df2d, ntransf, opts);

    double max_err = 0.0;
    for (int t = 0; t < ntransf; ++t) {
        auto df1 = to_device_cx(hf[t], "f_single");
        ComplexView dc1("c_single", M);
        nufft1d2(M, dx, dc1, sign, N, df1, opts);

        auto batch_row  = row_to_host(dc2d, t);
        auto single_row = to_host_cx(dc1);
        double err = rel_l2(batch_row, single_row);
        if (err > max_err) max_err = err;
    }

    bool pass = (max_err < 1e-12);
    printf("max_err_vs_single = %.2e  %s\n", max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    int rc = 0;
    {
        printf("================================================\n");
        printf("  nuFFTkokkos — Batch API Accuracy Tests\n");
        printf("  Execution space: %s\n", typeid(ExecSpace).name());
        printf("================================================\n\n");

        int total = 0, passed = 0;

        // --- Type-1 batch vs single ---
        printf("Type-1 batch: consistency with individual nufft1d1 calls\n");
        passed += test_type1_batch_vs_single(1e-6, 1000, 512, 1,   -1); total++;
        passed += test_type1_batch_vs_single(1e-6, 1000, 512, 4,   -1); total++;
        passed += test_type1_batch_vs_single(1e-6, 1000, 512, 16,  -1); total++;
        passed += test_type1_batch_vs_single(1e-6, 1000, 512, 128, -1); total++;
        passed += test_type1_batch_vs_single(1e-6, 1000, 512, 1,   +1); total++;
        passed += test_type1_batch_vs_single(1e-6,  500, 256, 8,   -1); total++;

        // --- Type-1 batch vs direct (accuracy) ---
        printf("\nType-1 batch: accuracy vs brute-force direct summation\n");
        for (double tol : {1e-2, 1e-4, 1e-6, 1e-8}) {
            passed += test_type1_batch_vs_direct(tol, 500, 256, 8, -1); total++;
        }
        passed += test_type1_batch_vs_direct(1e-6, 1000, 512, 128, -1); total++;
        passed += test_type1_batch_vs_direct(1e-6, 2000, 256,   8, -1); total++;

        // --- Type-2 batch vs single ---
        printf("\nType-2 batch: consistency with individual nufft1d2 calls\n");
        passed += test_type2_batch_vs_single(1e-6, 1000, 512, 1,   -1); total++;
        passed += test_type2_batch_vs_single(1e-6, 1000, 512, 16,  -1); total++;
        passed += test_type2_batch_vs_single(1e-6, 1000, 512, 128, -1); total++;
        passed += test_type2_batch_vs_single(1e-6, 1000, 512, 1,   +1); total++;

        printf("\n================================================\n");
        printf("  Results: %d / %d tests passed\n", passed, total);
        printf("================================================\n");

        rc = (passed == total) ? 0 : 1;
    }
    Kokkos::finalize();
    return rc;
}
