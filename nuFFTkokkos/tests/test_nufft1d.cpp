// test_nufft1d.cpp — Accuracy tests for 1-D Type-1 and Type-2 NUFFTs
//
// Each test generates random nonuniform points and random data, runs the
// fast NUFFT, then compares against a brute-force O(MN) direct summation.
// The relative L2 error must be within 10× the requested tolerance (a
// generous margin that accounts for the tolerance being a guideline, not
// a hard bound).
#include <Kokkos_Core.hpp>
#include <nufftkokkos/nufft.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace nufftkokkos;

// ---------------------------------------------------------------------------
// Direct (brute-force) reference implementations
// ---------------------------------------------------------------------------

/// Direct Type-1:  f(k) = Σ_j c_j · exp(sign · i · k · x_j)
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

/// Direct Type-2:  c_j = Σ_k f(k) · exp(sign · i · k · x_j)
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

/// Relative L2 error ‖a − b‖₂ / ‖b‖₂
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

/// Copy std::vector<double> → RealView on the default execution space.
static RealView reals_to_device(const std::vector<double>& v, const std::string& name) {
    RealView d(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
}

/// Copy std::vector<complex> → ComplexView on the default execution space.
static ComplexView complex_to_device(const std::vector<Kokkos::complex<double>>& v, const std::string& name) {
    ComplexView d(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
}

/// Copy ComplexView → std::vector
static std::vector<Kokkos::complex<double>> complex_to_host(const ComplexView& d) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
    std::vector<Kokkos::complex<double>> v(h.extent(0));
    for (size_t i = 0; i < v.size(); ++i) v[i] = h(i);
    return v;
}

// ---------------------------------------------------------------------------
// Test drivers
// ---------------------------------------------------------------------------

static bool test_type1(double tol, int M, int N, int sign) {
    printf("  Type-1  M=%-5d N=%-5d sign=%+d tol=%.0e  ", M, N, sign, tol);

    std::mt19937 rng(42 + N + M);
    std::uniform_real_distribution<double> xdist(-M_PI, M_PI);
    std::uniform_real_distribution<double> cdist(-1.0, 1.0);

    std::vector<double> hx(M);
    std::vector<Kokkos::complex<double>> hc(M);
    for (int j = 0; j < M; ++j) {
        hx[j] = xdist(rng);
        hc[j] = Kokkos::complex<double>(cdist(rng), cdist(rng));
    }

    auto dx = reals_to_device(hx, "x");
    auto dc = complex_to_device(hc, "c");
    ComplexView df("f", N);

    NufftOptions opts;
    opts.tol = tol;
    nufft1d1(M, dx, dc, sign, N, df, opts);

    auto result   = complex_to_host(df);
    auto expected = direct_type1(hx, hc, sign, N);
    double err    = rel_l2(result, expected);

    bool pass = (err < 10.0 * tol);
    printf("err = %.2e  %s\n", err, pass ? "PASS" : "FAIL");
    return pass;
}

static bool test_type2(double tol, int M, int N, int sign) {
    printf("  Type-2  M=%-5d N=%-5d sign=%+d tol=%.0e  ", M, N, sign, tol);

    std::mt19937 rng(99 + N + M);
    std::uniform_real_distribution<double> xdist(-M_PI, M_PI);
    std::uniform_real_distribution<double> fdist(-1.0, 1.0);

    std::vector<double> hx(M);
    std::vector<Kokkos::complex<double>> hf(N);
    for (int j = 0; j < M; ++j) hx[j] = xdist(rng);
    for (int i = 0; i < N; ++i) hf[i] = Kokkos::complex<double>(fdist(rng), fdist(rng));

    auto dx = reals_to_device(hx, "x");
    auto df = complex_to_device(hf, "f");
    ComplexView dc("c", M);

    NufftOptions opts;
    opts.tol = tol;
    nufft1d2(M, dx, dc, sign, N, df, opts);

    auto result   = complex_to_host(dc);
    auto expected = direct_type2(hx, hf, sign, N);
    double err    = rel_l2(result, expected);

    bool pass = (err < 10.0 * tol);
    printf("err = %.2e  %s\n", err, pass ? "PASS" : "FAIL");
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
        printf("  nuFFTkokkos — Accuracy Tests\n");
        printf("  Execution space: %s\n", typeid(ExecSpace).name());
        printf("================================================\n\n");

        int total = 0, passed = 0;

        // --- Type-1 across tolerances ---
        printf("Type-1 NUFFT (nonuniform -> uniform):\n");
        for (double tol : {1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12}) {
            passed += test_type1(tol, 1000, 512, -1);  total++;
        }
        // sign = +1
        passed += test_type1(1e-6, 1000, 512, +1);  total++;
        // different M/N ratios
        passed += test_type1(1e-6,  500, 1024, -1);  total++;
        passed += test_type1(1e-6, 2000,  256, -1);  total++;

        // --- Type-2 across tolerances ---
        printf("\nType-2 NUFFT (uniform -> nonuniform):\n");
        for (double tol : {1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12}) {
            passed += test_type2(tol, 1000, 512, -1);  total++;
        }
        passed += test_type2(1e-6, 1000, 512, +1);  total++;

        printf("\n================================================\n");
        printf("  Results: %d / %d tests passed\n", passed, total);
        printf("================================================\n");

        rc = (passed == total) ? 0 : 1;
    }
    Kokkos::finalize();
    return rc;
}
