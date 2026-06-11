// bench_nufft1d.cpp — Timing benchmark for nuFFTkokkos Type-1 and Type-2
//
// Runs multiple problem sizes and tolerances, reports median wall-clock time
// over several trials, and writes a JSON results file that the companion
// Python script (bench_vs_finufft.py) reads for comparison with FINUFFT.
#include <Kokkos_Core.hpp>
#include <nufftkokkos/nufft.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>
#include <algorithm>

using namespace nufftkokkos;
using Clock = std::chrono::high_resolution_clock;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Fill a device view with random data.
static RealView random_points(int M, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-M_PI, M_PI);

    RealView d("x", M);
    auto h = Kokkos::create_mirror_view(d);
    for (int j = 0; j < M; ++j) h(j) = dist(rng);
    Kokkos::deep_copy(d, h);
    return d;
}

static ComplexView random_complex(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    ComplexView d("c", n);
    auto h = Kokkos::create_mirror_view(d);
    for (int i = 0; i < n; ++i) h(i) = Kokkos::complex<double>(dist(rng), dist(rng));
    Kokkos::deep_copy(d, h);
    return d;
}

/// Median of a vector of doubles.
static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---------------------------------------------------------------------------
// Benchmark a single configuration
// ---------------------------------------------------------------------------
struct BenchResult {
    int    type;
    int    M;
    int    N;
    double tol;
    double time_ms;
};

static BenchResult bench_type1(int M, int N, double tol, int ntrials) {
    auto x = random_points(M, 42);
    auto c = random_complex(M, 7);
    ComplexView f("f", N);

    NufftOptions opts;
    opts.tol = tol;

    // Warm-up
    nufft1d1(M, x, c, -1, N, f, opts);

    std::vector<double> times;
    for (int t = 0; t < ntrials; ++t) {
        auto t0 = Clock::now();
        nufft1d1(M, x, c, -1, N, f, opts);
        auto t1 = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times.push_back(ms);
    }

    return {1, M, N, tol, median(times)};
}

static BenchResult bench_type2(int M, int N, double tol, int ntrials) {
    auto x = random_points(M, 42);
    auto f = random_complex(N, 7);
    ComplexView c("c", M);

    NufftOptions opts;
    opts.tol = tol;

    nufft1d2(M, x, c, -1, N, f, opts);

    std::vector<double> times;
    for (int t = 0; t < ntrials; ++t) {
        auto t0 = Clock::now();
        nufft1d2(M, x, c, -1, N, f, opts);
        auto t1 = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    return {2, M, N, tol, median(times)};
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        printf("======================================================\n");
        printf("  nuFFTkokkos — 1-D Benchmark\n");
        printf("  Execution space: %s\n", typeid(ExecSpace).name());
        printf("======================================================\n\n");

        const int ntrials = 7;   // odd for clean median

        // Problem sizes: M = N (square problems, typical use case)
        std::vector<int> sizes = {
            1000, 10000, 100000, 1000000, 10000000
        };
        std::vector<double> tols = {1e-6, 1e-12};

        std::vector<BenchResult> results;

        for (double tol : tols) {
            printf("--- tol = %.0e ---\n", tol);
            printf("%-6s  %10s  %10s  %12s\n", "Type", "M", "N", "Time (ms)");
            printf("------  ----------  ----------  ------------\n");

            for (int sz : sizes) {
                auto r1 = bench_type1(sz, sz, tol, ntrials);
                printf("  T1    %10d  %10d  %10.3f\n", r1.M, r1.N, r1.time_ms);
                results.push_back(r1);

                auto r2 = bench_type2(sz, sz, tol, ntrials);
                printf("  T2    %10d  %10d  %10.3f\n", r2.M, r2.N, r2.time_ms);
                results.push_back(r2);
            }
            printf("\n");
        }

        // Write JSON for the Python comparison script
        std::ofstream ofs("bench_kokkos_results.json");
        ofs << "[\n";
        for (size_t i = 0; i < results.size(); ++i) {
            auto& r = results[i];
            ofs << "  {\"type\": " << r.type
                << ", \"M\": "     << r.M
                << ", \"N\": "     << r.N
                << ", \"tol\": "   << r.tol
                << ", \"time_ms\": " << r.time_ms
                << "}";
            if (i + 1 < results.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "]\n";
        printf("Results written to bench_kokkos_results.json\n");
    }
    Kokkos::finalize();
    return 0;
}
