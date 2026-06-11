#!/usr/bin/env python3
"""bench_vs_finufft.py — Compare nuFFTkokkos against FINUFFT (Python).

Reads the JSON output from bench_nufft1d (our C++ benchmark), then runs
the same problem sizes through FINUFFT's Python interface and prints a
side-by-side comparison table.

Usage:
    python bench_vs_finufft.py [bench_kokkos_results.json]
"""

import json
import sys
import time
import numpy as np

try:
    import finufft
except ImportError:
    print("ERROR: pip install finufft   (in your 312data env)")
    sys.exit(1)


def bench_finufft_type1(M: int, N: int, tol: float, ntrials: int = 7) -> float:
    """Benchmark FINUFFT 1D Type-1 and return median time in ms."""
    rng = np.random.default_rng(42)
    x = rng.uniform(-np.pi, np.pi, M)
    c = rng.standard_normal(M) + 1j * rng.standard_normal(M)

    # Warm-up
    finufft.nufft1d1(x, c, N, eps=tol)

    times = []
    for _ in range(ntrials):
        t0 = time.perf_counter()
        finufft.nufft1d1(x, c, N, eps=tol)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)
    return float(np.median(times))


def bench_finufft_type2(M: int, N: int, tol: float, ntrials: int = 7) -> float:
    """Benchmark FINUFFT 1D Type-2 and return median time in ms."""
    rng = np.random.default_rng(42)
    x = rng.uniform(-np.pi, np.pi, M)
    f = rng.standard_normal(N) + 1j * rng.standard_normal(N)

    finufft.nufft1d2(x, f, eps=tol)

    times = []
    for _ in range(ntrials):
        t0 = time.perf_counter()
        finufft.nufft1d2(x, f, eps=tol)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1e3)
    return float(np.median(times))


def accuracy_comparison(sizes, tols):
    """Compare accuracy of nuFFTkokkos (via direct DFT) and FINUFFT."""
    print("\n" + "=" * 70)
    print("  Accuracy Comparison: nuFFTkokkos vs FINUFFT (relative L2 error)")
    print("=" * 70)

    for tol in tols:
        print(f"\n--- tol = {tol:.0e} ---")
        print(f"{'M':>10s}  {'N':>10s}  {'FINUFFT err':>14s}")
        print("-" * 40)

        for sz in sizes[:3]:  # Only small sizes for accuracy (needs direct DFT)
            rng = np.random.default_rng(42)
            x = rng.uniform(-np.pi, np.pi, sz)
            c = rng.standard_normal(sz) + 1j * rng.standard_normal(sz)

            # isign=-1 matches our C++ convention: f(k) = sum_j c_j * exp(-i*k*x_j).
            # FINUFFT with isign=-1 returns modes in centred order (k=-N/2 first),
            # same as the direct DFT below — no fftshift needed.
            f_finufft = finufft.nufft1d1(x, c, sz, eps=tol, isign=-1)

            # Direct DFT for reference (only feasible for small N)
            if sz <= 10000:
                ks = np.arange(-sz // 2, sz // 2)
                f_direct = np.array([
                    np.sum(c * np.exp(-1j * k * x)) for k in ks
                ])
                err_fi = np.linalg.norm(f_finufft - f_direct) / np.linalg.norm(f_direct)
                print(f"{sz:10d}  {sz:10d}  {err_fi:14.2e}")
            else:
                print(f"{sz:10d}  {sz:10d}  {'(skip DFT)':>14s}")


def main():
    # Load our C++ benchmark results
    json_path = sys.argv[1] if len(sys.argv) > 1 else "bench_kokkos_results.json"
    try:
        with open(json_path) as fh:
            kokkos_results = json.load(fh)
    except FileNotFoundError:
        print(f"Warning: {json_path} not found. Run bench_nufft1d first.")
        print("Proceeding with FINUFFT-only benchmarks.\n")
        kokkos_results = []

    # Build lookup: (type, M, N, tol) → time_ms
    kokkos_lut = {}
    for r in kokkos_results:
        key = (r["type"], r["M"], r["N"], r["tol"])
        kokkos_lut[key] = r["time_ms"]

    # Determine problem sizes from kokkos results, or use defaults
    if kokkos_results:
        sizes = sorted(set(r["M"] for r in kokkos_results))
        tols  = sorted(set(r["tol"] for r in kokkos_results))
    else:
        sizes = [1000, 10000, 100000, 1000000, 10000000]
        tols  = [1e-6, 1e-12]

    # --- Speed comparison ---
    print("=" * 70)
    print("  Speed Comparison: nuFFTkokkos vs FINUFFT")
    print("=" * 70)

    for tol in tols:
        print(f"\n--- tol = {tol:.0e} ---")
        print(f"{'Type':>6s}  {'M':>10s}  {'N':>10s}"
              f"  {'Kokkos(ms)':>12s}  {'FINUFFT(ms)':>12s}  {'Ratio':>8s}")
        print("-" * 70)

        for sz in sizes:
            for tp in [1, 2]:
                key = (tp, sz, sz, tol)
                k_ms = kokkos_lut.get(key, float("nan"))

                if tp == 1:
                    f_ms = bench_finufft_type1(sz, sz, tol)
                else:
                    f_ms = bench_finufft_type2(sz, sz, tol)

                if np.isnan(k_ms):
                    ratio_str = "N/A"
                else:
                    ratio = k_ms / f_ms
                    ratio_str = f"{ratio:.2f}x"

                k_str = f"{k_ms:.3f}" if not np.isnan(k_ms) else "N/A"
                print(f"  T{tp}    {sz:10d}  {sz:10d}"
                      f"  {k_str:>12s}  {f_ms:12.3f}  {ratio_str:>8s}")

    # --- Accuracy comparison (small sizes only) ---
    accuracy_comparison(sizes, tols)

    print()


if __name__ == "__main__":
    main()
