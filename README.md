# vroom — Kokkos RM-Synthesis + RM-CLEAN

<p align="center">
  <img src="assets/cat-driving-serious.gif" width="400"/>
</p>

Fast, portable RM-synthesis and Hogbom RM-CLEAN for radio polarimetry. Uses a custom NUFFT (Type-1, batched) so non-uniform λ² spacing costs O(N log N) instead of O(N²). Runs on CPU (OpenMP) or GPU (CUDA/HIP) from a single codebase via Kokkos — no code changes required to switch backends.

## Benchmarks on G71 (4800 × 4800 × 128 channels, 23 M pixels)

| Build | Speed | Wall time |
|-------|-------|-----------|
| CPU OpenMP (24 cores) — NUFFT only | 31 300 px/s | 12 min |
| **GPU CUDA (RTX 4060) — NUFFT only** | **176 700 px/s** | **2 min** |
| GPU CUDA — NUFFT + RM-CLEAN | 39 800 px/s | 9 min 38 s |

RM-CLEAN runs entirely on the GPU (one thread per pixel, Hogbom algorithm). No host↔device transfers between NUFFT and CLEAN.

---

## Requirements

### System dependencies (install once)

```bash
# GPU build — just CFITSIO (CUDA Toolkit must already be on the machine)
sudo apt install libcfitsio-dev

# CPU build — CFITSIO + FFTW3
sudo apt install libcfitsio-dev libfftw3-dev
```

If CUDA is already installed (`nvcc --version` works), the GPU build just works.

### Kokkos and KokkosFFT

By default, **CMake automatically downloads and builds Kokkos + KokkosFFT**. This works for development but not for distribution packages.

**For production packages**, provide pre-built Kokkos/KokkosFFT and use:

```bash
cmake .. \
  -DVROOM_REQUIRE_SYSTEM_DEPS=ON \
  -DKokkos_DIR=/path/to/kokkos/install/lib/cmake/Kokkos \
  -DKokkosFFT_DIR=/path/to/kokkosfft/install/lib/cmake/KokkosFFT
```

This **disables all FetchContent downloads**. CMake will fail if dependencies are not found (no fallback).

---

## Building

### CPU / OpenMP (default)

```bash
git clone <this-repo> vroom
cd vroom
mkdir build && cd build

cmake .. \
  -DVROOM_ENABLE_OPENMP=ON \
  -DCMAKE_BUILD_TYPE=Release

make -j$(nproc) vroom_kokkos
```

Binary: `build/vroom_kokkos`

### GPU / CUDA

You need to know your GPU's Kokkos architecture flag:

| GPU family | Flag |
|------------|------|
| RTX 40xx (Ada) | `-DKokkos_ARCH_ADA89=ON` |
| RTX 30xx (Ampere) | `-DKokkos_ARCH_AMPERE86=ON` |
| A100 | `-DKokkos_ARCH_AMPERE80=ON` |
| V100 | `-DKokkos_ARCH_VOLTA70=ON` |
| H100 | `-DKokkos_ARCH_HOPPER90=ON` |

```bash
mkdir build_cuda && cd build_cuda

cmake .. \
  -DVROOM_ENABLE_CUDA=ON \
  -DKokkos_ARCH_ADA89=ON \        # <-- change to match your GPU
  -DCMAKE_BUILD_TYPE=Release

make -j$(nproc) vroom_kokkos
```

Binary: `build_cuda/vroom_kokkos`

> **Tip**: if you have already built the nuFFTkokkos subproject separately, CMake reuses its downloaded Kokkos/KokkosFFT sources automatically (no re-clone).

### Installation

After building, install to system directories (default: `/usr/local`):

```bash
cd build  # or build_cuda
sudo make install
```

To install to a custom prefix:

```bash
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/.local
make -j$(nproc)
make install
```

The binary will be installed to `<prefix>/bin/vroom_kokkos` and headers to `<prefix>/include/vroom/`.

---

## Usage

```
vroom_kokkos -q Q.fits -u U.fits -f freq.txt -o output/prefix [options]

Required:
  -q FILE        Stokes Q cube (FITS, 3-D: nx × ny × nfreq)
  -u FILE        Stokes U cube (FITS, same shape as Q)
  -f FILE        Frequency file — one frequency in Hz per line
  -o PREFIX      Output file prefix (directory must exist)

Optional:
  -i FILE        Model I cube for fractional polarisation (Q/I, U/I)
  -w FILE        Per-channel weights (one weight per line, same order as -f)

Faraday grid:
  --phi-min V    Minimum Faraday depth [rad/m²]  (default: -500)
  --phi-max V    Maximum Faraday depth [rad/m²]  (default: +500)
  --dphi V       Faraday depth step [rad/m²]     (default: 5)
                 The grid is always symmetric about φ=0: the larger of
                 |phi-min|, |phi-max| sets the half-range.

RM-CLEAN:
  --no-clean     Skip RM-CLEAN (output dirty FDF peaks only)
  --gain V       CLEAN loop gain                 (default: 0.1)
  --threshold V  CLEAN stopping threshold        (default: 0.001 × peak)
  --maxiter N    Max CLEAN iterations per pixel  (default: 200)

Output:
  --save-rmsf    Save RMSF to <prefix>_rmsf.fits
  --save-fdf     Save FDF amplitude cubes:
                   <prefix>_fdf_dirty_amp.fits  (before RM-CLEAN)
                   <prefix>_fdf_clean_amp.fits  (after RM-CLEAN, if --no-clean not set)
                 (written in batches; G71 example ≈ 5.5 GB per cube)

  -h / --help    Print this message
```

### Example — G71 supernova remnant

```bash
mkdir -p /data/G71/rm_out

./vroom_kokkos \
  -q /data/G71/cube_Q.fits \
  -u /data/G71/cube_U.fits \
  -f /data/G71/freq.txt \
  -w /data/G71/weights.txt \
  -o /data/G71/rm_out/G71 \
  --phi-min -500 --phi-max 500 --dphi 5 \
  --save-rmsf
```

---

## Output files

All 2-D maps carry the full spatial WCS (RA/Dec) copied from the input Q cube.
The FDF amplitude cube additionally has a calibrated Faraday-depth axis.

| File | Description | Unit |
|------|-------------|------|
| `<prefix>_peak_rm.fits` | Dirty peak Faraday depth per pixel | rad/m² |
| `<prefix>_peak_pi.fits` | Dirty peak polarised intensity | Jy/beam |
| `<prefix>_clean_peak_rm.fits` | Cleaned peak Faraday depth (if CLEAN enabled) | rad/m² |
| `<prefix>_clean_peak_pi.fits` | Cleaned peak polarised intensity (if CLEAN enabled) | Jy/beam |
| `<prefix>_rmsf.fits` | RMSF amplitude / real / imag (3 extensions, doubled φ grid) | — |
| `<prefix>_fdf_dirty_amp.fits` | Dirty FDF amplitude cube [nx, ny, nphi] (if --save-fdf) | Jy/beam |
| `<prefix>_fdf_clean_amp.fits` | Cleaned FDF cube: residuals + restored (if --save-fdf and CLEAN enabled) | Jy/beam |

---

## Algorithm

### RM-synthesis via NUFFT

The Faraday Dispersion Function is:

```
F(φ) = K Σⱼ wⱼ Pⱼ exp(−2i φ (λ²ⱼ − λ²₀))
```

where P = Q + iU, λ² is wavelength-squared, and φ is Faraday depth.

This maps directly to a **Type-1 NUFFT** with nonuniform "frequencies" xⱼ = 2 dphi (λ²ⱼ − λ²₀) and uniform output at φₖ = (k − N/2) dphi. The nuFFTkokkos library (in `nuFFTkokkos/`) provides this via exponential-of-semicircle (ES) kernel spreading + FFT + deconvolution (Barnett et al. 2019), all running on the active Kokkos backend. The K = 1/Σwⱼ normalization is applied when packing the NUFFT input, so peak PI maps are in input flux units.

### GPU RM-CLEAN

After NUFFT, the dirty FDF lives on the GPU. RM-CLEAN is a `Kokkos::parallel_for` over pixels — one GPU thread per pixel runs the full Hogbom loop (find peak → subtract shifted RMSF → accumulate components) followed by Gaussian restoration. Results (peak RM and peak PI) are written to small device Views and copied back after each batch. The FDF itself never leaves the GPU between NUFFT and CLEAN.

### Bad-channel detection

Bad channels (NaN, zero weight) are detected before processing starts by sampling five pixels (image centre + the four quadrant centres); a channel is kept if Q and U are finite at any sampled pixel and its weight is positive. Only valid channels enter the NUFFT, giving the correct RMSF for the actual data.

### RM-CLEAN sidelobe subtraction

The RMSF is computed on a doubled Faraday-depth grid (2·nphi − 1 lags), so a CLEAN component at any φ has its sidelobes subtracted across the entire output range — no truncation at the grid edges. Peak positions (dirty and cleaned) are refined with three-point parabolic interpolation, giving sub-grid RM precision.

### Memory management

Batch size is computed automatically to use 75 % of free GPU memory (or 40 % of RAM for CPU builds). The memory budget accounts for all Kokkos Views live simultaneously: input polarisation (`c`), FDF (`f`), CLEAN components (`comp`), NUFFT fine grid, FFT scratch, and cuFFT workspace.

---

## Repository layout

```
src/vroom_kokkos.cpp  Main pipeline (NUFFT + RM-CLEAN + I/O dispatch)
src/io.cpp            FITS read/write with WCS handling
include/io.h          I/O function declarations
include/vroom.h       Shared data structures
nuFFTkokkos/          Header-only NUFFT library (Kokkos + KokkosFFT)
CMakeLists.txt        Top-level build (fetches Kokkos + KokkosFFT)
```
