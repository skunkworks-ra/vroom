// vroom_kokkos.cpp — Kokkos-portable RM-synthesis + RM-CLEAN
//
// Pipeline:
//   read FITS cubes → batch pixels → NUFFT (Type-1, batched) → RM-CLEAN (Hogbom)
//   → write peak_rm / peak_pi / clean_peak_rm / clean_peak_pi maps
//
// No CUDA required. Runs on any Kokkos backend (OpenMP, CUDA, HIP, Serial).

#include <Kokkos_Core.hpp>
#include <nufftkokkos/nufft.hpp>

#include "io.h"
#include "vroom.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <numeric>
#include <vector>
#include <complex>
#include <algorithm>
#include <chrono>
#include <sys/sysinfo.h>

using namespace nufftkokkos;

static constexpr double C_LIGHT = 299792458.0;

// =============================================================================
// Memory helpers
// =============================================================================

static size_t available_ram_bytes() {
    struct sysinfo si;
    if (sysinfo(&si) == 0)
        return (size_t)si.freeram * si.mem_unit;
    return (size_t)8 << 30;
}

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
static size_t available_device_bytes() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) return free_b;
    return (size_t)4 << 30;
}
#endif

// Batch size sized so Kokkos Views (c, f, fine_grids) fit in the active memory space.
static int auto_batch_size(int nfreq, int nphi) {
    // nuFFTkokkos fine grid: nf = ceil(2.0 * nphi), rounded to even
    int nf_raw = 2 * nphi;
    if (nf_raw % 2 != 0) nf_raw++;
    // Per-pixel device memory (Kokkos Views + cuFFT workspace, all complex<double>=16B):
    //   c[ntransf,nfreq]  +  f[ntransf,nphi]  +  comp[ntransf,nphi]
    //   +  grids[ntransf,nf]  +  fft_batch_tmp[ntransf,nf]  +  cuFFT workspace (~nf)
    //   +  clean-FDF amplitude capture [ntransf,nphi] floats
    size_t per_pix_dev = (size_t)(nfreq + 2 * nphi + 3 * nf_raw) * 16
                       + (size_t)nphi * 4;
    // Per-pixel host scratch for CLEAN (res_re/im, comp_re/im) + float Q/U
    size_t per_pix_host = (size_t)(nphi * 4) * 8 + (size_t)nfreq * 8;

#ifdef KOKKOS_ENABLE_CUDA
    size_t avail_dev  = available_device_bytes() * 75 / 100;  // 75% of free VRAM
    size_t avail_host = available_ram_bytes()    * 5  / 10;   // 50% of RAM
    int batch_dev  = (int)(avail_dev  / per_pix_dev);
    int batch_host = (int)(avail_host / per_pix_host);
    int batch = std::min(batch_dev, batch_host);
#else
    size_t avail = available_ram_bytes() * 4 / 10;
    int batch = (int)(avail / (per_pix_dev + per_pix_host));
#endif

    batch = std::max(512, batch);
    batch = (batch / 512) * 512;
    return batch;
}

// =============================================================================
// RMSF — direct DFT on host (cheap: nrmsf * nfreq, run once)
// =============================================================================

struct RMSFData {
    // Computed on a doubled grid (2*nphi - 1 lags, lag 0 at index `centre`)
    // so RM-CLEAN can subtract sidelobes at every lag |m - kp| <= nphi-1
    // for a peak at any position kp (Heald 2009 convention).
    std::vector<double> re, im, amp;
    int centre = 0;
    double fwhm = 0.0;
    double max_scale = 0.0;
};

static RMSFData compute_rmsf(
    const std::vector<double>& lamsq,
    const std::vector<double>& weights,
    double lamsq0, int nphi, double dphi)
{
    int nfreq = (int)lamsq.size();
    double sum_w = 0.0;
    for (double w : weights) sum_w += w;
    double K = (sum_w > 0.0) ? 1.0 / sum_w : 1.0;

    int nrmsf = 2 * nphi - 1;

    RMSFData r;
    r.centre = nphi - 1;
    r.re.resize(nrmsf); r.im.resize(nrmsf); r.amp.resize(nrmsf);

    for (int i = 0; i < nrmsf; i++) {
        double phi = (i - r.centre) * dphi;
        double re = 0.0, im = 0.0;
        for (int j = 0; j < nfreq; j++) {
            double ang = -2.0 * phi * (lamsq[j] - lamsq0);
            re += K * weights[j] * std::cos(ang);
            im += K * weights[j] * std::sin(ang);
        }
        r.re[i] = re; r.im[i] = im;
        r.amp[i] = std::hypot(re, im);
    }

    // FWHM via half-max crossing from centre outward
    int peak = r.centre;
    double half = r.amp[peak] * 0.5;
    int left = peak, right = peak;
    for (int i = peak; i >= 0; i--) { if (r.amp[i] < half) { left  = i; break; } }
    for (int i = peak; i < nrmsf; i++) { if (r.amp[i] < half) { right = i; break; } }
    r.fwhm = (double)(right - left) * dphi;

    // Max recoverable scale (Faraday thick component)
    double delta_lamsq_min = 1e30;
    for (int j = 1; j < nfreq; j++) {
        double d = std::abs(lamsq[j] - lamsq[j-1]);
        if (d > 0.0 && d < delta_lamsq_min) delta_lamsq_min = d;
    }
    r.max_scale = (delta_lamsq_min < 1e29) ? M_PI / delta_lamsq_min : 0.0;

    return r;
}


// =============================================================================
// Main pipeline class
// =============================================================================

struct KokkosRMPipeline {
    // Config
    FaradayConfig  faraday;
    CleanConfig    clean;
    bool do_rmclean      = true;
    bool normalize_by_i  = false;
    bool save_rmsf_flag  = false;
    bool save_fdf_flag   = false;
    char output_prefix[256] = {};

    // Cube geometry
    CubeInfo cube;

    // Frequency / lambda² data (valid channels only)
    std::vector<float>  freq_valid;
    std::vector<double> lamsq_valid;
    std::vector<double> weights_valid;
    double lamsq0      = 0.0;
    double weight_norm = 1.0;   // K = 1 / Σw — FDF normalization (B&dB 2005)
    int    nfreq_orig  = 0;
    int    nfreq_valid = 0;
    std::vector<int> chan_map;  // valid → original channel index

    // RMSF
    RMSFData rmsf;

    // NUFFT x-coordinates: x[j] = 2*dphi*(lamsq[j] - lamsq0)  in [-pi, pi]
    std::vector<double> nufft_x;

    // File paths
    const char* q_file = nullptr;
    const char* u_file = nullptr;
    const char* i_file = nullptr;

    // FDF batched writers (opened during init, closed in write_outputs)
    struct FdfWriters {
        void* dirty = nullptr;
        void* clean = nullptr;
    } fdf_writers;
    std::vector<float> fdf_batch;  // [batch_size * nphi], dirty-FDF staging buffer

    // Outputs (full map, accumulated)
    std::vector<float> out_peak_rm, out_peak_pi;
    std::vector<float> out_clean_peak_rm, out_clean_peak_pi;

    ~KokkosRMPipeline() {
        // Normally closed in write_outputs(); this catches early-error exits
        // so partially-written FDF files are still finalized.
        if (fdf_writers.dirty) fdf_batch_writer_close(fdf_writers.dirty);
        if (fdf_writers.clean) fdf_batch_writer_close(fdf_writers.clean);
    }

    bool init(
        const char* q, const char* u, const char* freq_file,
        const char* i_f, const char* w_file)
    {
        q_file = q; u_file = u; i_file = i_f;

        printf("=== vroom_kokkos: Kokkos RM-synthesis + RM-CLEAN ===\n");
        printf("  Execution space: %s\n\n", typeid(ExecSpace).name());

        // ---- Frequencies ----
        float* raw_freq = nullptr;
        int    raw_nfreq = 0;
        if (read_frequencies(freq_file, &raw_freq, &raw_nfreq) != 0)
            return false;
        nfreq_orig = raw_nfreq;
        printf("Frequencies: %d channels (%.1f – %.1f MHz)\n",
               raw_nfreq, raw_freq[0]/1e6, raw_freq[raw_nfreq-1]/1e6);

        // ---- Cube dimensions (header only) ----
        if (read_fits_cube_info(q_file, &cube) != 0) {
            free(raw_freq);
            return false;
        }
        printf("Cube: %d × %d × %d  (%.2f GB / Stokes)\n",
               cube.nx, cube.ny, cube.nfreq,
               cube.nelems * 4.0 / 1e9);

        if (cube.nfreq != raw_nfreq) {
            fprintf(stderr, "Freq mismatch: cube=%d, file=%d\n", cube.nfreq, raw_nfreq);
            free(raw_freq); return false;
        }

        // ---- Weights ----
        float* raw_w = nullptr;
        if (w_file && read_weights(w_file, &raw_w, raw_nfreq) != 0) {
            fprintf(stderr, "ERROR: could not read weights file '%s' "
                    "(refusing to silently fall back to uniform weights)\n", w_file);
            free(raw_freq); return false;
        }
        std::vector<float> all_weights(raw_nfreq, 1.0f);
        if (raw_w) { std::copy(raw_w, raw_w+raw_nfreq, all_weights.begin()); free(raw_w); }

        // ---- Detect bad channels from sample-pixel spectra ----
        // A channel is valid if its weight is positive and Q/U are finite at
        // ANY sampled pixel — a single blanked pixel (e.g. masked centre)
        // must not invalidate a channel for the whole map.
        {
            const int sy[5] = {cube.ny/2, cube.ny/4, cube.ny/4, (3*cube.ny)/4, (3*cube.ny)/4};
            const int sx[5] = {cube.nx/2, cube.nx/4, (3*cube.nx)/4, cube.nx/4, (3*cube.nx)/4};
            std::vector<char>  chan_ok(raw_nfreq, 0);
            std::vector<float> sq(raw_nfreq), su(raw_nfreq);
            std::vector<int>   all_chans(raw_nfreq);
            std::iota(all_chans.begin(), all_chans.end(), 0);

            for (int s = 0; s < 5; s++) {
                int px = sy[s] * cube.nx + sx[s];
                if (read_fits_cube_batch_fast(q_file, sq.data(), cube.nx, cube.ny,
                                              px, 1, all_chans.data(), raw_nfreq, raw_nfreq) != 0 ||
                    read_fits_cube_batch_fast(u_file, su.data(), cube.nx, cube.ny,
                                              px, 1, all_chans.data(), raw_nfreq, raw_nfreq) != 0) {
                    fprintf(stderr, "Failed reading sample spectra for channel detection\n");
                    free(raw_freq); return false;
                }
                for (int i = 0; i < raw_nfreq; i++)
                    if (std::isfinite(sq[i]) && std::isfinite(su[i])) chan_ok[i] = 1;
            }
            for (int i = 0; i < raw_nfreq; i++)
                if (chan_ok[i] && all_weights[i] > 0.0f) chan_map.push_back(i);
        }
        nfreq_valid = (int)chan_map.size();
        printf("Valid channels: %d / %d\n", nfreq_valid, raw_nfreq);
        if (nfreq_valid < 2) {
            fprintf(stderr, "Too few valid channels\n");
            free(raw_freq); return false;
        }

        // ---- Compact to valid channels ----
        freq_valid.resize(nfreq_valid);
        weights_valid.resize(nfreq_valid);
        for (int i = 0; i < nfreq_valid; i++) {
            freq_valid[i]    = raw_freq[chan_map[i]];
            weights_valid[i] = (double)all_weights[chan_map[i]];
        }
        free(raw_freq);

        // ---- Lambda² ----
        lamsq_valid.resize(nfreq_valid);
        double sw = 0.0, swl = 0.0;
        for (int i = 0; i < nfreq_valid; i++) {
            double lam = C_LIGHT / freq_valid[i];
            lamsq_valid[i] = lam * lam;
            sw  += weights_valid[i];
            swl += weights_valid[i] * lamsq_valid[i];
        }
        lamsq0      = swl / sw;
        weight_norm = 1.0 / sw;
        printf("λ²: %.4f – %.4f m²  (mean %.4f)\n",
               lamsq_valid.back(), lamsq_valid.front(), lamsq0);

        // ---- Faraday grid (symmetric about phi=0, odd nphi) ----
        {
            float req_min = faraday.phi_min, req_max = faraday.phi_max;
            float half = std::max(std::abs(req_min), std::abs(req_max));
            int   M    = (int)(half / faraday.dphi);
            faraday.nphi    = 2 * M + 1;
            faraday.phi_min = -(float)M * faraday.dphi;
            faraday.phi_max =  (float)M * faraday.dphi;
            if (std::abs(req_min + req_max) > 0.5f * faraday.dphi)
                printf("NOTE: Faraday grid is symmetric about phi=0; "
                       "requested [%.1f, %.1f] expanded to [%.1f, %.1f]\n",
                       req_min, req_max, faraday.phi_min, faraday.phi_max);
        }
        printf("Faraday grid: %.1f to %.1f  dphi=%.1f  nphi=%d\n",
               faraday.phi_min, faraday.phi_max, faraday.dphi, faraday.nphi);

        // ---- NUFFT x-coordinates ----
        nufft_x.resize(nfreq_valid);
        double dphi = faraday.dphi;
        double x_max = 0.0;
        for (int j = 0; j < nfreq_valid; j++) {
            nufft_x[j] = 2.0 * dphi * (lamsq_valid[j] - lamsq0);
            x_max = std::max(x_max, std::abs(nufft_x[j]));
        }
        if (x_max > M_PI) {
            fprintf(stderr, "ERROR: |x_j|_max=%.3f > π.  "
                    "Reduce dphi (currently %.1f rad/m²).\n", x_max, dphi);
            return false;
        }
        printf("NUFFT |x|_max = %.3f / π = %.3f  [constraint: < 1]\n",
               x_max, x_max / M_PI);

        // ---- RMSF (doubled grid for CLEAN) ----
        rmsf = compute_rmsf(lamsq_valid, weights_valid, lamsq0,
                            faraday.nphi, dphi);
        printf("RMSF: FWHM=%.1f rad/m²  max_scale=%.1f rad/m²\n",
               rmsf.fwhm, rmsf.max_scale);

        normalize_by_i = (i_file != nullptr);
        printf("Normalization: %s\n\n", normalize_by_i ? "Q/I, U/I" : "none");

        // ---- Output maps ----
        size_t npix = cube.npix;
        out_peak_rm.assign(npix, NAN);
        out_peak_pi.assign(npix, NAN);
        if (do_rmclean) {
            out_clean_peak_rm.assign(npix, NAN);
            out_clean_peak_pi.assign(npix, NAN);
        }

        // ---- FDF amplitude cube (optional, batched writes) ----
        if (save_fdf_flag) {
            char fn[512];
            snprintf(fn, sizeof(fn), "%s_fdf_dirty_amp.fits", output_prefix);
            fdf_writers.dirty = fdf_batch_writer_open(fn, faraday.nphi, cube.ny, cube.nx,
                                              faraday, q_file, "Jy/beam");
            if (!fdf_writers.dirty) {
                fprintf(stderr, "WARNING: Failed to create dirty FDF file. Skipping --save-fdf.\n");
                save_fdf_flag = false;
            }
            if (do_rmclean && save_fdf_flag) {
                snprintf(fn, sizeof(fn), "%s_fdf_clean_amp.fits", output_prefix);
                fdf_writers.clean = fdf_batch_writer_open(fn, faraday.nphi, cube.ny, cube.nx,
                                                  faraday, q_file, "Jy/beam");
                if (!fdf_writers.clean) {
                    fprintf(stderr, "WARNING: Failed to create cleaned FDF file.\n");
                }
            }
        }

        // ---- Save RMSF ----
        if (save_rmsf_flag) {
            char fn[512];
            snprintf(fn, sizeof(fn), "%s_rmsf.fits", output_prefix);
            std::vector<float> fr(rmsf.re.begin(),  rmsf.re.end());
            std::vector<float> fi(rmsf.im.begin(),  rmsf.im.end());
            std::vector<float> fa(rmsf.amp.begin(), rmsf.amp.end());
            RMSF r;
            r.rmsf_real = fr.data(); r.rmsf_imag = fi.data(); r.rmsf_amp = fa.data();
            r.fwhm      = (float)rmsf.fwhm;
            r.max_scale = (float)rmsf.max_scale;
            // RMSF lives on the doubled grid: [-(nphi-1), +(nphi-1)] * dphi
            FaradayConfig fc;
            fc.nphi    = (int)rmsf.amp.size();
            fc.dphi    = faraday.dphi;
            fc.phi_min = -(float)rmsf.centre * faraday.dphi;
            fc.phi_max =  (float)rmsf.centre * faraday.dphi;
            ::save_rmsf(fn, r, fc);
            printf("Saved RMSF: %s\n", fn);
        }

        return true;
    }

    bool run() {
        int    nfreq = nfreq_valid;
        int    nphi  = faraday.nphi;
        double dphi  = faraday.dphi;
        int    nrmsf = (int)rmsf.amp.size();

        int batch_size = auto_batch_size(nfreq, nphi);
        // Cannot exceed total pixels
        batch_size = std::min(batch_size, (int)cube.npix);
        int total_batches = ((int)cube.npix + batch_size - 1) / batch_size;
        printf("Batch size: %d pixels  (%d batches)\n\n", batch_size, total_batches);

        // Restoring beam sigma in phi-bins
        double sigma_bins = rmsf.fwhm / (2.355 * dphi);
        if (sigma_bins < 0.5) sigma_bins = 0.5;

        const bool save_dirty_fdf = save_fdf_flag && fdf_writers.dirty;
        const bool save_clean_fdf = save_fdf_flag && do_rmclean && fdf_writers.clean;

        // ---- Precompute NUFFT x-coordinates on device ----
        RealView x_dev("x", nfreq);
        {
            auto xh = Kokkos::create_mirror_view(x_dev);
            for (int j = 0; j < nfreq; j++) xh(j) = nufft_x[j];
            Kokkos::deep_copy(x_dev, xh);
        }

        // ---- RMSF on device (doubled grid; uploaded once, shared across batches) ----
        Kokkos::View<double*, MemSpace> rmsf_re_dev("rmsf_re", nrmsf);
        Kokkos::View<double*, MemSpace> rmsf_im_dev("rmsf_im", nrmsf);
        {
            auto rh = Kokkos::create_mirror_view(rmsf_re_dev);
            auto ih = Kokkos::create_mirror_view(rmsf_im_dev);
            for (int k = 0; k < nrmsf; k++) { rh(k) = rmsf.re[k]; ih(k) = rmsf.im[k]; }
            Kokkos::deep_copy(rmsf_re_dev, rh);
            Kokkos::deep_copy(rmsf_im_dev, ih);
        }

        // ---- Per-pixel CLEAN component buffer on device ----
        ComplexView2D comp_dev("comp", batch_size, nphi);

        // ---- Scalar output Views on device (float); mirrors for readback ----
        Kokkos::View<float*, MemSpace> out_drm_dev("drm_dev", batch_size);
        Kokkos::View<float*, MemSpace> out_dpi_dev("dpi_dev", batch_size);
        Kokkos::View<float*, MemSpace> out_crm_dev("crm_dev", batch_size);
        Kokkos::View<float*, MemSpace> out_cpi_dev("cpi_dev", batch_size);
        auto out_drm_h = Kokkos::create_mirror_view(out_drm_dev);
        auto out_dpi_h = Kokkos::create_mirror_view(out_dpi_dev);
        auto out_crm_h = Kokkos::create_mirror_view(out_crm_dev);
        auto out_cpi_h = Kokkos::create_mirror_view(out_cpi_dev);

        // ---- Float input buffers for FITS reading ----
        std::vector<float> h_Q((size_t)batch_size * nfreq);
        std::vector<float> h_U((size_t)batch_size * nfreq);
        std::vector<float> h_I(normalize_by_i ? (size_t)batch_size * nfreq : 0);

        // ---- Kokkos views for NUFFT (allocated once at max batch_size; the
        //      last batch simply uses the first `count` rows) ----
        ComplexView2D c_dev("c", batch_size, nfreq);
        ComplexView2D f_dev("f", batch_size, nphi);
        auto c_h = Kokkos::create_mirror_view(c_dev);

        // ---- FDF capture buffers (only allocated when saving FDF cubes) ----
        if (save_dirty_fdf)
            fdf_batch.assign((size_t)batch_size * nphi, 0.0f);
        auto f_h = Kokkos::create_mirror_view(f_dev);  // dirty-FDF readback
        // Restored clean-FDF amplitude, written by the CLEAN kernel itself
        Kokkos::View<float**, Kokkos::LayoutRight, MemSpace>
            clean_amp_dev("clean_amp", save_clean_fdf ? batch_size : 0, nphi);
        auto clean_amp_h = Kokkos::create_mirror_view(clean_amp_dev);

        auto start_wall = std::chrono::high_resolution_clock::now();

        int processed = 0;
        for (int b = 0; b < total_batches; b++) {
            int start = b * batch_size;
            int count = std::min(batch_size, (int)cube.npix - start);

            // ---- Load FITS data for this batch ----
            if (read_fits_cube_batch_fast(q_file, h_Q.data(),
                    cube.nx, cube.ny, start, count,
                    chan_map.data(), nfreq, nfreq_orig) != 0) {
                fprintf(stderr, "Failed reading Q batch %d\n", b);
                return false;
            }
            if (read_fits_cube_batch_fast(u_file, h_U.data(),
                    cube.nx, cube.ny, start, count,
                    chan_map.data(), nfreq, nfreq_orig) != 0) {
                fprintf(stderr, "Failed reading U batch %d\n", b);
                return false;
            }
            if (normalize_by_i && i_file) {
                if (read_fits_cube_batch_fast(i_file, h_I.data(),
                        cube.nx, cube.ny, start, count,
                        chan_map.data(), nfreq, nfreq_orig) != 0) {
                    fprintf(stderr, "Failed reading I batch %d\n", b);
                    return false;
                }
            }

            // ---- Pack c[p, j] = K * w[j] * (Q + iU) / I (if normalizing) ----
            // K = 1/Σw makes the NUFFT output the properly normalized FDF
            // (Brentjens & de Bruyn 2005), so peak PI is in input flux units.
            {
                const double K = weight_norm;
                for (int p = 0; p < count; p++) {
                    for (int j = 0; j < nfreq; j++) {
                        double q = h_Q[(size_t)p * nfreq + j];
                        double u = h_U[(size_t)p * nfreq + j];
                        // Handle NaN pixels: treat as zero weight
                        if (!std::isfinite(q) || !std::isfinite(u)) { q = 0.0; u = 0.0; }
                        if (normalize_by_i) {
                            double iv = h_I[(size_t)p * nfreq + j];
                            if (std::isfinite(iv) && std::abs(iv) > 1e-10) {
                                q /= iv; u /= iv;
                            } else {
                                q = 0.0; u = 0.0;
                            }
                        }
                        c_h(p, j) = Kokkos::complex<double>(
                            K * weights_valid[j] * q,
                            K * weights_valid[j] * u);
                    }
                }
                Kokkos::deep_copy(c_dev, c_h);
            }

            // ---- NUFFT Type-1 batch: nonuniform (λ²) → uniform (φ) ----
            NufftOptions opts;
            opts.tol = 1e-6;
            nufft1d1_batch(nfreq, x_dev, c_dev, /*sign=*/-1,
                           nphi, f_dev, count, opts);

            // ---- Capture dirty FDF amplitude before CLEAN modifies f_dev ----
            if (save_dirty_fdf) {
                Kokkos::deep_copy(f_h, f_dev);
                for (int p = 0; p < count; p++)
                    for (int k = 0; k < nphi; k++) {
                        double re = f_h(p, k).real(), im = f_h(p, k).imag();
                        fdf_batch[(size_t)p * nphi + k] = (float)std::sqrt(re*re + im*im);
                    }
                if (fdf_batch_writer_append(fdf_writers.dirty, start, fdf_batch.data(), count, nphi) != 0) {
                    fprintf(stderr, "Failed to write dirty FDF batch %d\n", b);
                    return false;
                }
            }

            // ---- RM-CLEAN kernel — one thread per pixel ----
            {
                auto f_k       = f_dev;
                auto comp_k    = comp_dev;
                auto rmsf_re_k = rmsf_re_dev;
                auto rmsf_im_k = rmsf_im_dev;
                auto drm_k     = out_drm_dev;
                auto dpi_k     = out_dpi_dev;
                auto crm_k     = out_crm_dev;
                auto cpi_k     = out_cpi_dev;
                auto clamp_k   = clean_amp_dev;
                const int    nphi_k    = nphi;
                const int    centre_k  = nphi - 1;   // RMSF lag-0 index (doubled grid)
                const double dphi_k    = dphi;
                const double gain_k    = (double)clean.gain;
                const double thr_k     = (double)clean.threshold_rel;
                const int    maxiter_k = clean.max_iter;
                const double sigma_k   = sigma_bins;
                const bool   doclean_k = do_rmclean;
                const bool   saveamp_k = save_clean_fdf;

                Kokkos::parallel_for("rmclean",
                    Kokkos::RangePolicy<ExecSpace>(0, count),
                    KOKKOS_LAMBDA(int p) {
                        // Zero comp row for this pixel
                        for (int k = 0; k < nphi_k; k++)
                            comp_k(p, k) = Kokkos::complex<double>(0.0, 0.0);

                        // Find dirty peak (squared amplitude for argmax, sqrt once)
                        double dirty_sq = 0.0;
                        int dk = 0;
                        for (int k = 0; k < nphi_k; k++) {
                            double re = f_k(p, k).real(), im = f_k(p, k).imag();
                            double a = re*re + im*im;
                            if (a > dirty_sq) { dirty_sq = a; dk = k; }
                        }
                        double dirty_peak = sqrt(dirty_sq);

                        // Parabolic refinement → sub-grid peak RM and PI
                        double dk_ref  = (double)dk;
                        double dpi_val = dirty_peak;
                        if (dk > 0 && dk < nphi_k - 1) {
                            double r0 = f_k(p, dk-1).real(), i0 = f_k(p, dk-1).imag();
                            double r2 = f_k(p, dk+1).real(), i2 = f_k(p, dk+1).imag();
                            double y0 = sqrt(r0*r0 + i0*i0);
                            double y2 = sqrt(r2*r2 + i2*i2);
                            double denom = y0 - 2.0 * dirty_peak + y2;
                            if (denom < 0.0) {
                                double delta = 0.5 * (y0 - y2) / denom;
                                if (delta >  0.5) delta =  0.5;
                                if (delta < -0.5) delta = -0.5;
                                dk_ref += delta;
                                dpi_val = dirty_peak - 0.25 * (y0 - y2) * delta;
                            }
                        }
                        drm_k(p) = (float)((dk_ref - nphi_k / 2) * dphi_k);
                        dpi_k(p) = (float)dpi_val;

                        if (!doclean_k) {
                            crm_k(p) = 0.0f;
                            cpi_k(p) = 0.0f;
                            return;
                        }

                        const double threshold = thr_k * dirty_peak;

                        // Hogbom CLEAN — residual lives in f_k(p, :) in-place
                        for (int iter = 0; iter < maxiter_k; iter++) {
                            double peak_sq = 0.0;
                            int kp = 0;
                            for (int k = 0; k < nphi_k; k++) {
                                double re = f_k(p, k).real(), im = f_k(p, k).imag();
                                double a = re*re + im*im;
                                if (a > peak_sq) { peak_sq = a; kp = k; }
                            }
                            if (sqrt(peak_sq) < threshold) break;

                            double dr = gain_k * f_k(p, kp).real();
                            double di = gain_k * f_k(p, kp).imag();
                            comp_k(p, kp) += Kokkos::complex<double>(dr, di);

                            // Subtract the RMSF shifted to kp. The doubled
                            // RMSF grid covers every lag m-kp, so the index
                            // is always in [0, 2*nphi_k - 2].
                            for (int m = 0; m < nphi_k; m++) {
                                const int si = (m - kp) + centre_k;
                                double rr = rmsf_re_k(si);
                                double ri = rmsf_im_k(si);
                                auto v = f_k(p, m);
                                f_k(p, m) = Kokkos::complex<double>(
                                    v.real() - (dr * rr - di * ri),
                                    v.imag() - (dr * ri + di * rr));
                            }
                        }

                        // Restore: convolve comp with Gaussian beam + add residual
                        const int    half_win = (int)(4.0 * sigma_k) + 1;
                        const double inv2sig2 = 0.5 / (sigma_k * sigma_k);
                        double clean_sq = 0.0;
                        int ck = 0;

                        for (int m = 0; m < nphi_k; m++) {
                            double re = f_k(p, m).real(), im = f_k(p, m).imag();
                            int klo = m - half_win; if (klo < 0)       klo = 0;
                            int khi = m + half_win; if (khi >= nphi_k) khi = nphi_k - 1;
                            for (int k = klo; k <= khi; k++) {
                                auto cv = comp_k(p, k);
                                if (cv.real() == 0.0 && cv.imag() == 0.0) continue;
                                double d = (double)(m - k);
                                double g = exp(-d * d * inv2sig2);
                                re += cv.real() * g;
                                im += cv.imag() * g;
                            }
                            double a = re*re + im*im;
                            if (saveamp_k) clamp_k(p, m) = (float)sqrt(a);
                            if (a > clean_sq) { clean_sq = a; ck = m; }
                        }

                        // Parabolic refinement of the restored peak
                        double ck_ref  = (double)ck;
                        double cpi_val = sqrt(clean_sq);
                        if (ck > 0 && ck < nphi_k - 1) {
                            double yb[3];
                            for (int t = 0; t < 3; t++) {
                                int m = ck - 1 + t;
                                double re = f_k(p, m).real(), im = f_k(p, m).imag();
                                int klo = m - half_win; if (klo < 0)       klo = 0;
                                int khi = m + half_win; if (khi >= nphi_k) khi = nphi_k - 1;
                                for (int k = klo; k <= khi; k++) {
                                    auto cv = comp_k(p, k);
                                    if (cv.real() == 0.0 && cv.imag() == 0.0) continue;
                                    double d = (double)(m - k);
                                    double g = exp(-d * d * inv2sig2);
                                    re += cv.real() * g;
                                    im += cv.imag() * g;
                                }
                                yb[t] = sqrt(re*re + im*im);
                            }
                            double denom = yb[0] - 2.0 * yb[1] + yb[2];
                            if (denom < 0.0) {
                                double delta = 0.5 * (yb[0] - yb[2]) / denom;
                                if (delta >  0.5) delta =  0.5;
                                if (delta < -0.5) delta = -0.5;
                                ck_ref += delta;
                                cpi_val = yb[1] - 0.25 * (yb[0] - yb[2]) * delta;
                            }
                        }
                        crm_k(p) = (float)((ck_ref - nphi_k / 2) * dphi_k);
                        cpi_k(p) = (float)cpi_val;
                    });

                Kokkos::fence();
            }

            // ---- Write cleaned FDF amplitude (computed in the kernel) ----
            if (save_clean_fdf) {
                Kokkos::deep_copy(clean_amp_h, clean_amp_dev);
                // LayoutRight host mirror: rows are contiguous, so the first
                // `count` rows form a contiguous [count * nphi] buffer.
                if (fdf_batch_writer_append(fdf_writers.clean, start,
                                            clean_amp_h.data(), count, nphi) != 0) {
                    fprintf(stderr, "Failed to write cleaned FDF batch %d\n", b);
                    return false;
                }
            }

            // Copy scalar outputs to host and store in output maps
            Kokkos::deep_copy(out_drm_h, out_drm_dev);
            Kokkos::deep_copy(out_dpi_h, out_dpi_dev);
            if (do_rmclean) {
                Kokkos::deep_copy(out_crm_h, out_crm_dev);
                Kokkos::deep_copy(out_cpi_h, out_cpi_dev);
            }
            for (int p = 0; p < count; p++) {
                out_peak_rm[start + p] = out_drm_h(p);
                out_peak_pi[start + p] = out_dpi_h(p);
                if (do_rmclean) {
                    out_clean_peak_rm[start + p] = out_crm_h(p);
                    out_clean_peak_pi[start + p] = out_cpi_h(p);
                }
            }

            processed += count;
            auto now = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(now - start_wall).count();
            double rate = processed / elapsed;
            double eta  = (cube.npix - processed) / rate;
            printf("\r  Batch %d/%d  |  %d/%zu pixels  |  %.0f px/s  |  ETA %.0fs   ",
                   b+1, total_batches, processed, cube.npix, rate, eta);
            fflush(stdout);
        }
        printf("\n");

        auto end = std::chrono::high_resolution_clock::now();
        double total_s = std::chrono::duration<double>(end - start_wall).count();
        printf("\nDone: %.1f s  (%.0f px/s)\n\n", total_s, cube.npix / total_s);

        return write_outputs();
    }

    bool write_outputs() {
        printf("Writing outputs:\n");
        char fn[512];
        bool ok = true;

        // Write with spatial WCS stolen from the Q cube (strips freq axis & flux keys)
        auto write2d = [&](const char* tag, const std::vector<float>& data,
                           const char* bunit) {
            snprintf(fn, sizeof(fn), "%s_%s.fits", output_prefix, tag);
            int rc = write_fits_image_wcs(fn, data.data(), cube.ny, cube.nx,
                                          q_file, bunit);
            if (rc != 0) {
                fprintf(stderr, "  WARNING: failed writing %s\n", fn);
                ok = false;
            } else {
                printf("  %s\n", fn);
            }
        };

        write2d("peak_rm",       out_peak_rm,       "rad/m^2");
        write2d("peak_pi",       out_peak_pi,       "Jy/beam");
        if (do_rmclean) {
            write2d("clean_peak_rm", out_clean_peak_rm, "rad/m^2");
            write2d("clean_peak_pi", out_clean_peak_pi, "Jy/beam");
        }

        if (fdf_writers.dirty) {
            snprintf(fn, sizeof(fn), "%s_fdf_dirty_amp.fits", output_prefix);
            if (fdf_batch_writer_close(fdf_writers.dirty) != 0) {
                fprintf(stderr, "  WARNING: failed finalizing %s\n", fn);
                ok = false;
            } else {
                printf("  %s\n", fn);
            }
            fdf_writers.dirty = nullptr;
        }
        if (fdf_writers.clean) {
            snprintf(fn, sizeof(fn), "%s_fdf_clean_amp.fits", output_prefix);
            if (fdf_batch_writer_close(fdf_writers.clean) != 0) {
                fprintf(stderr, "  WARNING: failed finalizing %s\n", fn);
                ok = false;
            } else {
                printf("  %s\n", fn);
            }
            fdf_writers.clean = nullptr;
        }

        return ok;
    }
};

// =============================================================================
// CLI
// =============================================================================

static void usage(const char* prog) {
    printf("Usage: %s -q Q.fits -u U.fits -f freq.txt -o prefix [options]\n\n", prog);
    printf("Required:\n");
    printf("  -q FILE        Q Stokes cube (FITS)\n");
    printf("  -u FILE        U Stokes cube (FITS)\n");
    printf("  -f FILE        Frequency file (Hz, one per line)\n");
    printf("  -o PREFIX      Output file prefix\n\n");
    printf("Optional:\n");
    printf("  -i FILE        Model I cube (for Q/I, U/I normalization)\n");
    printf("  -w FILE        Per-channel weights file\n");
    printf("  --phi-min V    Faraday depth min [rad/m²] (default: -500)\n");
    printf("  --phi-max V    Faraday depth max [rad/m²] (default: +500)\n");
    printf("                 (grid is symmetric about 0: max(|min|,|max|) is used)\n");
    printf("  --dphi V       Faraday depth step [rad/m²] (default: 5)\n");
    printf("  --no-clean     Skip RM-CLEAN\n");
    printf("  --gain V       CLEAN loop gain (default: 0.1)\n");
    printf("  --threshold V  CLEAN relative threshold (default: 0.001)\n");
    printf("  --maxiter N    Max CLEAN iterations (default: 200)\n");
    printf("  --save-rmsf    Save RMSF to FITS (doubled phi grid)\n");
    printf("  --save-fdf     Save FDF amplitude cubes to FITS (_fdf_dirty_amp.fits");
    printf(" + _fdf_clean_amp.fits if CLEAN enabled)\n");
    printf("  -h / --help    This message\n");
}

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    int rc = 0;
    {
        const char* q_file = nullptr, *u_file = nullptr;
        const char* i_file = nullptr, *freq_file = nullptr, *w_file = nullptr;

        KokkosRMPipeline pipe;
        pipe.faraday.phi_min = -500.0f;
        pipe.faraday.phi_max =  500.0f;
        pipe.faraday.dphi    =    5.0f;
        pipe.clean.gain          = 0.1f;
        pipe.clean.threshold_rel = 0.001f;
        pipe.clean.max_iter      = 200;
        pipe.do_rmclean          = true;

        bool arg_error = false;
        bool show_help = false;
        for (int i = 1; i < argc && !arg_error; i++) {
            // Fetch the value of an option, failing cleanly if it is missing
            auto val = [&]() -> const char* {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Missing value for %s\n\n", argv[i]);
                    arg_error = true;
                    return "";
                }
                return argv[++i];
            };
            if (!strcmp(argv[i], "-q") || !strcmp(argv[i], "--q-cube"))
                q_file = val();
            else if (!strcmp(argv[i], "-u") || !strcmp(argv[i], "--u-cube"))
                u_file = val();
            else if (!strcmp(argv[i], "-i") || !strcmp(argv[i], "--i-cube"))
                i_file = val();
            else if (!strcmp(argv[i], "-f") || !strcmp(argv[i], "--freq"))
                freq_file = val();
            else if (!strcmp(argv[i], "-w") || !strcmp(argv[i], "--weights"))
                w_file = val();
            else if (!strcmp(argv[i], "-o") || !strcmp(argv[i], "--output"))
                strncpy(pipe.output_prefix, val(), 255);
            else if (!strcmp(argv[i], "--phi-min"))
                pipe.faraday.phi_min = (float)atof(val());
            else if (!strcmp(argv[i], "--phi-max"))
                pipe.faraday.phi_max = (float)atof(val());
            else if (!strcmp(argv[i], "--dphi"))
                pipe.faraday.dphi    = (float)atof(val());
            else if (!strcmp(argv[i], "--no-clean"))
                pipe.do_rmclean = false;
            else if (!strcmp(argv[i], "--gain"))
                pipe.clean.gain = (float)atof(val());
            else if (!strcmp(argv[i], "--threshold"))
                pipe.clean.threshold_rel = (float)atof(val());
            else if (!strcmp(argv[i], "--maxiter"))
                pipe.clean.max_iter = atoi(val());
            else if (!strcmp(argv[i], "--save-rmsf"))
                pipe.save_rmsf_flag = true;
            else if (!strcmp(argv[i], "--save-fdf"))
                pipe.save_fdf_flag = true;
            else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help"))
                show_help = true;
            else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                arg_error = true;
            }
        }

        if (show_help) {
            usage(argv[0]);
        } else if (arg_error) {
            usage(argv[0]);
            rc = 1;
        } else if (!q_file || !u_file || !freq_file || pipe.output_prefix[0] == '\0') {
            fprintf(stderr, "Missing required arguments.\n");
            usage(argv[0]);
            rc = 1;
        } else if (!pipe.init(q_file, u_file, freq_file, i_file, w_file) || !pipe.run()) {
            rc = 1;
        }
    }
    Kokkos::finalize();
    return rc;
}
