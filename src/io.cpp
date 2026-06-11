#include "io.h"
#include <fitsio.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ============================================================================
// ERROR HANDLING
// ============================================================================

static void report_fits_error(int status) {
    if (status) {
        fits_report_error(stderr, status);
    }
}

// ============================================================================
// FITS CUBE I/O
// ============================================================================

int read_fits_cube_info(
    const char* filename,
    CubeInfo* info
) {
    fitsfile* fptr = nullptr;
    int status = 0;
    int naxis;
    long naxes[3];

    fits_open_file(&fptr, filename, READONLY, &status);
    if (status) {
        fprintf(stderr, "Error opening FITS file: %s\n", filename);
        report_fits_error(status);
        return status;
    }

    fits_get_img_dim(fptr, &naxis, &status);
    if (naxis != 3) {
        fprintf(stderr, "Error: Expected 3D cube, got %d dimensions\n", naxis);
        fits_close_file(fptr, &status);
        return -1;
    }

    fits_get_img_size(fptr, 3, naxes, &status);
    fits_close_file(fptr, &status);
    if (status) {
        report_fits_error(status);
        return status;
    }

    // FITS is FORTRAN order: naxes[0]=NX, naxes[1]=NY, naxes[2]=NFREQ
    info->nx = (int)naxes[0];
    info->ny = (int)naxes[1];
    info->nfreq = (int)naxes[2];
    info->npix = (size_t)info->nx * info->ny;
    info->nelems = info->npix * info->nfreq;

    return 0;
}

int read_fits_cube_batch_fast(
    const char* filename,
    float* data,
    int nx, int ny,
    int start_pixel, int npixels,
    const int* chan_map,
    int nchannels_out,
    int nfreq_orig
) {
    fitsfile* fptr = nullptr;
    int status = 0;

    fits_open_file(&fptr, filename, READONLY, &status);
    if (status) {
        report_fits_error(status);
        return status;
    }

    // Compute row range covering all batch pixels
    int start_row = start_pixel / nx;
    int end_row = (start_pixel + npixels - 1) / nx;
    int num_rows = end_row - start_row + 1;
    int slab_size = nx * num_rows;

    // Slab buffer for one frequency channel's spatial region
    float* slab = (float*)malloc((size_t)slab_size * sizeof(float));
    if (!slab) {
        fits_close_file(fptr, &status);
        return -1;
    }

    // Offset of first batch pixel within slab
    int slab_offset_start = start_pixel - start_row * nx;

    long inc[3] = {1, 1, 1};

    for (int v = 0; v < nchannels_out; v++) {
        int orig_chan = chan_map[v];

        // Read spatial slab [1:nx, start_row+1:end_row+1] for this channel
        long fpixel[3] = {1, start_row + 1, orig_chan + 1};
        long lpixel[3] = {(long)nx, end_row + 1, orig_chan + 1};

        fits_read_subset(fptr, TFLOAT, fpixel, lpixel, inc,
                         nullptr, slab, nullptr, &status);
        if (status) break;

        // Extract batch pixels from slab
        // Batch pixels are contiguous: global_pix = start_pixel + p
        // slab index for global_pix = (global_pix - start_row * nx) = slab_offset_start + p
        for (int p = 0; p < npixels; p++) {
            data[p * nchannels_out + v] = slab[slab_offset_start + p];
        }
    }

    free(slab);
    fits_close_file(fptr, &status);
    if (status) report_fits_error(status);
    return status;
}

// ============================================================================
// WCS-AWARE WRITING
// ============================================================================

// Copy spatial WCS cards from an open reference cube header into an output
// header, skipping structural keys (set by fits_create_img), 3rd-axis WCS,
// flux/data-range keys, and now-stale integrity keys (CHECKSUM/DATASUM).
static void copy_spatial_wcs(fitsfile* ref, fitsfile* out) {
    static const char* SKIP[] = {
        "SIMPLE","BITPIX","NAXIS","NAXIS1","NAXIS2","NAXIS3",
        "EXTEND","BLOCKED","BSCALE","BZERO","BUNIT",
        "DATAMAX","DATAMIN","BLANK",
        "CHECKSUM","DATASUM","WCSAXES",
        "CTYPE3","CRVAL3","CRPIX3","CDELT3","CUNIT3","CROTA3",
        "PC3_1","PC3_2","PC1_3","PC2_3","PC3_3",
        "CD3_1","CD3_2","CD1_3","CD2_3","CD3_3",
        "PV3_1","PV3_2","PS3_1",
        nullptr
    };

    int status = 0;
    int nkeys = 0, morekeys = 0;
    fits_get_hdrspace(ref, &nkeys, &morekeys, &status);

    for (int i = 1; i <= nkeys; i++) {
        char card[81] = {0};
        int s2 = 0;
        fits_read_record(ref, i, card, &s2);
        if (s2) continue;

        // Extract 8-char keyname, right-trimmed
        char key[9] = {0};
        strncpy(key, card, 8);
        for (int k = 7; k >= 0 && key[k] == ' '; k--) key[k] = '\0';

        // Skip blank / comment / history records
        if (!key[0] || !strcmp(key,"COMMENT") || !strcmp(key,"HISTORY")
                    || !strcmp(key,"END")) continue;

        bool skip = false;
        for (const char** p = SKIP; *p; p++)
            if (!strcmp(key, *p)) { skip = true; break; }
        if (skip) continue;

        int s3 = 0;
        fits_write_record(out, card, &s3);
    }
}

int write_fits_image_wcs(
    const char* filename,
    const float* data,
    int ny,
    int nx,
    const char* ref_fits,
    const char* bunit
) {
    fitsfile* ref = nullptr;
    fitsfile* out = nullptr;
    int status = 0;

    fits_open_file(&ref, ref_fits, READONLY, &status);
    if (status) { report_fits_error(status); return status; }

    remove(filename);
    fits_create_file(&out, filename, &status);
    long naxes[2] = {nx, ny};
    fits_create_img(out, FLOAT_IMG, 2, naxes, &status);
    if (status) {
        report_fits_error(status);
        fits_close_file(ref, &status);
        return status;
    }

    copy_spatial_wcs(ref, out);

    // Set correct BUNIT for this product
    fits_update_key(out, TSTRING, "BUNIT", (void*)bunit,
                    "Physical units of array values", &status);
    status = 0;

    long fpixel = 1;
    fits_write_img(out, TFLOAT, fpixel, (long)nx * ny, (void*)data, &status);

    fits_close_file(ref, &status);
    fits_close_file(out, &status);
    if (status) report_fits_error(status);
    return status;
}

// ============================================================================
// FREQUENCY FILE I/O
// ============================================================================

int read_frequencies(
    const char* filename,
    float** freq,
    int* nfreq
) {
    FILE* f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "Error opening frequency file: %s\n", filename);
        return -1;
    }

    // Count lines
    int count = 0;
    float dummy;
    while (fscanf(f, "%f", &dummy) == 1) count++;

    if (count == 0) {
        fprintf(stderr, "Error: Empty frequency file\n");
        fclose(f);
        return -1;
    }

    *nfreq = count;
    *freq = (float*)malloc(count * sizeof(float));

    rewind(f);
    for (int i = 0; i < count; i++) {
        if (fscanf(f, "%f", &(*freq)[i]) != 1) {
            fprintf(stderr, "Error reading frequency at line %d\n", i + 1);
            free(*freq);
            fclose(f);
            return -1;
        }
    }

    fclose(f);
    return 0;
}

int read_weights(
    const char* filename,
    float** weights,
    int nfreq
) {
    FILE* f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "Error opening weights file: %s\n", filename);
        return -1;
    }

    *weights = (float*)malloc(nfreq * sizeof(float));

    for (int i = 0; i < nfreq; i++) {
        if (fscanf(f, "%f", &(*weights)[i]) != 1) {
            fprintf(stderr, "Error reading weight at line %d (need one weight per channel, %d channels)\n",
                    i + 1, nfreq);
            free(*weights);
            *weights = nullptr;
            fclose(f);
            return -1;
        }
    }

    fclose(f);
    return 0;
}

// ============================================================================
// RMSF I/O
// ============================================================================

int save_rmsf(
    const char* filename,
    const RMSF& rmsf,
    const FaradayConfig& faraday
) {
    fitsfile* fptr = nullptr;
    int status = 0;

    remove(filename);

    fits_create_file(&fptr, filename, &status);
    if (status) {
        report_fits_error(status);
        return status;
    }

    // Primary HDU: RMSF amplitude
    long naxes[1] = {faraday.nphi};
    float crpix1 = 1.0f;
    fits_create_img(fptr, FLOAT_IMG, 1, naxes, &status);
    fits_write_key(fptr, TSTRING, "EXTNAME", (void*)"RMSF_AMP", nullptr, &status);
    fits_write_key(fptr, TFLOAT, "CRPIX1", (void*)&crpix1, nullptr, &status);
    fits_write_key(fptr, TFLOAT, "CRVAL1", (void*)&faraday.phi_min, nullptr, &status);
    fits_write_key(fptr, TFLOAT, "CDELT1", (void*)&faraday.dphi, nullptr, &status);
    fits_write_key(fptr, TFLOAT, "FWHM", (void*)&rmsf.fwhm, "RMSF FWHM [rad/m^2]", &status);
    fits_write_key(fptr, TFLOAT, "MAXSCALE", (void*)&rmsf.max_scale,
                   "Max recoverable scale [rad/m^2]", &status);

    fits_write_img(fptr, TFLOAT, 1, faraday.nphi, (void*)rmsf.rmsf_amp, &status);

    // Extension: RMSF real
    fits_create_img(fptr, FLOAT_IMG, 1, naxes, &status);
    fits_write_key(fptr, TSTRING, "EXTNAME", (void*)"RMSF_REAL", nullptr, &status);
    fits_write_img(fptr, TFLOAT, 1, faraday.nphi, (void*)rmsf.rmsf_real, &status);

    // Extension: RMSF imag
    fits_create_img(fptr, FLOAT_IMG, 1, naxes, &status);
    fits_write_key(fptr, TSTRING, "EXTNAME", (void*)"RMSF_IMAG", nullptr, &status);
    fits_write_img(fptr, TFLOAT, 1, faraday.nphi, (void*)rmsf.rmsf_imag, &status);

    fits_close_file(fptr, &status);
    if (status) report_fits_error(status);
    return status;
}

// ============================================================================
// BATCHED FDF WRITING
// ============================================================================

struct FDFBatchWriter {
    fitsfile* out = nullptr;
    int nphi = 0;
    int ny = 0;
    int nx = 0;
    long npix = 0;
    int status = 0;
    // Reusable plane-extraction buffer (grown on demand in append)
    float* plane = nullptr;
    size_t plane_cap = 0;
};

void* fdf_batch_writer_open(
    const char* filename,
    int nphi,
    int ny,
    int nx,
    const FaradayConfig& faraday,
    const char* ref_fits,
    const char* bunit)
{
    FDFBatchWriter* w = new FDFBatchWriter();
    w->nphi = nphi;
    w->ny = ny;
    w->nx = nx;
    w->npix = (long)nx * ny;

    fitsfile *ref = nullptr;
    w->status = 0;

    fits_open_file(&ref, ref_fits, READONLY, &w->status);
    if (w->status) {
        report_fits_error(w->status);
        delete w;
        return nullptr;
    }

    remove(filename);
    fits_create_file(&w->out, filename, &w->status);
    // Pre-allocate full 3D structure (just metadata, no RAM)
    long naxes[3] = {nx, ny, nphi};
    fits_create_img(w->out, FLOAT_IMG, 3, naxes, &w->status);
    if (w->status) {
        report_fits_error(w->status);
        fits_close_file(ref, &w->status);
        delete w;
        return nullptr;
    }

    copy_spatial_wcs(ref, w->out);
    fits_close_file(ref, &w->status);
    w->status = 0;

    // Faraday depth axis (axis 3): phi=0 at centre pixel
    float crpix3 = (float)(nphi / 2 + 1);
    float crval3 = 0.0f;
    float cdelt3 = faraday.dphi;
    fits_update_key(w->out, TSTRING, "CTYPE3", (void*)"FDEP", "Faraday depth", &w->status);
    fits_update_key(w->out, TFLOAT, "CRPIX3", &crpix3, "Reference pixel (phi=0)", &w->status);
    fits_update_key(w->out, TFLOAT, "CRVAL3", &crval3, "Faraday depth at reference [rad/m^2]", &w->status);
    fits_update_key(w->out, TFLOAT, "CDELT3", &cdelt3, "Faraday depth increment [rad/m^2]", &w->status);
    fits_update_key(w->out, TSTRING, "CUNIT3", (void*)"rad/m^2", "Faraday depth unit", &w->status);
    fits_update_key(w->out, TSTRING, "BUNIT", (void*)bunit, "Physical units", &w->status);
    w->status = 0;

    return w;
}

int fdf_batch_writer_append(
    void* handle,
    int start_pixel,
    const float* batch_data,
    int npixels,
    int nphi_passed)
{
    FDFBatchWriter* w = (FDFBatchWriter*)handle;
    if (!w || !w->out || w->status) return -1;

    if (w->plane_cap < (size_t)npixels) {
        free(w->plane);
        w->plane = (float*)malloc((size_t)npixels * sizeof(float));
        if (!w->plane) { w->plane_cap = 0; w->status = -1; return -1; }
        w->plane_cap = (size_t)npixels;
    }

    // Write batch directly to FITS file: for each phi plane, write the batch's pixels
    // 3D FITS layout: pixel (x,y,iphi) → fpixel = 1 + iphi*NX*NY + y*NX + x
    // Our pixels are already linearized (pixel_idx = y*NX + x), so
    // fpixel = 1 + iphi*npix + pixel_idx
    for (int iphi = 0; iphi < nphi_passed && !w->status; iphi++) {
        long fpixel_base = 1 + (long)iphi * w->npix + start_pixel;

        for (int p = 0; p < npixels; p++) {
            w->plane[p] = batch_data[(size_t)p * nphi_passed + iphi];
        }

        fits_write_img(w->out, TFLOAT, fpixel_base, (long)npixels, w->plane, &w->status);
    }

    return w->status ? -1 : 0;
}

int fdf_batch_writer_close(void* handle)
{
    FDFBatchWriter* w = (FDFBatchWriter*)handle;
    if (!w) return -1;

    if (w->out) fits_close_file(w->out, &w->status);

    int ret = w->status;
    if (ret) report_fits_error(ret);
    free(w->plane);
    delete w;
    return ret;
}
