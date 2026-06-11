#ifndef VROOM_IO_H
#define VROOM_IO_H

#include "vroom.h"

// ============================================================================
// FITS CUBE I/O
// ============================================================================

// Read only the dimensions of a 3D FITS cube (header access, no pixel data)
// Returns 0 on success, non-zero on error
int read_fits_cube_info(
    const char* filename,
    CubeInfo* info
);

// Fast batch read: channel-major strategy (reads spatial slabs per channel)
// Reads selected channels for a contiguous pixel range, output: [npixels * nchannels_out]
// chan_map[i] = original channel index for output channel i
int read_fits_cube_batch_fast(
    const char* filename,
    float* data,
    int nx, int ny,
    int start_pixel, int npixels,
    const int* chan_map,
    int nchannels_out,
    int nfreq_orig
);

// Write a 2D FITS image, copying spatial WCS (RA/Dec axes) from a reference cube.
// Strips spectral-axis and flux-density keywords; sets BUNIT to the given value.
int write_fits_image_wcs(
    const char* filename,
    const float* data,
    int ny,
    int nx,
    const char* ref_fits,  // reference 3-D cube to steal WCS from
    const char* bunit      // e.g. "rad/m^2" or "Jy/beam"
);

// Batched FDF writing: open FITS file, append batches, finalize.
// Opaque handle returned; pass to append/close functions.
void* fdf_batch_writer_open(
    const char* filename,
    int nphi,
    int ny,
    int nx,
    const FaradayConfig& faraday,
    const char* ref_fits,
    const char* bunit = "Jy/beam"
);

// Append a batch of pixels to the open FDF file.
// batch_data layout: batch_data[pixel * nphi + iphi] for pixel in [start_pixel, start_pixel + npixels).
int fdf_batch_writer_append(
    void* handle,
    int start_pixel,
    const float* batch_data,
    int npixels,
    int nphi
);

// Close and finalize the FDF file writer.
int fdf_batch_writer_close(void* handle);

// ============================================================================
// FREQUENCY FILE I/O
// ============================================================================

// Read frequencies from text file (one per line, in Hz)
int read_frequencies(
    const char* filename,
    float** freq,
    int* nfreq
);

// Read optional weights file
int read_weights(
    const char* filename,
    float** weights,
    int nfreq
);

// ============================================================================
// RMSF I/O
// ============================================================================

// Save RMSF to FITS
int save_rmsf(
    const char* filename,
    const RMSF& rmsf,
    const FaradayConfig& faraday
);

#endif // VROOM_IO_H
