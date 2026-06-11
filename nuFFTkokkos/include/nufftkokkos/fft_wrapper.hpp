// fft_wrapper.hpp — Portable FFT abstraction via KokkosFFT
//
// KokkosFFT dispatches to the right library at compile time:
//   Serial / OpenMP  →  FFTW3
//   CUDA             →  cuFFT
//   HIP              →  rocFFT
//   SYCL             →  oneMKL
//
// Two entry points are provided:
//
//   fft_1d(data, n, sign)
//     In-place 1-D complex-to-complex FFT of a 1-D View of length n.
//     sign = -1 → forward  (exp(−2πikj/N) convention, same as FFTW_FORWARD)
//     sign = +1 → backward (exp(+2πikj/N), unnormalised, same as FFTW_BACKWARD)
//
//   fft_1d_batch(data, ntransf, n, sign)
//     In-place batched 1-D FFT: data is a 2-D View [ntransf, n] with
//     LayoutRight so the transform axis (last) is contiguous.
//     Runs ntransf independent transforms of length n in a single call.
#pragma once

#include "types.hpp"
#include <KokkosFFT.hpp>

namespace nufftkokkos {

/// In-place 1-D FFT on a 1-D ComplexView.
///
/// Uses an output buffer and copies back to keep the caller's in-place
/// interface while staying compatible with both CPU and GPU backends.
inline void fft_1d(const ComplexView& data, int /*n*/, int sign) {
    ExecSpace exec;
    ComplexView tmp(Kokkos::view_alloc(Kokkos::WithoutInitializing, "fft_tmp"),
                    data.extent(0));
    if (sign < 0) {
        KokkosFFT::fft(exec, data, tmp, KokkosFFT::Normalization::none);
    } else {
        KokkosFFT::ifft(exec, data, tmp, KokkosFFT::Normalization::none);
    }
    Kokkos::deep_copy(data, tmp);
}

/// In-place batched 1-D FFT on a 2-D ComplexView2D [ntransf, n] (LayoutRight).
///
/// KokkosFFT treats the first axis as the batch dimension and FFTs along
/// axis=-1 (the last, contiguous axis of length n).  On CUDA this becomes
/// a single cufftExecZ2Z call with a batch of ntransf, so there is no
/// Python-style loop overhead.
inline void fft_1d_batch(const ComplexView2D& data, int /*ntransf*/, int /*n*/, int sign) {
    ExecSpace exec;
    ComplexView2D tmp(Kokkos::view_alloc(Kokkos::WithoutInitializing, "fft_batch_tmp"),
                      data.extent(0), data.extent(1));
    if (sign < 0) {
        KokkosFFT::fft(exec, data, tmp, KokkosFFT::Normalization::none, /*axis=*/-1);
    } else {
        KokkosFFT::ifft(exec, data, tmp, KokkosFFT::Normalization::none, /*axis=*/-1);
    }
    Kokkos::deep_copy(data, tmp);
}

} // namespace nufftkokkos
