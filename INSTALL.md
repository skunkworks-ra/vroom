# Installation Guide for vroom_kokkos

## System Requirements

- **CMake** ≥ 3.22
- **C++ compiler** with C++20 support (GCC 10+, Clang 11+, or NVIDIA nvcc 11+)
- **CFITSIO** development library
- **FFTW3** (for CPU builds)
- **CUDA Toolkit** (optional, for GPU builds)

## Quick Start

### 1. Install Dependencies

**Ubuntu/Debian (CPU build)**:
```bash
sudo apt update
sudo apt install cmake build-essential libcfitsio-dev libfftw3-dev
```

**Ubuntu/Debian (GPU build, CUDA already installed)**:
```bash
sudo apt update
sudo apt install cmake build-essential libcfitsio-dev
# CUDA must be installed separately: https://developer.nvidia.com/cuda-downloads
```

**macOS**:
```bash
brew install cmake cfitsio fftw
```

### 2. Clone and Build

```bash
git clone <this-repo> vroom
cd vroom

# CPU build (default)
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# GPU build (adjust architecture for your GPU)
mkdir build_cuda && cd build_cuda
cmake .. \
  -DVROOM_ENABLE_CUDA=ON \
  -DKokkos_ARCH_ADA89=ON \      # For RTX 40xx; adjust as needed
  -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### 3. Install

```bash
# Install to system paths (default: /usr/local)
sudo make install

# OR install to user directory
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/.local
make -j$(nproc)
make install
# Then add to PATH: export PATH=$HOME/.local/bin:$PATH
```

### 4. Verify Installation

```bash
vroom_kokkos --help
```

## GPU Architecture Codes

For NVIDIA GPUs, set `-DKokkos_ARCH_*` during CMake configuration:

| GPU Model | Architecture Code |
|-----------|-------------------|
| RTX 40xx series (Ada) | `ADA89` |
| RTX 30xx series (Ampere) | `AMPERE86` |
| RTX 20xx series (Turing) | `TURING75` |
| A100 (Ampere) | `AMPERE80` |
| V100 (Volta) | `VOLTA70` |
| H100 (Hopper) | `HOPPER90` |

Example for RTX 3080:
```bash
cmake .. -DVROOM_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE86=ON ...
```

## Troubleshooting

### CMake Can't Find CFITSIO

If CMake fails with "Could NOT find PkgConfig":

**Ubuntu/Debian**:
```bash
sudo apt install pkg-config
```

Or manually specify:
```bash
cmake .. -DCFITSIO_INCLUDE_DIR=/usr/include -DCFITSIO_LIBRARY=/usr/lib/x86_64-linux-gnu/libcfitsio.so
```

### CUDA Build Errors

Ensure CUDA Toolkit is in your PATH:
```bash
which nvcc
# Should print the path to nvcc

nvcc --version
# Should show CUDA version 11.0 or later
```

If not found, add to your shell profile:
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Out of Memory During Build

For large systems, reduce parallel jobs:
```bash
make -j4
# Or even serial:
make
```

## Uninstallation

To remove installed files:

```bash
# If installed to system prefix:
sudo xargs rm < install_manifest.txt  # From the build directory

# Or manually:
sudo rm /usr/local/bin/vroom_kokkos
sudo rm -r /usr/local/share/doc/vroom
```

## Development Build

For development with debug symbols:

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
./vroom_kokkos  # Run without installing
```

## Using Precompiled Dependencies

If you've already built nuFFTkokkos in another location, vroom can reuse the downloaded Kokkos and KokkosFFT sources to avoid re-cloning:

```bash
# First, ensure nuFFTkokkos/build/_deps has the sources
# Then configure vroom normally - CMake will detect them automatically
```
