# Packaging Guide

This document describes how to build vroom_kokkos as a system package (e.g., for distribution via apt, conda, or Docker).

## Option 1: Auto-download (Development)

Default behavior: CMake automatically clones and builds Kokkos + KokkosFFT.

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DVROOM_ENABLE_CUDA=ON \
  -DKokkos_ARCH_ADA89=ON

make -j$(nproc) -C build
```

**Pros**: Works out-of-the-box, no external dependencies.  
**Cons**: Slower builds, not suitable for distribution packages, downloads from GitHub.

---

## Option 2: System Dependencies (Packaging)

Pre-build Kokkos + KokkosFFT separately, then use strict mode to build vroom_kokkos against them.

### Step 1: Build Kokkos

```bash
git clone https://github.com/kokkos/kokkos.git
cd kokkos
mkdir build && cd build

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_ENABLE_CUDA=ON \
  -DKokkos_ARCH_ADA89=ON \
  -DCMAKE_INSTALL_PREFIX=/opt/kokkos

make -j$(nproc)
make install
```

### Step 2: Build KokkosFFT

```bash
git clone https://github.com/kokkos/kokkos-fft.git
cd kokkos-fft
mkdir build && cd build

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_DIR=/opt/kokkos/lib/cmake/Kokkos \
  -DCMAKE_INSTALL_PREFIX=/opt/kokkosfft

make -j$(nproc)
make install
```

### Step 3: Build vroom_kokkos

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DVROOM_ENABLE_CUDA=ON \
  -DVROOM_REQUIRE_SYSTEM_DEPS=ON \
  -DKokkos_DIR=/opt/kokkos/lib/cmake/Kokkos \
  -DKokkosFFT_DIR=/opt/kokkosfft/lib/cmake/KokkosFFT

make -j$(nproc) -C build
make install -C build
```

**Pros**: No downloads, reproducible builds, suitable for packages.  
**Cons**: Need to build/provide Kokkos + KokkosFFT first.

### Strict Mode Behavior

With `-DVROOM_REQUIRE_SYSTEM_DEPS=ON`:
- CMake **fails immediately** if Kokkos is not found
- CMake **fails immediately** if KokkosFFT is not found
- No FetchContent fallback (no automatic downloads)

This ensures packagers know exactly what's being built with what.

---

## For Distribution Packages

### Debian/Ubuntu (apt)

1. Build Kokkos and KokkosFFT packages first (or use pre-built PPAs if available)
2. Have those packages install to standard locations (`/usr/lib`, `/usr/include`)
3. Build vroom_kokkos with:
   ```bash
   cmake \
     -DVROOM_REQUIRE_SYSTEM_DEPS=ON \
     -DCMAKE_INSTALL_PREFIX=/usr \
     -DCMAKE_BUILD_TYPE=Release
   ```

### Docker

```dockerfile
FROM nvidia/cuda:12.2-devel-ubuntu22.04

# Install system deps
RUN apt-get update && apt-get install -y \
    cmake git g++ libcfitsio-dev libfftw3-dev

# Build Kokkos
RUN git clone https://github.com/kokkos/kokkos.git && \
    cd kokkos && mkdir build && cd build && \
    cmake .. -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_ADA89=ON -DCMAKE_INSTALL_PREFIX=/usr/local && \
    make -j$(nproc) && make install

# Build KokkosFFT
RUN git clone https://github.com/kokkos/kokkos-fft.git && \
    cd kokkos-fft && mkdir build && cd build && \
    cmake .. -DKokkos_DIR=/usr/local/lib/cmake/Kokkos -DCMAKE_INSTALL_PREFIX=/usr/local && \
    make -j$(nproc) && make install

# Build vroom_kokkos
COPY . /src/vroom
RUN cd /src/vroom && mkdir build && cd build && \
    cmake .. -DVROOM_REQUIRE_SYSTEM_DEPS=ON -DCMAKE_INSTALL_PREFIX=/usr/local && \
    make -j$(nproc) && make install
```

### Conda

1. Create separate Kokkos and KokkosFFT conda packages
2. Add vroom_kokkos as a meta-package that depends on them
3. Use environment variables to locate them:
   ```bash
   cmake \
     -DVROOM_REQUIRE_SYSTEM_DEPS=ON \
     -DKokkos_DIR=$CONDA_PREFIX/lib/cmake/Kokkos \
     -DKokkosFFT_DIR=$CONDA_PREFIX/lib/cmake/KokkosFFT
   ```

---

## Testing the Package Build

Verify that strict mode works:

```bash
# Should fail (Kokkos not found)
cmake -B test_strict -DVROOM_REQUIRE_SYSTEM_DEPS=ON

# Should succeed (explicit paths provided)
cmake -B test_strict \
  -DVROOM_REQUIRE_SYSTEM_DEPS=ON \
  -DKokkos_DIR=/path/to/kokkos/install/lib/cmake/Kokkos \
  -DKokkosFFT_DIR=/path/to/kokkosfft/install/lib/cmake/KokkosFFT
```

---

## Summary

| Mode | Use Case | FetchContent |
|------|----------|-------------|
| Default | Development | Yes (auto-downloads) |
| `VROOM_REQUIRE_SYSTEM_DEPS=ON` | Packaging | No (fails if deps missing) |

For distribution packages, always use `VROOM_REQUIRE_SYSTEM_DEPS=ON` with explicit dependency paths.
