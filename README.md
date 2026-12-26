# libmat

[![ci](https://github.com/alvgaona/libmat/actions/workflows/ci.yml/badge.svg)](https://github.com/alvgaona/libmat/actions/workflows/ci.yml)
[![license](https://img.shields.io/github/license/alvgaona/libmat)](LICENSE)
[![release](https://img.shields.io/github/v/release/alvgaona/libmat)](https://github.com/alvgaona/libmat/releases/latest)
[![prefix.dev](https://img.shields.io/badge/prefix.dev-libmat-blue)](https://prefix.dev/channels/libmat)

An stb single-file linear algebra library in pure C

## Build

```bash
make          # build examples and tests
make check    # run tests
make clean    # cleanup
```

## IDE Support

Generate `compile_flags.txt` for clangd:

```bash
./generate_compile_flags.sh > compile_flags.txt
```

This auto-detects Eigen and OpenBLAS via `pkg-config` (Linux) or Homebrew paths (macOS).

## Benchmarks

### Scalar vs NEON

Run `make bench` to compare scalar and NEON implementations:

```bash
make bench (run standard benches)
```

### vs Eigen and OpenBLAS

The benchmarks in `tests/bench/compare/` time libmat against Eigen and OpenBLAS. They need Clang, Eigen 5, OpenBLAS and LAPACKE.

```bash
make bench-compare CXX=clang++                         # run all
make bench-compare-gemm CXX=clang++                    # run one
make bench-compare CXX=clang++ BENCH_ARGS="--time 1s"  # pass options, see --help
```

If `pkg-config` can't find Eigen 5, add `CXXFLAGS="-I. -I/path/to/eigen"`.

The `bench` workflow runs them all on an ARM runner and puts the results in the run summary. It runs on pull requests that change the benchmarks. To run it on any other branch:

```bash
gh workflow run bench --ref my-branch
```

**Important:** Homebrew's OpenBLAS ignores thread settings, giving unfair multi-threaded results. Build single-threaded OpenBLAS for accurate comparison:

```bash
git clone --depth 1 https://github.com/OpenMathLib/OpenBLAS.git /tmp/OpenBLAS
cd /tmp/OpenBLAS
make -j8 libs USE_OPENMP=0 USE_THREAD=0 NO_SHARED=1
make PREFIX=/path/to/libmat/deps/openblas USE_OPENMP=0 USE_THREAD=0 NO_SHARED=1 install

# Back in libmat. This OpenBLAS build already includes LAPACKE.
make bench-compare CXXFLAGS="-I. -I/path/to/eigen -Ideps/openblas/include" \
  COMPARE_LDLIBS="-Ldeps/openblas/lib -lopenblas -lm"
```

Build flags:
- `USE_THREAD=0` - Disable threading (critical for fair single-core benchmarks)
- `USE_OPENMP=0` - Disable OpenMP
- `NO_SHARED=1` - Static library only
- `libs` target - Skip tests (avoids gfortran linking issues)
