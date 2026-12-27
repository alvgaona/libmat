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

[pixi](https://pixi.sh) can install everything the tests and the Eigen and OpenBLAS benchmarks need, including a shell on Windows. On macOS, the compiler comes from the Xcode command line tools.

```bash
pixi run check                    # run tests
pixi run bench-compare            # compare with Eigen and OpenBLAS
pixi run make bench-compare-gemm  # run any other make target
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

The benchmarks in `tests/bench/compare/` time libmat against Eigen and OpenBLAS, all on one thread. They need Eigen 5, OpenBLAS and LAPACKE.

```bash
make bench-compare                         # run all
make bench-compare-gemm                    # run one
make bench-compare BENCH_ARGS="--time 1s"  # pass options, see --help
```

If `pkg-config` can't find Eigen 5, add `CXXFLAGS="-I. -I/path/to/eigen"`.

On x86, add `-mavx2 -mfma` to `CXXFLAGS`. Without them, libmat runs its scalar code and Eigen only uses SSE2.

Homebrew's OpenBLAS includes LAPACKE, but it isn't on the default search path:

```bash
brew install eigen openblas pkgconf
make bench-compare CXXFLAGS="-I. -I$(brew --prefix openblas)/include" \
  COMPARE_LDLIBS="-L$(brew --prefix openblas)/lib -lopenblas"
```

On Windows, OpenBLAS 0.3.34 can crash on CPUs with AVX-512. Set `OPENBLAS_CORETYPE=Haswell` to use its AVX2 code instead, which is what the workflow does.

The `bench` workflow runs them on Linux, macOS and Windows and puts a table for each in the run summary. On x86, libmat only has AVX2 kernels for `dot`, `axpy`, `gemm` and Cholesky, so functions that use none of them run scalar code. The workflow runs on pull requests that change `mat.h` or the benchmarks. To run it on any other branch:

```bash
gh workflow run bench --ref my-branch
```

## Contributing

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org), with `bench` as an extra type. [pnpm](https://pnpm.io) installs a git hook that checks them:

```bash
pnpm install
```

Preview the next release notes with [git-cliff](https://git-cliff.org):

```bash
pnpm changelog --unreleased
```

## Releasing

1. Set the new version in `mat.h` (all four `MAT_VERSION` macros) and `recipe.yaml`, and merge that as `chore(release): prepare for v0.2.0`.
2. Push the tag with `git tag -m v0.2.0 v0.2.0 && git push origin v0.2.0`.

The `release` workflow checks that the tag matches both files, then publishes the GitHub release and the conda package.
