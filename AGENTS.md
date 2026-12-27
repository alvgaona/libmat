# AGENTS.md

Guidance for coding agents working in this repository. See `README.md` for benchmark setup and releases.

libmat is a single-header linear algebra library in C, in the style of stb. The whole library is `mat.h`, and it has no dependencies beyond libc.

## Set up first

Always run this in a new clone or worktree, before the first commit:

```bash
pnpm install
```

It installs the git hook that checks commit messages. Never skip the hook with `--no-verify`. If it can't find `commitlint`, run `pnpm install` again.

## Layout

- `mat.h`: declarations and docs come first, the code follows under `#ifdef MAT_IMPLEMENTATION`. It has over 9000 lines, so search for the function or for section comments like `/* Norms */` instead of reading it all.
- `mat.c`: only includes `mat.h`. CI uses it to check for warnings.
- `tests/test_mat_*.c`: one program per function or group, using the macros in `tests/test.h`. The Makefile finds new files by itself.
- `tests/bench/compare/`: benchmarks against Eigen and OpenBLAS. They use the `zap.h` in the root.
- `tests/bench/zap/`: benchmarks of libmat alone. They use their own, different `zap.h`.
- `examples/`: small programs, which CI builds.

## Build and test

```bash
make check                                             # build and run all tests
make tests/test_mat_syrk && ./tests/test_mat_syrk      # one test
make bench-compare-gemm                                # one benchmark against Eigen and OpenBLAS
```

If there is no `cc`, as on Windows, add `CC=gcc`. `pixi run check` and `pixi run make <target>` bring their own tools.

Changes to `mat.h` have to pass in both precisions, with and without AVX2. Leave out `-mavx2 -mfma` on ARM.

```bash
make clean && make check CC="gcc"
make clean && make check CC="gcc -mavx2 -mfma"
make clean && make check CC="gcc -DMAT_DOUBLE_PRECISION"
make clean && make check CC="gcc -mavx2 -mfma -DMAT_DOUBLE_PRECISION"
```

Run `make clean` whenever the flags change, or make can reuse the old programs. It deletes everything in `tests/` and `examples/` that isn't a `.c`, `.cpp` or `.h` file.

`mat.c` has to build without warnings, as C and as C++. Delete `mat.o` afterwards, git doesn't ignore it.

```bash
gcc -O2 -Wall -Wextra -Werror -c mat.c -o mat.o
g++ -O2 -Wall -Werror -x c++ -c mat.c -o mat.o
```

The tests themselves print warnings about functions that are declared but not implemented, such as `mat_eig`. Those are expected.

x86 builds skip the NEON code. To at least compile it, use zig, then let CI run it. Zig turns asserts off at `-O2`, and `-UNDEBUG` turns them back on.

```bash
zig cc -target aarch64-linux-musl -UNDEBUG -O2 -Wall -Wextra -Werror -c mat.c -o mat.o
```

CI also runs the tests with ASan and UBSan. Do the same when you change `mat.h`, once with `-march=x86-64` and once with `-march=x86-64-v3` added to `CFLAGS` on x86. `-fno-sanitize-recover=all` makes undefined behaviour fail the test instead of only printing a message. On Windows use clang, as MinGW GCC has no sanitizers.

```bash
make clean && make check CC=clang CFLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -g -Wall -Wextra -I."
```

## Code conventions

- The code has to compile as both C and C++, so cast the result of `MAT_MALLOC` and the other allocators.
- Use `mat_elem_t`, `MAT_FABS`, `MAT_SQRT` and `MAT_DEFAULT_EPSILON` so that code works in both precisions.
- Storage is column-major. Use `MAT_AT(m, i, j)`, and make the inner loop walk down a column. `mat_from`, `mat_init` and `mat_new` take their values in row-major order.
- `mat_add(out, a, b)` writes to `out`. The version with an `r`, `mat_radd(a, b)`, returns a new matrix that the caller frees.
- Public functions start with `mat_`, are marked `MATDEF`, have a short comment at the declaration and check their arguments with `MAT_ASSERT`. Internal ones start with `mat__` and are marked `MAT_INTERNAL_STATIC`.
- Allocate with `MAT_MALLOC`, `MAT_CALLOC` and `MAT_FREE`, never with `malloc` directly. For temporary buffers in hot paths, use `mat_scratch_alloc_` and free them in reverse order.
- Check what a function returns before using it as an error code. `mat_chol` and `mat_solve_spd` return 0 or -1, but `mat_lu` and `mat_plu` return the number of swaps.
- The scratch buffer is shared and has no locking, so libmat isn't safe to call from several threads unless it is built with `MAT_NO_SCRATCH`. Don't use the scratch functions inside an OpenMP region.
- Neither the Makefile nor CI builds the OpenMP code. If you change it, build and test it yourself with `-fopenmp`.
- There is no formatter config. Match the code around your change and don't reformat the rest.
- Compare so that NaN fails. `!(diff < tol)` catches it, `diff >= tol` doesn't.

### SIMD kernels

`MAT_DISPATCH(name)` picks `mat__name_neon`, `mat__name_avx2` or `mat__name_scalar` when compiling. The scalar version always has to exist.

- Kernels without AVX2 code are listed as `#define mat__name_avx2 mat__name_scalar`. Remove the line when you add the AVX2 version.
- Use the `MAT_NEON_*` and `MAT_AVX2_*` macros so that one kernel covers both precisions.
- Don't pass or return AVX2 vectors by value. GCC on Windows misaligns them, which crashes.

### Tests

- Test sizes around the SIMD width and the block sizes, not just small matrices. Otherwise the fast code never runs.
- Tests for a fix have to fail without it.
- Many public functions have no test, such as `mat_pinv` and `mat_syr2k`, so `make check` can pass while they are broken. Search `tests/` for the function before you change it, and add a test if there is none.
- Update the matching `tests/bench/compare/bench_*.cpp` when a function's signature changes. `make check` doesn't build those.

## Workflow

- Only commit, push or open a PR when asked. Never commit or push directly to `main`, use a branch.
- Every fix needs a GitHub issue first. Search the open and closed ones, then file it with `.github/ISSUE_TEMPLATE/bug_report.md`.
- Commit messages and PR titles follow Conventional Commits, with `bench` as an extra type. Release notes are generated from them, so describe what changes for users.
- Fill in `.github/PULL_REQUEST_TEMPLATE.md`. Keep each PR to one logical change and write short, plain sentences. Only mention other issues and PRs that it depends on.
- If numeric code changes, compare speed with main, Eigen and OpenBLAS before calling the PR ready. The `bench` workflow starts by itself on PRs that change `mat.h`. Run it on main too with `gh workflow run bench --ref main`. The runners have different CPUs, so confirm small differences by alternating both builds on one machine.
- Single precision builds should also suit small chips later. Point out changes that add `double` maths, memory use or code size there.
- Don't add CMake. The Makefile and the header are enough.
- Ask before adding CI jobs. pixi is only for local development, so it doesn't get one.
