/*
 * bench_gemm.c - Compare compilers on GEMM: the same plain loops in C and Blood
 *
 * Build and run (CC picks the C compiler):
 *   make bench-blood
 *
 * No intrinsics on either side: any SIMD comes from the compilers.
 * "Blood sliced" shows what bounds checks in the inner loop cost "Blood".
 */

#define ZAP_IMPLEMENTATION
#include "zap.h"

#define MAT_IMPLEMENTATION
#include "mat.h"

#ifdef MAT_DOUBLE_PRECISION
#error "bench_gemm.c compares f32 only"
#endif

// Blood slices arrive as (pointer, length)
void gemm_blood(uint64_t n, const float *a, size_t a_len, const float *b,
                size_t b_len, float *c, size_t c_len);
void gemm_blood_sliced(uint64_t n, const float *a, size_t a_len, const float *b,
                       size_t b_len, float *c, size_t c_len);

// c = a * b, column-major n x n. Same loops as gemm in gemm.blood.
// restrict: Blood also knows that c overlaps neither a nor b.
static void gemm_c(size_t n, const float *restrict a, const float *restrict b,
                   float *restrict c) {
  for (size_t i = 0; i < n * n; i++)
    c[i] = 0;
  for (size_t j = 0; j < n; j++)
    for (size_t k = 0; k < n; k++) {
      float bkj = b[j * n + k];
      for (size_t i = 0; i < n; i++)
        c[j * n + i] += a[k * n + i] * bkj;
    }
}

typedef struct {
  Mat *A, *B, *C;
  size_t n;
} ctx_t;

static void run_c(ctx_t *x) { gemm_c(x->n, x->A->data, x->B->data, x->C->data); }

static void run_blood(ctx_t *x) {
  size_t len = x->n * x->n;
  gemm_blood(x->n, x->A->data, len, x->B->data, len, x->C->data, len);
}

static void run_sliced(ctx_t *x) {
  size_t len = x->n * x->n;
  gemm_blood_sliced(x->n, x->A->data, len, x->B->data, len, x->C->data, len);
}

static void bench(zap_bencher_t *b, ctx_t *x, void (*run)(ctx_t *)) {
  zap_bencher_set_throughput_elements(b, 2 * x->n * x->n * x->n); // FLOPs
  ZAP_ITER(b, {
    run(x);
    zap_black_box(x->C->data);
  });
}

static void bench_c(zap_bencher_t *b, void *x) { bench(b, x, run_c); }
static void bench_blood(zap_bencher_t *b, void *x) { bench(b, x, run_blood); }
static void bench_sliced(zap_bencher_t *b, void *x) { bench(b, x, run_sliced); }

static Mat *random_mat(size_t n) {
  Mat *m = mat_mat(n, n);
  for (size_t i = 0; i < n * n; i++)
    m->data[i] = (float)rand() / (float)RAND_MAX;
  return m;
}

// Exits unless every version matches libmat, so a wrong one is never timed
static void check(ctx_t *x) {
  Mat *want = mat_rmul(x->A, x->B);
  void (*runs[])(ctx_t *) = {run_c, run_blood, run_sliced};
  const char *names[] = {"C", "Blood", "Blood sliced"};
  for (size_t i = 0; i < 3; i++) {
    runs[i](x);
    if (!mat_equals_tol(want, x->C, 1e-2f)) {
      fprintf(stderr, "%s disagrees with libmat at n=%zu\n", names[i], x->n);
      exit(1);
    }
  }
  mat_free_mat(want);
}

int main(int argc, char **argv) {
  zap_parse_args(argc, argv);
  srand(42);

  zap_compare_group_t *g = zap_compare_group("gemm_blood");
  size_t sizes[] = {64, 128, 256, 512};
  for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
    size_t n = sizes[s];
    ctx_t x = {random_mat(n), random_mat(n), mat_mat(n, n), n};
    check(&x);
    zap_compare_ctx_t *cmp =
        zap_compare_begin(g, zap_benchmark_id("n", (int64_t)n), &x, sizeof(x));
    zap_compare_impl(cmp, "C", bench_c);
    zap_compare_impl(cmp, "Blood", bench_blood);
    zap_compare_impl(cmp, "Blood sliced", bench_sliced);
    zap_compare_end(cmp);
    mat_free_mat(x.A);
    mat_free_mat(x.B);
    mat_free_mat(x.C);
  }
  zap_compare_group_finish(g);
  return zap_finalize();
}
