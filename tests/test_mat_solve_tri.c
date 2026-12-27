#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <stdlib.h>

static void test_solve_tril_2x2(void) {
  TEST_BEGIN("solve_tril_2x2");

  // L = [2, 0; 3, 4], x = [1, 2], b = L*x = [2, 11]
  Mat *L = mat_from(2, 2, (mat_elem_t[]){
    2, 0,
    3, 4
  });
  Vec *b = mat_vec_from(2, (mat_elem_t[]){2, 11});
  Vec *x = mat_vec(2);

  mat_solve_tril(x, L, b);

  CHECK_FLOAT_EQ_TOL(x->data[0], 1.0f, 1e-6f);
  CHECK_FLOAT_EQ_TOL(x->data[1], 2.0f, 1e-6f);

  mat_free_mat(L);
  mat_free_mat(b);
  mat_free_mat(x);

  TEST_END();
}

static void test_solve_tril_unit_2x2(void) {
  TEST_BEGIN("solve_tril_unit_2x2");

  // L = [1, 0; 3, 1] (unit diagonal), x = [1, 2], b = L*x = [1, 5]
  Mat *L = mat_from(2, 2, (mat_elem_t[]){
    1, 0,
    3, 1
  });
  Vec *b = mat_vec_from(2, (mat_elem_t[]){1, 5});
  Vec *x = mat_vec(2);

  mat_solve_tril_unit(x, L, b);

  CHECK_FLOAT_EQ_TOL(x->data[0], 1.0f, 1e-6f);
  CHECK_FLOAT_EQ_TOL(x->data[1], 2.0f, 1e-6f);

  mat_free_mat(L);
  mat_free_mat(b);
  mat_free_mat(x);

  TEST_END();
}

static void test_solve_triu_2x2(void) {
  TEST_BEGIN("solve_triu_2x2");

  // U = [2, 3; 0, 4], x = [1, 2], b = U*x = [8, 8]
  Mat *U = mat_from(2, 2, (mat_elem_t[]){
    2, 3,
    0, 4
  });
  Vec *b = mat_vec_from(2, (mat_elem_t[]){8, 8});
  Vec *x = mat_vec(2);

  mat_solve_triu(x, U, b);

  CHECK_FLOAT_EQ_TOL(x->data[0], 1.0f, 1e-6f);
  CHECK_FLOAT_EQ_TOL(x->data[1], 2.0f, 1e-6f);

  mat_free_mat(U);
  mat_free_mat(b);
  mat_free_mat(x);

  TEST_END();
}

static void test_solve_trilt_2x2(void) {
  TEST_BEGIN("solve_trilt_2x2");

  // L = [2, 0; 3, 4], L^T = [2, 3; 0, 4]
  // x = [1, 2], b = L^T * x = [8, 8]
  Mat *L = mat_from(2, 2, (mat_elem_t[]){
    2, 0,
    3, 4
  });
  Vec *b = mat_vec_from(2, (mat_elem_t[]){8, 8});
  Vec *x = mat_vec(2);

  mat_solve_trilt(x, L, b);

  CHECK_FLOAT_EQ_TOL(x->data[0], 1.0f, 1e-6f);
  CHECK_FLOAT_EQ_TOL(x->data[1], 2.0f, 1e-6f);

  mat_free_mat(L);
  mat_free_mat(b);
  mat_free_mat(x);

  TEST_END();
}

static void test_solve_tril_3x3(void) {
  TEST_BEGIN("solve_tril_3x3");

  Mat *L = mat_from(3, 3, (mat_elem_t[]){
    2, 0, 0,
    1, 3, 0,
    4, 2, 5
  });
  // x = [1, 2, 3], b = L*x = [2, 7, 23]
  Vec *b = mat_vec_from(3, (mat_elem_t[]){2, 7, 23});
  Vec *x = mat_vec(3);

  mat_solve_tril(x, L, b);

  CHECK_FLOAT_EQ_TOL(x->data[0], 1.0f, 1e-5f);
  CHECK_FLOAT_EQ_TOL(x->data[1], 2.0f, 1e-5f);
  CHECK_FLOAT_EQ_TOL(x->data[2], 3.0f, 1e-5f);

  mat_free_mat(L);
  mat_free_mat(b);
  mat_free_mat(x);

  TEST_END();
}

// Solves with all four functions, into a new vector and in place. The matrix is
// full, so reading the wrong triangle gives a wrong result
static void test_solve_random(size_t n, const char *name, mat_elem_t tol) {
  TEST_BEGIN(name);

  void (*solve[])(Vec *, const Mat *, const Vec *) = {
    mat_solve_tril, mat_solve_tril_unit, mat_solve_triu, mat_solve_trilt
  };

  // Small off-diagonal values keep it well-conditioned
  Mat *A = mat_mat(n, n);
  for (size_t i = 0; i < n * n; i++) {
    A->data[i] = ((mat_elem_t)(rand() % 100) / 50 - 1) / n;
  }
  for (size_t i = 0; i < n; i++) {
    mat_set_at(A, i, i, 2);
  }

  Vec *b = mat_vec(n);
  Vec *x = mat_vec(n);
  Vec *y = mat_vec(n);
  for (size_t i = 0; i < n; i++) {
    b->data[i] = (mat_elem_t)(rand() % 100) / 10;
  }

  for (size_t k = 0; k < 4; k++) {
    solve[k](x, A, b);
    mat_deep_copy(y, b);
    solve[k](y, A, y);

    for (size_t i = 0; i < n; i++) {
      mat_elem_t sum = (k == 1 ? 1 : 2) * x->data[i];
      for (size_t j = 0; j < n; j++) {
        if (k < 2 ? j < i : j > i) {
          sum += (k == 3 ? mat_at(A, j, i) : mat_at(A, i, j)) * x->data[j];
        }
      }
      CHECK_FLOAT_EQ_TOL(sum, b->data[i], tol);
      CHECK_FLOAT_EQ_TOL(y->data[i], x->data[i], tol);
    }
  }

  mat_free_mat(A);
  mat_free_mat(b);
  mat_free_mat(x);
  mat_free_mat(y);

  TEST_END();
}

int main(void) {
  srand(42);

  test_solve_tril_2x2();
  test_solve_tril_unit_2x2();
  test_solve_triu_2x2();
  test_solve_trilt_2x2();
  test_solve_tril_3x3();
  test_solve_random(1, "solve_random_1x1", 1e-4f);
  test_solve_random(10, "solve_random_10x10", 1e-4f);
  test_solve_random(50, "solve_random_50x50", 1e-4f);
  test_solve_random(100, "solve_random_100x100", 1e-4f);

  TEST_SUMMARY();
}
