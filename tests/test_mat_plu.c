#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <stdlib.h>

// Helper to compute P * A where P is a permutation
static void apply_row_perm(Mat *out, const Mat *A, const Perm *p) {
    size_t n = A->rows;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            mat_set_at(out, i, j, mat_at(A, p->data[i], j));
        }
    }
}

static void test_plu_2x2(void) {
    TEST_BEGIN("plu_2x2");

    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        4, 3,
        6, 3
    });

    Mat *L = mat_mat(2, 2);
    Mat *U = mat_mat(2, 2);
    Perm *p = mat_perm(2);

    mat_plu(A, L, U, p);

    // Verify P * A = L * U
    Mat *PA = mat_mat(2, 2);
    apply_row_perm(PA, A, p);

    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(PA, LU, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(U);
    mat_free_mat(PA);
    mat_free_mat(LU);
    mat_free_perm(p);

    TEST_END();
}

static void test_plu_3x3(void) {
    TEST_BEGIN("plu_3x3");

    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        1, 2, 3,
        0, 1, 4,
        5, 6, 0
    });

    Mat *L = mat_mat(3, 3);
    Mat *U = mat_mat(3, 3);
    Perm *p = mat_perm(3);

    mat_plu(A, L, U, p);

    // Verify P * A = L * U
    Mat *PA = mat_mat(3, 3);
    apply_row_perm(PA, A, p);

    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(PA, LU, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(U);
    mat_free_mat(PA);
    mat_free_mat(LU);
    mat_free_perm(p);

    TEST_END();
}

static void test_plu_random(size_t n, const char *name, mat_elem_t tol) {
    TEST_BEGIN(name);

    Mat *A = mat_mat(n, n);
    // Make diagonally dominant to ensure good conditioning
    for (size_t i = 0; i < n; i++) {
        mat_elem_t row_sum = 0;
        for (size_t j = 0; j < n; j++) {
            mat_elem_t val = (mat_elem_t)(rand() % 100) / 10.0f - 5.0f;
            mat_set_at(A, i, j, val);
            if (i != j) row_sum += MAT_FABS(val);
        }
        mat_set_at(A, i, i, row_sum + 1.0f);
    }

    Mat *L = mat_mat(n, n);
    Mat *U = mat_mat(n, n);
    Perm *p = mat_perm(n);

    mat_plu(A, L, U, p);

    // Verify P * A = L * U
    Mat *PA = mat_mat(n, n);
    apply_row_perm(PA, A, p);

    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(PA, LU, tol));

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(U);
    mat_free_mat(PA);
    mat_free_mat(LU);
    mat_free_perm(p);

    TEST_END();
}

static void test_plu_row_swaps(void) {
    TEST_BEGIN("plu_row_swaps");

    // No large diagonal, so most columns need a swap. Sizes around the block sizes
    size_t sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 25, 33, 40, 64, 100, 200};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        size_t n = sizes[s];
        Mat *A = mat_mat(n, n);
        for (size_t i = 0; i < n * n; i++) {
            A->data[i] = (mat_elem_t)(rand() % 1000) / 100.0f - 5.0f;
        }

        Mat *L = mat_mat(n, n);
        Mat *U = mat_mat(n, n);
        Perm *p = mat_perm(n);

        mat_plu(A, L, U, p);

        Mat *PA = mat_mat(n, n);
        apply_row_perm(PA, A, p);
        Mat *LU = mat_rmul(L, U);

        CHECK(mat_equals_tol(PA, LU, 1e-3f));
        // The pivot is the largest entry, so nothing in L is above 1
        CHECK_FLOAT_EQ_TOL(mat_norm_max(L), 1.0f, 1e-6f);

        mat_free_mat(A);
        mat_free_mat(L);
        mat_free_mat(U);
        mat_free_mat(PA);
        mat_free_mat(LU);
        mat_free_perm(p);
    }

    TEST_END();
}

static void test_plu_in_place(void) {
    TEST_BEGIN("plu_in_place");

    // L or U can use the memory of A
    mat_elem_t values[] = {1, 2, 3, 0, 1, 4, 5, 6, 0};
    Mat *A = mat_from(3, 3, values);
    Mat *L = mat_mat(3, 3);
    Mat *U = mat_mat(3, 3);
    Mat *in_place = mat_from(3, 3, values);
    Mat *other = mat_mat(3, 3);
    Perm *p = mat_perm(3);

    mat_plu(A, L, U, p);

    mat_plu(in_place, other, in_place, p);
    CHECK(mat_equals(in_place, U));
    CHECK(mat_equals(other, L));

    mat_init(in_place, values);
    mat_plu(in_place, in_place, other, p);
    CHECK(mat_equals(in_place, L));
    CHECK(mat_equals(other, U));

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(U);
    mat_free_mat(in_place);
    mat_free_mat(other);
    mat_free_perm(p);

    TEST_END();
}

// Checks mat_plu on A * scale. The errors are relative to scale
static void check_plu(const Mat *A, mat_elem_t scale) {
    size_t n = A->rows;
    Mat *sA = mat_rscale(A, scale);
    Mat *L = mat_mat(n, n);
    Mat *U = mat_mat(n, n);
    Mat *PA = mat_mat(n, n);
    Perm *p = mat_perm(n);

    mat_plu(sA, L, U, p);

    // Not mat_scale, because 1 / scale can overflow
    for (size_t i = 0; i < n * n; i++) {
        U->data[i] /= scale;
    }
    apply_row_perm(PA, A, p);
    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(PA, LU, 1e-3f));

    mat_free_mat(sA);
    mat_free_mat(L);
    mat_free_mat(U);
    mat_free_mat(PA);
    mat_free_mat(LU);
    mat_free_perm(p);
}

// 1 / pivot overflows after a few columns, when only rounding errors are left
static void test_plu_low_rank(void) {
    TEST_BEGIN("plu_low_rank");

    // Which pivots become subnormal depends on rounding, so test both scales.
#ifdef MAT_DOUBLE_PRECISION
    mat_elem_t scale = 1e-300;
#else
    mat_elem_t scale = 1e-33f;
#endif
    Mat *A = mat_mat(27, 27);
    for (size_t i = 0; i < 27; i++) {
        for (size_t j = 0; j < 27; j++) {
            mat_set_at(A, i, j, (mat_elem_t)((i * 3 % 5) * (j * 4 % 6) + (i % 6) * (j % 5) + 1));
        }
    }
    check_plu(A, 1);
    check_plu(A, scale);
    mat_free_mat(A);

    A = mat_mat(10, 10);
    for (size_t i = 0; i < 10; i++) {
        for (size_t j = 0; j < 10; j++) {
            mat_set_at(A, i, j, (mat_elem_t)((i * 6 % 7) * (j * 4 % 7) + (i % 7) * (j % 7) + 1));
        }
    }
    check_plu(A, 1);
    check_plu(A, scale);
    mat_free_mat(A);

    TEST_END();
}

static void test_plu_subnormal(void) {
    TEST_BEGIN("plu_subnormal");

#ifdef MAT_DOUBLE_PRECISION
    mat_elem_t scale = 1e-310;
#else
    mat_elem_t scale = 1e-40f;
#endif
    size_t sizes[] = {2, 9, 16, 17, 25, 40, 64};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        Mat *A = mat_mat(sizes[s], sizes[s]);
        for (size_t i = 0; i < A->rows * A->cols; i++) {
            A->data[i] = (mat_elem_t)(rand() % 1000) / 100.0f - 5.0f;
        }
        check_plu(A, scale);
        mat_free_mat(A);
    }

    TEST_END();
}

static void test_det_consistency(void) {
    TEST_BEGIN("det_consistency");

    // Verify mat_det (using mat_plu) gives same result as manual computation via mat_lu
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        6, 1, 1,
        4, -2, 5,
        2, 8, 7
    });

    // Get determinant via mat_det (uses mat_plu)
    mat_elem_t det_plu = mat_det(A);

    // Compute determinant manually via mat_lu (full pivoting)
    Mat *L = mat_mat(3, 3);
    Mat *U = mat_mat(3, 3);
    Perm *p = mat_perm(3);
    Perm *q = mat_perm(3);

    int swaps = mat_lu(A, L, U, p, q);
    mat_elem_t det_lu = (swaps % 2 == 0) ? 1 : -1;
    for (size_t i = 0; i < 3; i++) {
        det_lu *= mat_at(U, i, i);
    }

    CHECK_FLOAT_EQ_TOL(det_plu, det_lu, 1e-4f);

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(U);
    mat_free_perm(p);
    mat_free_perm(q);

    TEST_END();
}

int main(void) {
    srand(42);

    test_plu_2x2();
    test_plu_3x3();
    test_plu_random(10, "plu_random_10x10", 1e-4f);
    test_plu_random(50, "plu_random_50x50", 1e-4f);
    test_plu_random(100, "plu_random_100x100", 1e-3f);
    test_plu_row_swaps();
    test_plu_in_place();
    test_plu_low_rank();
    test_plu_subnormal();
    test_det_consistency();

    TEST_SUMMARY();
}
