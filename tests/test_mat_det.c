#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"

static void test_det_2x2(void) {
    TEST_BEGIN("det_2x2");

    // det([[a, b], [c, d]]) = ad - bc
    // det([[3, 8], [4, 6]]) = 3*6 - 8*4 = 18 - 32 = -14
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        3, 8,
        4, 6
    });

    mat_elem_t det = mat_det(A);
    CHECK_FLOAT_EQ_TOL(det, -14.0f, 1e-5f);

    mat_free_mat(A);

    TEST_END();
}

static void test_det_3x3(void) {
    TEST_BEGIN("det_3x3");

    // det([[6, 1, 1], [4, -2, 5], [2, 8, 7]]) = -306
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        6, 1, 1,
        4, -2, 5,
        2, 8, 7
    });

    mat_elem_t det = mat_det(A);
    CHECK_FLOAT_EQ_TOL(det, -306.0f, 1e-4f);

    mat_free_mat(A);

    TEST_END();
}

static void test_det_identity(void) {
    TEST_BEGIN("det_identity_5x5");

    // det(I) = 1
    Mat *I = mat_reye(5);

    mat_elem_t det = mat_det(I);
    CHECK_FLOAT_EQ_TOL(det, 1.0f, 1e-5f);

    mat_free_mat(I);

    TEST_END();
}

static void test_det_singular(void) {
    TEST_BEGIN("det_singular_3x3");

    // Singular matrix (row 3 = row 1 + row 2), det = 0
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        1, 2, 3,
        4, 5, 6,
        5, 7, 9
    });

    mat_elem_t det = mat_det(A);
    CHECK_FLOAT_EQ_TOL(det, 0.0f, 1e-5f);

    mat_free_mat(A);

    TEST_END();
}

static void test_det_4x4(void) {
    TEST_BEGIN("det_4x4");

    // det([[1,2,3,4], [5,6,7,8], [2,6,4,8], [3,1,1,2]]) = 72
    Mat *A = mat_from(4, 4, (mat_elem_t[]){
        1, 2, 3, 4,
        5, 6, 7, 8,
        2, 6, 4, 8,
        3, 1, 1, 2
    });

    mat_elem_t det = mat_det(A);
    CHECK_FLOAT_EQ_TOL(det, 72.0f, 1e-4f);

    mat_free_mat(A);

    TEST_END();
}

static void test_det_row_swaps(void) {
    TEST_BEGIN("det_row_swaps");

    // The identity with its rows shifted by one, which takes n - 1 swaps
    for (size_t n = 49; n <= 50; n++) {
        Mat *A = mat_mat(n, n);
        for (size_t i = 0; i < n; i++) {
            mat_set_at(A, i, (i + 1) % n, 1);
        }

        CHECK_FLOAT_EQ(mat_det(A), n % 2 == 0 ? -1.0f : 1.0f);

        mat_free_mat(A);
    }

    TEST_END();
}

static void test_det_low_rank(void) {
    TEST_BEGIN("det_low_rank");

    // Rank 3. Which pivots become subnormal depends on rounding, so test
    // both the original matrices and scaled copies.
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
    CHECK_FLOAT_EQ(mat_det(A), 0.0f);
    mat_scale(A, scale);
    CHECK_FLOAT_EQ(mat_det(A), 0.0f);
    mat_free_mat(A);

    A = mat_mat(10, 10);
    for (size_t i = 0; i < 10; i++) {
        for (size_t j = 0; j < 10; j++) {
            mat_set_at(A, i, j, (mat_elem_t)((i * 6 % 7) * (j * 4 % 7) + (i % 7) * (j % 7) + 1));
        }
    }
    CHECK_FLOAT_EQ(mat_det(A), 0.0f);
    mat_scale(A, scale);
    CHECK_FLOAT_EQ(mat_det(A), 0.0f);
    mat_free_mat(A);

    TEST_END();
}

int main(void) {
    test_det_2x2();
    test_det_3x3();
    test_det_identity();
    test_det_singular();
    test_det_4x4();
    test_det_row_swaps();
    test_det_low_rank();

    TEST_SUMMARY();
}
