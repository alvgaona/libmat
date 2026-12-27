#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <stdlib.h>

// Helper to create a symmetric positive definite matrix: A = B * B^T + n*I
static void make_spd(Mat *A) {
    size_t n = A->rows;

    // Create random matrix B
    Mat *B = mat_mat(n, n);
    for (size_t i = 0; i < n * n; i++) {
        B->data[i] = (mat_elem_t)(rand() % 100) / 10.0f - 5.0f;
    }

    // A = B * B^T
    Mat *Bt = mat_rt(B);
    Mat *BBt = mat_rmul(B, Bt);
    mat_deep_copy(A, BBt);

    // Add n*I to ensure positive definiteness
    for (size_t i = 0; i < n; i++) {
        mat_set_at(A, i, i, mat_at(A, i, i) + (mat_elem_t)n);
    }

    mat_free_mat(B);
    mat_free_mat(Bt);
    mat_free_mat(BBt);
}

// Verify L is lower triangular (upper triangle is zero)
static int is_lower_triangular(const Mat *L, mat_elem_t tol) {
    size_t n = L->rows;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i + 1; j < n; j++) {
            if (MAT_FABS(mat_at(L, i, j)) > tol) {
                return 0;
            }
        }
    }
    return 1;
}

static void test_chol_2x2_identity(void) {
    TEST_BEGIN("chol_2x2_identity");

    Mat *A = mat_mat(2, 2);
    mat_eye(A);
    Mat *L = mat_mat(2, 2);

    int result = mat_chol(A, L);
    CHECK(result == 0);

    // L should be identity for identity matrix
    CHECK_FLOAT_EQ_TOL(mat_at(L, 0, 0), 1.0f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(mat_at(L, 0, 1), 0.0f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(mat_at(L, 1, 0), 0.0f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(mat_at(L, 1, 1), 1.0f, 1e-6f);

    mat_free_mat(A);
    mat_free_mat(L);

    TEST_END();
}

static void test_chol_2x2_known(void) {
    TEST_BEGIN("chol_2x2_known");

    // A = [4 2; 2 5] is SPD
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        4, 2,
        2, 5
    });

    Mat *L = mat_mat(2, 2);

    int result = mat_chol(A, L);
    CHECK(result == 0);

    // Expected L = [2 0; 1 2] (L * L^T = A)
    CHECK_FLOAT_EQ_TOL(mat_at(L, 0, 0), 2.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(mat_at(L, 0, 1), 0.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(mat_at(L, 1, 0), 1.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(mat_at(L, 1, 1), 2.0f, 1e-5f);

    // Verify L * L^T = A
    Mat *Lt = mat_rt(L);
    Mat *LLt = mat_rmul(L, Lt);

    CHECK(mat_equals_tol(A, LLt, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(Lt);
    mat_free_mat(LLt);

    TEST_END();
}

static void test_chol_3x3_known(void) {
    TEST_BEGIN("chol_3x3_known");

    // A = [4 12 -16; 12 37 -43; -16 -43 98] is SPD
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        4, 12, -16,
        12, 37, -43,
        -16, -43, 98
    });

    Mat *L = mat_mat(3, 3);

    int result = mat_chol(A, L);
    CHECK(result == 0);

    // Verify L is lower triangular
    CHECK(is_lower_triangular(L, 1e-5f));

    // Verify L * L^T = A
    Mat *Lt = mat_rt(L);
    Mat *LLt = mat_rmul(L, Lt);

    CHECK(mat_equals_tol(A, LLt, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(Lt);
    mat_free_mat(LLt);

    TEST_END();
}

static void test_chol_not_positive_definite(void) {
    TEST_BEGIN("chol_not_positive_definite");

    // A = [1 2; 2 1] is not positive definite (eigenvalues: 3, -1)
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        1, 2,
        2, 1
    });

    Mat *L = mat_mat(2, 2);

    int result = mat_chol(A, L);
    CHECK(result == -1);

    mat_free_mat(A);
    mat_free_mat(L);

    TEST_END();
}

// The factorization works in blocks, so fail in the first, second and last one
static void test_chol_not_positive_definite_late(void) {
    TEST_BEGIN("chol_not_positive_definite_late");

    size_t n = 50;
    size_t bad[] = {0, 20, 49};
    Mat *A = mat_mat(n, n);
    Mat *L = mat_mat(n, n);

    for (size_t i = 0; i < 3; i++) {
        make_spd(A);
        mat_set_at(A, bad[i], bad[i], -1);
        CHECK(mat_chol(A, L) == -1);
    }

    mat_free_mat(A);
    mat_free_mat(L);

    TEST_END();
}

// Small and large matrices use different code
static void test_chol_nan(void) {
    TEST_BEGIN("chol_nan");

    size_t sizes[] = {2, 50};

    for (size_t i = 0; i < 2; i++) {
        size_t n = sizes[i];
        size_t bad[][2] = {{0, 0}, {n - 1, 0}, {n - 1, n - 1}};
        Mat *A = mat_mat(n, n);
        Mat *L = mat_mat(n, n);

        for (size_t k = 0; k < 3; k++) {
            make_spd(A);
            mat_set_at(A, bad[k][0], bad[k][1], NAN);
            mat_set_at(A, bad[k][1], bad[k][0], NAN);
            CHECK(mat_chol(A, L) == -1);
        }

        mat_free_mat(A);
        mat_free_mat(L);
    }

    TEST_END();
}

static void test_chol_random(size_t n, const char *name, mat_elem_t tol) {
    TEST_BEGIN(name);

    Mat *A = mat_mat(n, n);
    make_spd(A);

    Mat *L = mat_mat(n, n);

    int result = mat_chol(A, L);
    CHECK(result == 0);

    // Verify L is lower triangular
    CHECK(is_lower_triangular(L, tol));

    // Verify L * L^T = A
    Mat *Lt = mat_rt(L);
    Mat *LLt = mat_rmul(L, Lt);

    CHECK(mat_equals_tol(A, LLt, tol));

    mat_free_mat(A);
    mat_free_mat(L);
    mat_free_mat(Lt);
    mat_free_mat(LLt);

    TEST_END();
}

static void test_chol_diagonal_positive(void) {
    TEST_BEGIN("chol_diagonal_positive");

    // All diagonal elements of L should be positive
    Mat *A = mat_mat(5, 5);
    make_spd(A);

    Mat *L = mat_mat(5, 5);

    int result = mat_chol(A, L);
    CHECK(result == 0);

    for (size_t i = 0; i < 5; i++) {
        CHECK(mat_at(L, i, i) > 0);
    }

    mat_free_mat(A);
    mat_free_mat(L);

    TEST_END();
}

int main(void) {
    srand(42);

    test_chol_2x2_identity();
    test_chol_2x2_known();
    test_chol_3x3_known();
    test_chol_not_positive_definite();
    test_chol_random(10, "chol_random_10x10", 1e-4f);
    test_chol_random(50, "chol_random_50x50", 1e-3f);
    test_chol_random(100, "chol_random_100x100", 1e-2f);
    test_chol_random(128, "chol_random_128x128", 1e-2f);
    test_chol_random(200, "chol_random_200x200", 5e-2f);
    test_chol_diagonal_positive();
    test_chol_not_positive_definite_late();
    test_chol_nan();
    test_chol_random(21, "chol_random_21x21", 1e-3f);
    test_chol_random(33, "chol_random_33x33", 1e-3f);
    test_chol_random(400, "chol_random_400x400", 5e-2f);

    TEST_SUMMARY();
}
