#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"

static void test_lu_3x3(void) {
    TEST_BEGIN("lu_3x3");

    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        2, -1, -2,
        -4, 6, 3,
        -4, -2, 8
    });

    Mat *L = mat_mat(3, 3);
    Mat *U = mat_mat(3, 3);
    Perm *p = mat_perm(3);
    Perm *q = mat_perm(3);

    mat_lu(A, L, U, p, q);

    // Verify P * A * Q = L * U
    Mat *PAQ = mat_mat(3, 3);
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) {
            mat_set_at(PAQ, i, j, mat_at(A, p->data[i], q->data[j]));
        }
    }

    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(LU, PAQ, 1e-5f));

    mat_free_mat(A); mat_free_mat(L); mat_free_mat(U);
    mat_free_mat(PAQ); mat_free_mat(LU);
    mat_free_perm(p); mat_free_perm(q);

    TEST_END();
}

static void test_lu_4x4(void) {
    TEST_BEGIN("lu_4x4");

    Mat *A = mat_from(4, 4, (mat_elem_t[]){
        4, 3, 2, 1,
        3, 4, 3, 2,
        2, 3, 4, 3,
        1, 2, 3, 4
    });

    Mat *L = mat_mat(4, 4);
    Mat *U = mat_mat(4, 4);
    Perm *p = mat_perm(4);
    Perm *q = mat_perm(4);

    mat_lu(A, L, U, p, q);

    Mat *PAQ = mat_mat(4, 4);
    for (size_t i = 0; i < 4; i++) {
        for (size_t j = 0; j < 4; j++) {
            mat_set_at(PAQ, i, j, mat_at(A, p->data[i], q->data[j]));
        }
    }

    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(LU, PAQ, 1e-5f));

    mat_free_mat(A); mat_free_mat(L); mat_free_mat(U);
    mat_free_mat(PAQ); mat_free_mat(LU);
    mat_free_perm(p); mat_free_perm(q);

    TEST_END();
}

static void test_lu_small_scale(void) {
    TEST_BEGIN("lu_small_scale");

    // Well-conditioned, but every pivot is below MAT_DEFAULT_EPSILON
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        1e-10f, 2e-10f,
        3e-10f, 4e-10f
    });

    Mat *L = mat_mat(2, 2);
    Mat *U = mat_mat(2, 2);
    Perm *p = mat_perm(2);
    Perm *q = mat_perm(2);

    mat_lu(A, L, U, p, q);

    Mat *PAQ = mat_mat(2, 2);
    for (size_t i = 0; i < 2; i++) {
        for (size_t j = 0; j < 2; j++) {
            mat_set_at(PAQ, i, j, mat_at(A, p->data[i], q->data[j]));
        }
    }

    Mat *LU = mat_rmul(L, U);

    // Tolerance is relative to the 1e-10 scale of A
    CHECK(mat_equals_tol(LU, PAQ, 1e-15f));

    mat_free_mat(A); mat_free_mat(L); mat_free_mat(U);
    mat_free_mat(PAQ); mat_free_mat(LU);
    mat_free_perm(p); mat_free_perm(q);

    TEST_END();
}

static void test_lu_random(size_t n, const char *name) {
    TEST_BEGIN(name);

    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            mat_set_at(A, i, j, (mat_elem_t)(rand() % 200 - 100) / 10.0f);
        }
    }

    Mat *L = mat_mat(n, n);
    Mat *U = mat_mat(n, n);
    Perm *p = mat_perm(n);
    Perm *q = mat_perm(n);

    mat_lu(A, L, U, p, q);

    Mat *PAQ = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            mat_set_at(PAQ, i, j, mat_at(A, p->data[i], q->data[j]));
        }
    }

    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(LU, PAQ, 1e-4f));

    mat_free_mat(A); mat_free_mat(L); mat_free_mat(U);
    mat_free_mat(PAQ); mat_free_mat(LU);
    mat_free_perm(p); mat_free_perm(q);

    TEST_END();
}

// Checks mat_lu on A * scale. The errors are relative to scale
static void check_lu(const Mat *A, mat_elem_t scale) {
    size_t n = A->rows;
    Mat *sA = mat_rscale(A, scale);
    Mat *L = mat_mat(n, n);
    Mat *U = mat_mat(n, n);
    Mat *PAQ = mat_mat(n, n);
    Perm *p = mat_perm(n);
    Perm *q = mat_perm(n);

    mat_lu(sA, L, U, p, q);

    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            mat_set_at(PAQ, i, j, mat_at(A, p->data[i], q->data[j]));
            // Not mat_scale, because 1 / scale can overflow
            mat_set_at(U, i, j, mat_at(U, i, j) / scale);
        }
    }

    Mat *LU = mat_rmul(L, U);

    CHECK(mat_equals_tol(LU, PAQ, 1e-3f));

    mat_free_mat(sA); mat_free_mat(L); mat_free_mat(U);
    mat_free_mat(PAQ); mat_free_mat(LU);
    mat_free_perm(p); mat_free_perm(q);
}

// 1 / pivot overflows after a few columns, when only rounding errors are left
static void test_lu_low_rank(void) {
    TEST_BEGIN("lu_low_rank");

#ifdef MAT_DOUBLE_PRECISION
    mat_elem_t scale = 1e-300;
#else
    mat_elem_t scale = 1e-33f;
#endif
    for (size_t n = 10; n <= 40; n++) {
        Mat *A = mat_mat(n, n);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                mat_set_at(A, i, j, (mat_elem_t)((i * 3 % 5) * (j * 4 % 6) + (i % 6) * (j % 5) + 1));
            }
        }
        check_lu(A, 1);
        check_lu(A, scale);
        mat_free_mat(A);
    }

    TEST_END();
}

static void test_lu_subnormal(void) {
    TEST_BEGIN("lu_subnormal");

#ifdef MAT_DOUBLE_PRECISION
    mat_elem_t scale = 1e-310;
#else
    mat_elem_t scale = 1e-40f;
#endif
    size_t sizes[] = {2, 5, 9, 33};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        Mat *A = mat_mat(sizes[s], sizes[s]);
        for (size_t i = 0; i < A->rows * A->cols; i++) {
            A->data[i] = (mat_elem_t)(rand() % 200 - 100) / 10.0f;
        }
        check_lu(A, scale);
        mat_free_mat(A);
    }

    TEST_END();
}

int main(void) {
    test_lu_3x3();
    test_lu_4x4();
    test_lu_small_scale();
    test_lu_low_rank();
    test_lu_subnormal();
    test_lu_random(10, "lu_random_10x10");
    test_lu_random(50, "lu_random_50x50");
    test_lu_random(100, "lu_random_100x100");

    TEST_SUMMARY();
}
