#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"

// Check if matrix is upper triangular (below diagonal is zero)
// Tolerance scales with matrix dimension to account for float32 precision
static int is_upper_triangular_tol(const Mat *R, mat_elem_t tol) {
    for (size_t i = 1; i < R->rows; i++) {
        for (size_t j = 0; j < i && j < R->cols; j++) {
            if (!(MAT_FABS(MAT_AT(R, i, j)) <= tol)) {
                return 0;
            }
        }
    }
    return 1;
}

static int is_upper_triangular(const Mat *R) {
    return is_upper_triangular_tol(R, (mat_elem_t)R->rows * MAT_DEFAULT_EPSILON);
}

// Check if Q^T * Q = I (Q is orthogonal)
static int is_orthogonal(const Mat *Q) {
    Mat *Qt = mat_rt(Q);
    Mat *QtQ = mat_rmul(Qt, Q);
    Mat *I = mat_reye(Q->rows);
    int result = mat_equals_tol(QtQ, I, 10 * MAT_DEFAULT_EPSILON);
    mat_free_mat(Qt);
    mat_free_mat(QtQ);
    mat_free_mat(I);
    return result;
}

void test_qr_3x3(void) {
    TEST_BEGIN("mat_qr 3x3");
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        12, -51,   4,
         6, 167, -68,
        -4,  24, -41
    });
    Mat *Q = mat_mat(3, 3);
    Mat *R = mat_mat(3, 3);

    mat_qr(A, Q, R);

    // Check Q is orthogonal
    CHECK(is_orthogonal(Q));

    // Check R is upper triangular
    CHECK(is_upper_triangular(R));

    // Check A = Q * R (larger tolerance for large values in float32)
    Mat *QR = mat_rmul(Q, R);
    CHECK(mat_equals_tol(A, QR, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(Q);
    mat_free_mat(R);
    mat_free_mat(QR);
    TEST_END();
}

void test_qr_4x3(void) {
    TEST_BEGIN("mat_qr 4x3 (overdetermined)");
    Mat *A = mat_from(4, 3, (mat_elem_t[]){
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12
    });
    Mat *Q = mat_mat(4, 4);
    Mat *R = mat_mat(4, 3);

    mat_qr(A, Q, R);

    CHECK(is_orthogonal(Q));
    CHECK(is_upper_triangular(R));

    Mat *QR = mat_rmul(Q, R);
    CHECK(mat_equals_tol(A, QR, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(Q);
    mat_free_mat(R);
    mat_free_mat(QR);
    TEST_END();
}

void test_qr_identity(void) {
    TEST_BEGIN("mat_qr identity matrix");
    Mat *A = mat_reye(3);
    Mat *Q = mat_mat(3, 3);
    Mat *R = mat_mat(3, 3);

    mat_qr(A, Q, R);

    CHECK(is_orthogonal(Q));
    CHECK(is_upper_triangular(R));

    Mat *QR = mat_rmul(Q, R);
    CHECK(mat_equals_tol(A, QR, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(Q);
    mat_free_mat(R);
    mat_free_mat(QR);
    TEST_END();
}

void test_qr_random_100x50(void) {
    TEST_BEGIN("mat_qr 100x50 random");
    size_t m = 100, n = 50;
    Mat *A = mat_mat(m, n);
    srand(42);
    for (size_t i = 0; i < m * n; i++) {
        A->data[i] = (mat_elem_t)rand() / RAND_MAX * 2 - 1;
    }
    Mat *Q = mat_mat(m, m);
    Mat *R = mat_mat(m, n);

    mat_qr(A, Q, R);

    CHECK(is_orthogonal(Q));
    CHECK(is_upper_triangular(R));

    Mat *QR = mat_rmul(Q, R);
    CHECK(mat_equals_tol(A, QR, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(Q);
    mat_free_mat(R);
    mat_free_mat(QR);
    TEST_END();
}

// 1e-7 is below MAT_DEFAULT_EPSILON. Squaring 1e-30 or 1e25 underflows or
// overflows a float.
static void test_qr_scaled(mat_elem_t scale, const char *name) {
    TEST_BEGIN(name);
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
         2, -1, -2,
        -4,  6,  3,
        -4, -2,  8
    });
    Mat *sA = mat_rscale(A, scale);
    Mat *Q = mat_mat(3, 3);
    Mat *R = mat_mat(3, 3);

    mat_qr(sA, Q, R);
    mat_scale(R, 1 / scale);

    CHECK(is_orthogonal(Q));
    CHECK(is_upper_triangular(R));

    // Compare elements directly so that NaN fails
    Mat *QR = mat_rmul(Q, R);
    for (size_t i = 0; i < 9; i++) {
        CHECK(MAT_FABS(QR->data[i] - A->data[i]) < 1e-5f);
    }

    mat_free_mat(A);
    mat_free_mat(sA);
    mat_free_mat(Q);
    mat_free_mat(R);
    mat_free_mat(QR);
    TEST_END();
}

// Checks mat_qr and mat_qr_r on A * scale. The errors are relative to scale
static void check_qr(const Mat *A, mat_elem_t scale, mat_elem_t tol) {
    size_t m = A->rows, n = A->cols;
    Mat *sA = mat_rscale(A, scale);
    Mat *Q = mat_mat(m, m);
    Mat *R = mat_mat(m, n);
    Mat *R_only = mat_mat(m, n);

    mat_qr(sA, Q, R);
    mat_qr_r(sA, R_only);
    // Not mat_scale, because 1 / scale can overflow
    for (size_t i = 0; i < m * n; i++) {
        R->data[i] /= scale;
        R_only->data[i] /= scale;
    }
    Mat *QR = mat_rmul(Q, R);

    CHECK(is_orthogonal(Q));
    CHECK(is_upper_triangular_tol(R, tol));
    CHECK(mat_equals_tol(A, QR, tol));
    CHECK(mat_equals_tol(R, R_only, tol));

    mat_free_mat(sA);
    mat_free_mat(Q);
    mat_free_mat(R);
    mat_free_mat(R_only);
    mat_free_mat(QR);
}

// Only rounding errors are left after the first column, and they shrink with
// every further one until 1 / v0 overflows. Blocked from 64 columns on
static void test_qr_low_rank(void) {
    TEST_BEGIN("mat_qr low rank");
    size_t sizes[] = {10, 25, 40, 63, 64, 65};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        Mat *A = mat_ones(sizes[s], sizes[s]);
        check_qr(A, 1, 1e-4f);
        mat_free_mat(A);
    }
    TEST_END();
}

static void test_qr_subnormal(void) {
    TEST_BEGIN("mat_qr subnormal values");
#ifdef MAT_DOUBLE_PRECISION
    // The squares of the first two underflow
    mat_elem_t scales[] = {1e-161, 1e-170, 1e-310};
#else
    mat_elem_t scales[] = {1e-40f};
#endif
    size_t cols[] = {3, 17, 63, 64, 70};
    for (size_t s = 0; s < sizeof(scales) / sizeof(scales[0]); s++) {
        for (size_t c = 0; c < sizeof(cols) / sizeof(cols[0]); c++) {
            Mat *A = mat_mat(cols[c] + 3, cols[c]);
            for (size_t i = 0; i < A->rows * A->cols; i++) {
                A->data[i] = (mat_elem_t)(rand() % 1000) / 100.0f - 5.0f;
            }
            check_qr(A, scales[s], 1e-3f);
            mat_free_mat(A);
        }
    }
    TEST_END();
}

int main(void) {
    printf("mat_qr:\n");

    test_qr_3x3();
    test_qr_4x3();
    test_qr_identity();
    test_qr_random_100x50();
    test_qr_scaled(1e-7f, "mat_qr small values");
    test_qr_scaled(1e-30f, "mat_qr tiny values");
    test_qr_scaled(1e25f, "mat_qr large values");
    test_qr_low_rank();
    test_qr_subnormal();

    TEST_SUMMARY();
}
