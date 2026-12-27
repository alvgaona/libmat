#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <float.h>

// Largest entry of A * P * A - A, relative to the largest entry of A
static mat_elem_t apa_error(const Mat *A, const Mat *P) {
    Mat *AP = mat_rmul(A, P);
    Mat *APA = mat_rmul(AP, A);
    mat_elem_t max = mat_norm_max(A);
    mat_elem_t error = 0;
    for (size_t i = 0; i < A->rows * A->cols; i++) {
        mat_elem_t diff = MAT_FABS(APA->data[i] - A->data[i]) / max;
        if (isnan(diff)) {
            error = diff;
            break;
        }
        if (diff > error) error = diff;
    }
    mat_free_mat(AP);
    mat_free_mat(APA);
    return error;
}

static int is_product_symmetric(const Mat *A, const Mat *B, mat_elem_t tol) {
    Mat *AB = mat_rmul(A, B);
    Mat *ABt = mat_rt(AB);
    int result = mat_equals_tol(AB, ABt, tol);
    mat_free_mat(AB);
    mat_free_mat(ABt);
    return result;
}

void test_pinv_known(void) {
    TEST_BEGIN("mat_pinv known values");
    Mat *A = mat_from(3, 2, (mat_elem_t[]){
        2, 0,
        0, 0,
        0, -4
    });
    Mat *P = mat_mat(2, 3);
    Mat *expected = mat_from(2, 3, (mat_elem_t[]){
        0.5f, 0, 0,
        0, 0, -0.25f
    });
    mat_pinv(P, A);
    CHECK(mat_equals_tol(P, expected, 1e-6f));
    mat_free_mat(A);
    mat_free_mat(P);
    mat_free_mat(expected);
    TEST_END();
}

void test_pinv_zero(void) {
    TEST_BEGIN("mat_pinv zero matrix");
    size_t sizes[][2] = {{4, 4}, {25, 3}, {3, 25}};
    for (size_t t = 0; t < 3; t++) {
        Mat *A = mat_zeros(sizes[t][0], sizes[t][1]);
        Mat *P = mat_ones(sizes[t][1], sizes[t][0]);
        mat_pinv(P, A);
        CHECK(mat_norm_max(P) == 0);
        mat_free_mat(A);
        mat_free_mat(P);
    }
    TEST_END();
}

// Issue #47: these were only accurate to about 1e-9 in double precision
void test_pinv_working_precision(void) {
    TEST_BEGIN("mat_pinv working precision");
    mat_elem_t eps = sizeof(mat_elem_t) == sizeof(double) ? DBL_EPSILON : FLT_EPSILON;
    size_t sizes[][2] = {{10, 10}, {100, 100}, {100, 12}, {12, 100}, {50, 30}, {30, 50}};
    for (size_t t = 0; t < sizeof(sizes) / sizeof(sizes[0]); t++) {
        size_t m = sizes[t][0], n = sizes[t][1];
        Mat *A = mat_mat(m, n);
        Mat *P = mat_mat(n, m);
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++) {
                double x = (double)(i * n + j);
                MAT_SET(A, i, j, sin(x * x));
            }
        mat_pinv(P, A);
        // The 100x100 matrix has a condition number of 3000
        CHECK(apa_error(A, P) < (m == n ? 40 * n : 4 * (m + n)) * eps);
        mat_free_mat(A);
        mat_free_mat(P);
    }
    TEST_END();
}

// Issue #25: the scale of A must not matter. A has rank 2.
void test_pinv_scaled(void) {
    TEST_BEGIN("mat_pinv small and large entries");
    mat_elem_t eps = sizeof(mat_elem_t) == sizeof(double) ? DBL_EPSILON : FLT_EPSILON;
    double scales[] = {1, 0.01, 1e-5, 1e10, 1e-30, 1e30};
    size_t sizes[][2] = {{4, 4}, {30, 5}, {5, 30}, {20, 20}, {40, 25}, {25, 40}};
    for (size_t t = 0; t < sizeof(sizes) / sizeof(sizes[0]); t++) {
        size_t m = sizes[t][0], n = sizes[t][1];
        mat_elem_t tol = 40 * (m > n ? m : n) * eps;
        Mat *A = mat_mat(m, n);
        Mat *P = mat_mat(n, m);
        for (size_t s = 0; s < sizeof(scales) / sizeof(scales[0]); s++) {
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < n; j++) MAT_SET(A, i, j, (i + j) * scales[s]);
            mat_pinv(P, A);
            // Only the pseudoinverse meets all four of these
            CHECK(apa_error(A, P) < tol);
            CHECK(apa_error(P, A) < tol);
            CHECK(is_product_symmetric(A, P, tol));
            CHECK(is_product_symmetric(P, A, tol));
        }
        mat_free_mat(A);
        mat_free_mat(P);
    }
    TEST_END();
}

int main(void) {
    printf("mat_pinv:\n");

    test_pinv_known();
    test_pinv_zero();
    test_pinv_working_precision();
    test_pinv_scaled();

    TEST_SUMMARY();
}
