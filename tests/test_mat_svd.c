#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <float.h>

// Check if U^T * U = I (U is orthogonal)
static int is_orthogonal_tol(const Mat *U, mat_elem_t tol) {
    Mat *Ut = mat_rt(U);
    Mat *UtU = mat_rmul(Ut, U);
    Mat *I = mat_reye(U->rows);
    int result = mat_equals_tol(UtU, I, tol);
    mat_free_mat(Ut);
    mat_free_mat(UtU);
    mat_free_mat(I);
    return result;
}

static int is_orthogonal(const Mat *U) {
    return is_orthogonal_tol(U, 1e-5f);
}

// Check if Vt * Vt^T = I (rows of Vt are orthonormal)
static int is_orthogonal_rows_tol(const Mat *Vt, mat_elem_t tol) {
    Mat *VtT = mat_rt(Vt);
    Mat *VtVtT = mat_rmul(Vt, VtT);
    Mat *I = mat_reye(Vt->rows);
    int result = mat_equals_tol(VtVtT, I, tol);
    mat_free_mat(VtT);
    mat_free_mat(VtVtT);
    mat_free_mat(I);
    return result;
}

static int is_orthogonal_rows(const Mat *Vt) {
    return is_orthogonal_rows_tol(Vt, 1e-5f);
}

// Check A = U * diag(S) * Vt
static int check_reconstruction(const Mat *A, const Mat *U, const Vec *S, const Mat *Vt, mat_elem_t tol) {
    size_t m = A->rows;
    size_t n = A->cols;
    size_t k = S->rows;

    // Build Sigma (m x n) with S on diagonal
    Mat *Sigma = mat_zeros(m, n);
    for (size_t i = 0; i < k; i++) {
        mat_set_at(Sigma, i, i, S->data[i]);
    }

    // Compute U * Sigma
    Mat *US = mat_rmul(U, Sigma);

    // Compute (U * Sigma) * Vt
    Mat *USVt = mat_rmul(US, Vt);

    int result = mat_equals_tol(A, USVt, tol);

    mat_free_mat(Sigma);
    mat_free_mat(US);
    mat_free_mat(USVt);
    return result;
}

// Check singular values are non-negative and descending
static int check_singular_values(const Vec *S) {
    for (size_t i = 0; i < S->rows; i++) {
        if (S->data[i] < -MAT_DEFAULT_EPSILON) {
            printf("  S[%zu] = %f is negative\n", i, S->data[i]);
            return 0;
        }
    }
    for (size_t i = 0; i < S->rows - 1; i++) {
        if (S->data[i] < S->data[i + 1] - MAT_DEFAULT_EPSILON) {
            printf("  S[%zu] = %f < S[%zu] = %f (not descending)\n",
                   i, S->data[i], i + 1, S->data[i + 1]);
            return 0;
        }
    }
    return 1;
}

void test_svd_2x2_diagonal(void) {
    TEST_BEGIN("mat_svd 2x2 diagonal");
    // Diagonal matrix: SVD should return same diagonal as singular values
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        3, 0,
        0, 2
    });
    Mat *U = mat_mat(2, 2);
    Vec *S = mat_vec(2);
    Mat *Vt = mat_mat(2, 2);

    mat_svd(A, U, S, Vt);

    // Singular values should be 3, 2 (descending)
    CHECK_FLOAT_EQ_TOL(S->data[0], 3.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(S->data[1], 2.0f, 1e-5f);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_2x2_general(void) {
    TEST_BEGIN("mat_svd 2x2 general");
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        3, 2,
        2, 3
    });
    Mat *U = mat_mat(2, 2);
    Vec *S = mat_vec(2);
    Mat *Vt = mat_mat(2, 2);

    mat_svd(A, U, S, Vt);

    // For symmetric [3,2;2,3], eigenvalues are 5 and 1, so singular values are 5, 1
    CHECK_FLOAT_EQ_TOL(S->data[0], 5.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(S->data[1], 1.0f, 1e-5f);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_3x3(void) {
    TEST_BEGIN("mat_svd 3x3");
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        1, 2, 3,
        4, 5, 6,
        7, 8, 9
    });
    Mat *U = mat_mat(3, 3);
    Vec *S = mat_vec(3);
    Mat *Vt = mat_mat(3, 3);

    mat_svd(A, U, S, Vt);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_singular_values(S));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-4f));

    // This matrix is rank 2, so third singular value should be ~0
    CHECK(S->data[2] < 1e-5f);

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_4x3(void) {
    TEST_BEGIN("mat_svd 4x3 (tall)");
    Mat *A = mat_from(4, 3, (mat_elem_t[]){
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12
    });
    Mat *U = mat_mat(4, 4);
    Vec *S = mat_vec(3);  // min(4, 3) = 3
    Mat *Vt = mat_mat(3, 3);

    mat_svd(A, U, S, Vt);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_singular_values(S));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_3x4(void) {
    TEST_BEGIN("mat_svd 3x4 (wide)");
    Mat *A = mat_from(3, 4, (mat_elem_t[]){
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12
    });
    Mat *U = mat_mat(3, 3);
    Vec *S = mat_vec(3);  // min(3, 4) = 3
    Mat *Vt = mat_mat(4, 4);

    mat_svd(A, U, S, Vt);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_singular_values(S));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_identity(void) {
    TEST_BEGIN("mat_svd identity");
    Mat *A = mat_reye(4);
    Mat *U = mat_mat(4, 4);
    Vec *S = mat_vec(4);
    Mat *Vt = mat_mat(4, 4);

    mat_svd(A, U, S, Vt);

    // All singular values should be 1
    for (size_t i = 0; i < 4; i++) {
        CHECK_FLOAT_EQ_TOL(S->data[i], 1.0f, 1e-5f);
    }

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-5f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_random_10x10(void) {
    TEST_BEGIN("mat_svd 10x10 random");
    size_t n = 10;
    Mat *A = mat_mat(n, n);
    srand(42);
    for (size_t i = 0; i < n * n; i++) {
        A->data[i] = (mat_elem_t)rand() / RAND_MAX * 2 - 1;
    }
    Mat *U = mat_mat(n, n);
    Vec *S = mat_vec(n);
    Mat *Vt = mat_mat(n, n);

    mat_svd(A, U, S, Vt);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_singular_values(S));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_random_50x30(void) {
    TEST_BEGIN("mat_svd 50x30 random (tall)");
    size_t m = 50, n = 30;
    Mat *A = mat_mat(m, n);
    srand(123);
    for (size_t i = 0; i < m * n; i++) {
        A->data[i] = (mat_elem_t)rand() / RAND_MAX * 2 - 1;
    }
    Mat *U = mat_mat(m, m);
    Vec *S = mat_vec(n);  // min(50, 30) = 30
    Mat *Vt = mat_mat(n, n);

    mat_svd(A, U, S, Vt);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_singular_values(S));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_random_30x50(void) {
    TEST_BEGIN("mat_svd 30x50 random (wide)");
    size_t m = 30, n = 50;
    Mat *A = mat_mat(m, n);
    srand(456);
    for (size_t i = 0; i < m * n; i++) {
        A->data[i] = (mat_elem_t)rand() / RAND_MAX * 2 - 1;
    }
    Mat *U = mat_mat(m, m);
    Vec *S = mat_vec(m);  // min(30, 50) = 30
    Mat *Vt = mat_mat(n, n);

    mat_svd(A, U, S, Vt);

    CHECK(is_orthogonal(U));
    CHECK(is_orthogonal_rows(Vt));
    CHECK(check_singular_values(S));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-4f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

void test_svd_random_100x100(void) {
    TEST_BEGIN("mat_svd 100x100 random");
    size_t n = 100;
    Mat *A = mat_mat(n, n);
    srand(789);
    for (size_t i = 0; i < n * n; i++) {
        A->data[i] = (mat_elem_t)rand() / RAND_MAX * 2 - 1;
    }
    Mat *U = mat_mat(n, n);
    Vec *S = mat_vec(n);
    Mat *Vt = mat_mat(n, n);

    mat_svd(A, U, S, Vt);

    CHECK(is_orthogonal_tol(U, 1e-4f));  // Larger tolerance for 100x100
    CHECK(is_orthogonal_rows_tol(Vt, 1e-4f));
    CHECK(check_singular_values(S));
    CHECK(check_reconstruction(A, U, S, Vt, 1e-3f));

    mat_free_mat(A);
    mat_free_mat(U);
    mat_free_mat(S);
    mat_free_mat(Vt);
    TEST_END();
}

// Check the SVD of A to working precision, at any scale
static int check_svd(const Mat *A, Vec *S) {
    size_t m = A->rows, n = A->cols;
    mat_elem_t eps = sizeof(mat_elem_t) == sizeof(double) ? DBL_EPSILON : FLT_EPSILON;
    mat_elem_t tol = 4 * (m > n ? m : n) * eps;
    Mat *U = mat_mat(m, m);
    Mat *Vt = mat_mat(n, n);

    mat_svd(A, U, S, Vt);

    int ok = is_orthogonal_tol(U, tol) && is_orthogonal_rows_tol(Vt, tol);
    for (size_t i = 0; i < S->rows; i++)
        ok = ok && S->data[i] >= 0 && (i == 0 || S->data[i] <= S->data[i - 1]);

    // Compare A / S[0] with U * (S / S[0]) * Vt, which can't overflow
    mat_elem_t scale = S->data[0] == 0 ? 1 : S->data[0];
    Mat *B = mat_mat(m, n);
    Vec *T = mat_vec(S->rows);
    for (size_t i = 0; i < m * n; i++) B->data[i] = A->data[i] / scale;
    for (size_t i = 0; i < S->rows; i++) T->data[i] = S->data[i] / scale;
    ok = ok && check_reconstruction(B, U, T, Vt, tol);

    if (!ok) printf("  wrong SVD for %dx%d, S[0] = %g\n", (int)m, (int)n, (double)S->data[0]);
    mat_free_mat(U);
    mat_free_mat(Vt);
    mat_free_mat(B);
    mat_free_mat(T);
    return ok;
}

// Both sides of the switch from Jacobi to bidiagonalization at 20 columns
static const size_t shapes[][2] = {{4, 4}, {19, 19}, {30, 5}, {5, 30},
                                   {20, 20}, {40, 25}, {25, 40}};
#define NUM_SHAPES (sizeof(shapes) / sizeof(shapes[0]))

void test_svd_zero_matrix(void) {
    TEST_BEGIN("mat_svd zero matrix");
    for (size_t t = 0; t < NUM_SHAPES; t++) {
        size_t m = shapes[t][0], n = shapes[t][1];
        Mat *A = mat_zeros(m, n);
        Vec *S = mat_vec(m < n ? m : n);
        CHECK(check_svd(A, S));
        CHECK(S->data[0] == 0);
        mat_free_mat(A);
        mat_free_mat(S);
    }
    TEST_END();
}

// Issue #47: these were only accurate to about 1e-9 in double precision
void test_svd_working_precision(void) {
    TEST_BEGIN("mat_svd working precision");
    size_t sizes[][2] = {{10, 10}, {100, 100}, {100, 12}, {12, 100}, {50, 30}, {30, 50}};
    for (size_t t = 0; t < sizeof(sizes) / sizeof(sizes[0]); t++) {
        size_t m = sizes[t][0], n = sizes[t][1];
        Mat *A = mat_mat(m, n);
        Vec *S = mat_vec(m < n ? m : n);
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++) {
                double x = (double)(i * n + j);
                MAT_SET(A, i, j, sin(x * x));
            }
        CHECK(check_svd(A, S));
        mat_free_mat(A);
        mat_free_mat(S);
    }
    TEST_END();
}

// Issue #25: small singular values were wrong when they are far apart
void test_svd_known_values(void) {
    TEST_BEGIN("mat_svd singular values from 1 to 1e-6");
    for (size_t n = 15; n <= 30; n += 15) {
        mat_elem_t eps = sizeof(mat_elem_t) == sizeof(double) ? DBL_EPSILON : FLT_EPSILON;
        Mat *A = mat_mat(n, n);
        Vec *S = mat_vec(n);
        // A = H * D * G, where H and G are reflections along (1, ..., 1) and
        // (1, ..., n), so its singular values are the entries of D
        double gg = n * (n + 1) * (2 * n + 1) / 6.0;
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double sum = 0;
                for (size_t k = 0; k < n; k++) {
                    double h = (i == k) - 2.0 / n;
                    double g = (k == j) - 2.0 * (k + 1) * (j + 1) / gg;
                    sum += h * pow(10, -6.0 * k / (n - 1)) * g;
                }
                MAT_SET(A, i, j, sum);
            }
        CHECK(check_svd(A, S));
        for (size_t k = 0; k < n; k++)
            CHECK_FLOAT_EQ_TOL(S->data[k], (mat_elem_t)pow(10, -6.0 * k / (n - 1)), 4 * n * eps);
        mat_free_mat(A);
        mat_free_mat(S);
    }
    TEST_END();
}

// Rows or columns that shrink to 1e-12 give singular values down to roundoff
void test_svd_graded(void) {
    TEST_BEGIN("mat_svd graded rows and columns");
    for (size_t n = 15; n <= 30; n += 15) {
        Mat *A = mat_mat(n, n);
        Mat *At = mat_mat(n, n);
        Vec *S = mat_vec(n);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double x = (double)(i * n + j);
                MAT_SET(A, i, j, sin(x * x) * pow(10, -12.0 * i / (n - 1)));
            }
        mat_t(At, A);
        CHECK(check_svd(A, S));
        CHECK(check_svd(At, S));
        mat_free_mat(A);
        mat_free_mat(At);
        mat_free_mat(S);
    }
    TEST_END();
}

// Two equal columns far below roundoff must not both end up in U
void test_svd_tiny_equal_columns(void) {
    TEST_BEGIN("mat_svd tiny equal columns");
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        1, 0, 0,
        0, 1e-20f, 1e-20f,
        0, 0, 0
    });
    Vec *S = mat_vec(3);
    CHECK(check_svd(A, S));
    mat_free_mat(A);
    mat_free_mat(S);
    TEST_END();
}

// Issue #25: the scale of A must not matter. A has rank 2.
void test_svd_scaled(void) {
    TEST_BEGIN("mat_svd small and large entries");
    double scales[] = {1, 0.01, 1e-5, 1e10, 1e-30, 1e30};
    for (size_t t = 0; t < NUM_SHAPES; t++) {
        size_t m = shapes[t][0], n = shapes[t][1];
        Mat *A = mat_mat(m, n);
        Vec *S = mat_vec(m < n ? m : n);
        for (size_t k = 0; k < sizeof(scales) / sizeof(scales[0]); k++) {
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < n; j++) MAT_SET(A, i, j, (i + j) * scales[k]);
            CHECK(check_svd(A, S));
        }
        mat_free_mat(A);
        mat_free_mat(S);
    }
    TEST_END();
}

// Issue #24: a zero on the diagonal of the bidiagonal matrix gave a wrong
// result, or an endless loop if it was the last one
void test_svd_zero_on_diagonal(void) {
    TEST_BEGIN("mat_svd zeros on the diagonal");
    size_t sizes[][2] = {{20, 20}, {30, 25}, {25, 30}};
    for (size_t t = 0; t < 3; t++) {
        size_t m = sizes[t][0], n = sizes[t][1], k = m < n ? m : n;
        Mat *A = mat_mat(m, n);
        Vec *S = mat_vec(k);
        // One zero in each position, then one in every third
        for (size_t zero = 0; zero <= k; zero++) {
            for (size_t i = 0; i < m; i++)
                for (size_t j = 0; j < n; j++)
                    MAT_SET(A, i, j, i == j ? 2 * (zero < k ? i != zero : i % 3 != 0) : j == i + 1);
            CHECK(check_svd(A, S));
        }
        mat_free_mat(A);
        mat_free_mat(S);
    }
    TEST_END();
}

int main(void) {
    printf("mat_svd:\n");

    test_svd_2x2_diagonal();
    test_svd_2x2_general();
    test_svd_3x3();
    test_svd_4x3();
    test_svd_3x4();
    test_svd_identity();
    test_svd_random_10x10();
    test_svd_random_50x30();
    test_svd_random_30x50();
    test_svd_random_100x100();
    test_svd_zero_matrix();
    test_svd_working_precision();
    test_svd_known_values();
    test_svd_graded();
    test_svd_tiny_equal_columns();
    test_svd_scaled();
    test_svd_zero_on_diagonal();

    TEST_SUMMARY();
}
