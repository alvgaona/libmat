#define MAT_IMPLEMENTATION
#include "mat.h"
#include <float.h>
#include <stdlib.h>
#include <string.h>
#include "test.h"

// The eigenvalues have to scale with the matrix and the eigenvectors must not change,
// at every scale that the entries fit in.

#ifdef MAT_DOUBLE_PRECISION
#define HUGE_SCALE (DBL_MAX / 16)
#define SMALLEST (DBL_MIN * DBL_EPSILON) // smallest subnormal number
#define TINY_COLUMN 2.5e-162             // its square is subnormal
#define TOL 1e-8
#else
#define HUGE_SCALE (FLT_MAX / 16)
#define SMALLEST (FLT_MIN * FLT_EPSILON)
#define TINY_COLUMN 2.5e-23f
#define TOL 1e-5
#endif

static mat_elem_t uniform(void) { return 2 * ((mat_elem_t)rand() / (mat_elem_t)RAND_MAX) - 1; }

static int compare(const void *a, const void *b) {
    mat_elem_t x = *(const mat_elem_t *)a, y = *(const mat_elem_t *)b;
    return (x > y) - (x < y);
}

// The errors below are sums, so a NaN anywhere makes them NaN and fails the check.

// Error of the sorted eigenvalues divided by scale. Sorts eig.
static double eigval_error(Vec *eig, const double *expected, mat_elem_t scale) {
    double error = 0;
    qsort(eig->data, eig->rows, sizeof(mat_elem_t), compare);
    for (size_t i = 0; i < eig->rows; i++) {
        error += fabs((double)(eig->data[i] / scale) - expected[i]);
    }
    return error;
}

// Error of A*v = w*v relative to scale, and of |v| = 1. Only for real eigenvalues.
static double eigvec_error(const Mat *A, const Mat *V, const Vec *eig, mat_elem_t scale) {
    size_t n = A->rows;
    double error = 0;
    for (size_t j = 0; j < n; j++) {
        double norm_sq = 0;
        for (size_t i = 0; i < n; i++) {
            double r = -(double)(eig->data[j] / scale) * MAT_AT(V, i, j);
            for (size_t k = 0; k < n; k++) {
                r += (double)(MAT_AT(A, i, k) / scale) * MAT_AT(V, k, j);
            }
            error += fabs(r);
            norm_sq += (double)MAT_AT(V, i, j) * MAT_AT(V, i, j);
        }
        error += fabs(norm_sq - 1);
    }
    return error;
}

// Error of V' * V = I
static double orthogonality_error(const Mat *V) {
    double error = 0;
    for (size_t j = 0; j < V->cols; j++) {
        for (size_t k = 0; k < V->cols; k++) {
            double dot = j == k ? -1 : 0;
            for (size_t i = 0; i < V->rows; i++) {
                dot += (double)MAT_AT(V, i, j) * MAT_AT(V, i, k);
            }
            error += fabs(dot);
        }
    }
    return error;
}

// Checks mat_eigvals_sym and mat_eigen_sym on values * scale
static void check_sym(size_t n, const mat_elem_t *values, const double *expected,
                      mat_elem_t scale) {
    Mat *A = mat_from(n, n, values);
    Mat *V = mat_mat(n, n);
    Vec *eig = mat_vec(n);
    mat_scale(A, scale);

    mat_eigvals_sym(eig, A);
    CHECK(eigval_error(eig, expected, scale) < TOL);
    mat_eigen_sym(V, eig, A);
    CHECK(eigvec_error(A, V, eig, scale) < TOL);
    CHECK(orthogonality_error(V) < TOL);
    CHECK(eigval_error(eig, expected, scale) < TOL);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
}

// Checks mat_eigvals and mat_eigen on values * scale
static void check_general(size_t n, const mat_elem_t *values, const double *expected,
                          mat_elem_t scale) {
    Mat *A = mat_from(n, n, values);
    Mat *V = mat_mat(n, n);
    Vec *eig = mat_vec(n);
    mat_scale(A, scale);

    mat_eigvals(eig, A);
    CHECK(eigval_error(eig, expected, scale) < TOL);
    mat_eigen(V, eig, A);
    CHECK(eigvec_error(A, V, eig, scale) < TOL);
    CHECK(eigval_error(eig, expected, scale) < TOL);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
}

static void test_scales(void) {
    const mat_elem_t scales[] = {1, 1e-5f, 1e-7f, 1e-20f, 1000, 1e10f, 1e15f, 1e20f,
                                 HUGE_SCALE, SMALLEST * 65536};
    const mat_elem_t sym3[] = {3, 1, 1, 1, 3, 1, 1, 1, 3};
    const mat_elem_t gen3[] = {4, 1, 2, 1, 3, 0, 2, 1, 1};
    const mat_elem_t sym2[] = {2, 1, 1, 2};
    const mat_elem_t gen2[] = {4, 2, 1, 3};
    const double sym3_eig[] = {2, 2, 5};
    const double gen3_eig[] = {0.07457708222229216, 2.448070569768737, 5.477352348008969};
    const double sym2_eig[] = {1, 3};
    const double gen2_eig[] = {2, 5};
    size_t count = sizeof(scales) / sizeof(scales[0]);

    TEST_BEGIN("symmetric 3x3 at every scale");
    for (size_t i = 0; i < count - 1; i++) check_sym(3, sym3, sym3_eig, scales[i]);
    TEST_END();
    TEST_BEGIN("general 3x3 at every scale");
    for (size_t i = 0; i < count - 1; i++) check_general(3, gen3, gen3_eig, scales[i]);
    TEST_END();
    TEST_BEGIN("symmetric 2x2 at every scale");
    for (size_t i = 0; i < count; i++) check_sym(2, sym2, sym2_eig, scales[i]);
    for (size_t i = 0; i < count; i++) check_general(2, sym2, sym2_eig, scales[i]);
    TEST_END();
    TEST_BEGIN("general 2x2 at every scale");
    for (size_t i = 0; i < count; i++) check_general(2, gen2, gen2_eig, scales[i]);
    TEST_END();
    TEST_BEGIN("3x3 with subnormal entries");
    // The last scale rounds eigenvalues to multiples of 1/65536, so allow for that
    check_sym(3, sym3, sym3_eig, scales[count - 1]);
    {
        Mat *A = mat_from(3, 3, gen3);
        Vec *eig = mat_vec(3);
        mat_scale(A, scales[count - 1]);
        mat_eigvals(eig, A);
        CHECK(eigval_error(eig, gen3_eig, scales[count - 1]) < 1e-4);
        mat_free_mat(A);
        mat_free_mat(eig);
    }
    TEST_END();
}

// Issue 49 gives these eigenvectors
static void test_2x2_vectors(void) {
    TEST_BEGIN("eigenvectors of 1e-7 * [2 1; 1 2]");
    Mat *A = mat_from(2, 2, (mat_elem_t[]){2e-7f, 1e-7f, 1e-7f, 2e-7f});
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen(V, eig, A); // larger eigenvalue first
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 0) * MAT_AT(V, 1, 0), 0.5f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 1) * MAT_AT(V, 1, 1), -0.5f, 1e-6f);
    mat_eigen_sym(V, eig, A); // smaller eigenvalue first
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 0) * MAT_AT(V, 1, 0), -0.5f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 1) * MAT_AT(V, 1, 1), 0.5f, 1e-6f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

static void test_zero(void) {
    TEST_BEGIN("zero matrices");
    const mat_elem_t values[25] = {0};
    const double expected[5] = {0};
    for (size_t n = 1; n <= 5; n++) {
        check_sym(n, values, expected, 1);
        check_general(n, values, expected, 1);
    }
    TEST_END();
}

static void test_zero_rows(void) {
    TEST_BEGIN("symmetric with two zero rows");
    // The QR iteration has to skip the zero block to reach the other one
    const mat_elem_t values[] = {
        2, 1, 0, 0, 0,
        1, 2, 1, 0, 0,
        0, 1, 2, 0, 0,
        0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
    };
    const double expected[] = {0, 0, 0.5857864376269049, 2, 3.414213562373095};
    check_sym(5, values, expected, 1);
    check_sym(5, values, expected, 1e-7f);
    TEST_END();
}

static void test_tiny_entries(void) {
    TEST_BEGIN("entries far below rounding error");
    // Wrong if a reduction divides by the norm of a column whose squares underflow
    const mat_elem_t t = TINY_COLUMN;
    const mat_elem_t column[] = {1, t, t, t, 2, 1, t, 1, 5};
    const double column_eig[] = {1, 1.6972243622680054, 5.302775637731995};
    check_sym(3, column, column_eig, 1);
    check_general(3, column, column_eig, 1);

    // Must not divide by zero when the off-diagonal entries of a 2x2 matrix vanish
    const mat_elem_t off[] = {1e-10f, 1e-30f, SMALLEST};
    const double same[] = {1, 1}, different[] = {1, 2};
    for (size_t i = 0; i < 3; i++) {
        mat_elem_t e = off[i];
        check_sym(2, (mat_elem_t[]){1, e, e, 1}, same, 1);
        check_sym(2, (mat_elem_t[]){2, e, e, 1}, different, 1);
        check_general(2, (mat_elem_t[]){1, e, e, 1}, same, 1);
        check_general(2, (mat_elem_t[]){2, e, e, 1}, different, 1);
        check_general(2, (mat_elem_t[]){1, 0, e, 2}, different, 1);
        check_general(2, (mat_elem_t[]){1, 1, e, 2}, different, 1);
    }
    TEST_END();
}

static void test_repeated(void) {
    TEST_BEGIN("eigenvectors of a repeated eigenvalue differ");
    // Scaling to large entries leaves nothing of the smallest divisor in the back
    // substitution, and both eigenvectors for 0 come out the same
    const mat_elem_t scales[] = {1, 1e-7f, 1000, 1e10f};
    for (size_t t = 0; t < 4; t++) {
        Mat *A = mat_mat(3, 3), *V = mat_mat(3, 3);
        Vec *eig = mat_vec(3);
        mat_fill(A, scales[t]);
        mat_eigen(V, eig, A);
        CHECK(eigvec_error(A, V, eig, scales[t]) < TOL);
        for (size_t j = 0; j < 3; j++) {
            double dot = 0;
            for (size_t i = 0; i < 3; i++) dot += (double)MAT_AT(V, i, j) * MAT_AT(V, i, (j + 1) % 3);
            CHECK(fabs(dot) < 0.9);
        }
        mat_free_mat(A);
        mat_free_mat(V);
        mat_free_mat(eig);
    }
    TEST_END();
}

// Whether both functions return the same bits for A * 4^k as for A, apart from the scale
static int scales_exactly(const Mat *A, int k, int symmetric) {
    size_t n = A->rows;
    mat_elem_t scale = (mat_elem_t)ldexp(1, 2 * k);
    Mat *B = mat_rscale(A, scale);
    Mat *V = mat_mat(n, n), *W = mat_mat(n, n);
    Vec *a = mat_vec(n), *b = mat_vec(n), *c = mat_vec(n), *d = mat_vec(n);

    if (symmetric) {
        mat_eigen_sym(V, a, A);
        mat_eigen_sym(W, b, B);
        mat_eigvals_sym(c, A);
        mat_eigvals_sym(d, B);
    } else {
        mat_eigen(V, a, A);
        mat_eigen(W, b, B);
        mat_eigvals(c, A);
        mat_eigvals(d, B);
    }
    int same = 1;
    for (size_t i = 0; i < n * n; i++) same &= V->data[i] == W->data[i];
    for (size_t i = 0; i < n; i++) {
        same &= a->data[i] * scale == b->data[i] && c->data[i] * scale == d->data[i];
    }

    mat_free_mat(B);
    mat_free_mat(V);
    mat_free_mat(W);
    mat_free_mat(a);
    mat_free_mat(b);
    mat_free_mat(c);
    mat_free_mat(d);
    return same;
}

// Also covers complex pairs. test_mat_eigvals.c checks the results themselves.
static void test_random(void) {
    TEST_BEGIN("random matrices scale exactly");
    const size_t sizes[] = {2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 65};
    const int powers[] = {-20, -8, 5, 20};
    for (size_t t = 0; t < sizeof(sizes) / sizeof(sizes[0]); t++) {
        size_t n = sizes[t];
        Mat *A = mat_mat(n, n);
        for (size_t i = 0; i < n * n; i++) A->data[i] = uniform();
        for (size_t p = 0; p < 4; p++) CHECK(scales_exactly(A, powers[p], 0));
        for (size_t j = 0; j < n; j++) {
            for (size_t i = 0; i < j; i++) MAT_SET(A, i, j, MAT_AT(A, j, i));
        }
        for (size_t p = 0; p < 4; p++) CHECK(scales_exactly(A, powers[p], 1));
        mat_free_mat(A);
    }
    TEST_END();
}

static void test_blocked(void) {
    TEST_BEGIN("blocked tridiagonal reduction scales exactly");
    size_t n = MAT_TRIDIAG_BLOCK_THRESHOLD + 1;
    Mat *A = mat_mat(n, n);
    Vec *a = mat_vec(n), *b = mat_vec(n);
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i <= j; i++) {
            MAT_SET(A, i, j, uniform());
            MAT_SET(A, j, i, MAT_AT(A, i, j));
        }
    }
    mat_eigvals_sym(a, A);
    mat_scale(A, (mat_elem_t)ldexp(1, -40));
    mat_eigvals_sym(b, A);
    mat_scale(b, (mat_elem_t)ldexp(1, 40));

    int same = 1;
    for (size_t i = 0; i < n; i++) same &= a->data[i] == b->data[i];
    CHECK(same);

    mat_free_mat(A);
    mat_free_mat(a);
    mat_free_mat(b);
    TEST_END();
}

// The small entries of a graded matrix are far below 1 after scaling, so the general QR
// iteration must not skip them with a fixed tolerance. The symmetric iteration is the
// reference.
static void test_general_matches_symmetric(const char *name, int low_rank) {
    TEST_BEGIN(name);
    for (size_t t = 0; t < 114; t++) {
        size_t n = 2 + t % 19;
        Mat *A = mat_mat(n, n);
        mat_elem_t X[3][20];
        for (size_t c = 0; c < 3; c++) {
            for (size_t i = 0; i < n; i++) X[c][i] = uniform();
        }
        for (size_t j = 0; j < n; j++) {
            for (size_t i = 0; i <= j; i++) {
                mat_elem_t x = low_rank
                    ? X[0][i] * X[0][j] - X[1][i] * X[1][j] + X[2][i] * X[2][j]
                    : uniform() * (mat_elem_t)pow(10, -4.0 * (double)(i + j) / (double)n);
                MAT_SET(A, i, j, 1000 * x);
                MAT_SET(A, j, i, 1000 * x);
            }
        }

        Vec *eig = mat_vec(n), *sym = mat_vec(n);
        double expected[20];
        mat_eigvals_sym(sym, A);
        qsort(sym->data, n, sizeof(mat_elem_t), compare);
        for (size_t i = 0; i < n; i++) expected[i] = sym->data[i] / 1000;
        mat_eigvals(eig, A);
        CHECK(eigval_error(eig, expected, 1000) < 10 * TOL);

        mat_free_mat(A);
        mat_free_mat(eig);
        mat_free_mat(sym);
    }
    TEST_END();
}

int main(void) {
    srand(49);
    printf("Scaling of mat_eigvals, mat_eigen, mat_eigvals_sym and mat_eigen_sym:\n");

    test_scales();
    test_2x2_vectors();
    test_zero();
    test_zero_rows();
    test_tiny_entries();
    test_repeated();
    test_random();
    test_blocked();
    test_general_matches_symmetric("graded matrices", 0);
    test_general_matches_symmetric("low-rank matrices", 1);

    TEST_SUMMARY();
}
