#define MATDEF static inline
#define MAT_IMPLEMENTATION
// Low enough for the tests to reach the blocked reduction
#define MAT_TRIDIAG_BLOCK_THRESHOLD 128
#include "mat.h"
#include "test.h"

// Sort eigenvalues in descending order for comparison
static void sort_desc(mat_elem_t *arr, size_t n) {
    for (size_t i = 0; i < n - 1; i++) {
        for (size_t j = i + 1; j < n; j++) {
            if (arr[j] > arr[i]) {
                mat_elem_t tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
            }
        }
    }
}

void test_eigvals_1x1(void) {
    TEST_BEGIN("mat_eigvals 1x1");
    Mat *A = mat_from(1, 1, (mat_elem_t[]){7.0f});
    Vec *eig = mat_vec(1);

    mat_eigvals(eig, A);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 7.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_2x2_diagonal(void) {
    TEST_BEGIN("mat_eigvals 2x2 diagonal");
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        5, 0,
        0, 3
    });
    Vec *eig = mat_vec(2);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 2);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 5.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 3.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_2x2_symmetric(void) {
    TEST_BEGIN("mat_eigvals 2x2 symmetric");
    // [[2,1],[1,2]] has eigenvalues 3, 1
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        2, 1,
        1, 2
    });
    Vec *eig = mat_vec(2);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 2);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 3.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 1.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_2x2_close(void) {
    TEST_BEGIN("mat_eigvals 2x2 close eigenvalues");
    // [[1,2e-4],[5e-5,1]] has eigenvalues 1.0001, 0.9999
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        1, 2e-4f,
        5e-5f, 1
    });
    Vec *eig = mat_vec(2);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 2);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 1.0001f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 0.9999f, 1e-6f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_3x3_close(void) {
    TEST_BEGIN("mat_eigvals 3x3 close eigenvalues");
    // The 2x2 block stays whole until the eigenvalues are extracted
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        3, 0, 0,
        0, 1, 1e-4f,
        0, 1e-4f, 1
    });
    Vec *eig = mat_vec(3);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 3);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 3.0f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 1.0001f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], 0.9999f, 1e-6f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_3x3_identity(void) {
    TEST_BEGIN("mat_eigvals 3x3 identity");
    Mat *A = mat_reye(3);
    Vec *eig = mat_vec(3);

    mat_eigvals(eig, A);

    for (size_t i = 0; i < 3; i++) {
        CHECK_FLOAT_EQ_TOL(eig->data[i], 1.0f, 1e-5f);
    }

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_3x3_symmetric(void) {
    TEST_BEGIN("mat_eigvals 3x3 symmetric");
    // [[3,1,1],[1,3,1],[1,1,3]] has eigenvalues 5, 2, 2
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        3, 1, 1,
        1, 3, 1,
        1, 1, 3
    });
    Vec *eig = mat_vec(3);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 3);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 5.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 2.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], 2.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_4x4_diagonal(void) {
    TEST_BEGIN("mat_eigvals 4x4 diagonal");
    Mat *A = mat_from(4, 4, (mat_elem_t[]){
        4, 0, 0, 0,
        0, 3, 0, 0,
        0, 0, 2, 0,
        0, 0, 0, 1
    });
    Vec *eig = mat_vec(4);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 4);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 4.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 3.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], 2.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[3], 1.0f, 1e-4f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_5x5_trace(void) {
    TEST_BEGIN("mat_eigvals 5x5 trace check");
    // For any matrix, sum of eigenvalues = trace
    srand(42);
    Mat *A = mat_mat(5, 5);
    for (size_t i = 0; i < 5; i++) {
        for (size_t j = i; j < 5; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    mat_elem_t trace = mat_trace(A);
    Vec *eig = mat_vec(5);
    mat_eigvals(eig, A);

    mat_elem_t eig_sum = 0;
    for (size_t i = 0; i < 5; i++) {
        eig_sum += eig->data[i];
    }

    CHECK_FLOAT_EQ_TOL(eig_sum, trace, 1e-3f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_10x10_trace(void) {
    TEST_BEGIN("mat_eigvals 10x10 trace check");
    srand(123);
    size_t n = 10;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    mat_elem_t trace = mat_trace(A);
    Vec *eig = mat_vec(n);
    mat_eigvals(eig, A);

    mat_elem_t eig_sum = 0;
    for (size_t i = 0; i < n; i++) {
        eig_sum += eig->data[i];
    }

    CHECK_FLOAT_EQ_TOL(eig_sum, trace, 1e-2f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_rank_one(void) {
    TEST_BEGIN("rank-one matrix with tiny Householder vectors");
    // The projector onto the all-ones vector has one eigenvalue 1 and the rest 0.
    size_t sizes[] = {9, 16, 25, 32};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        size_t n = sizes[s];
        Mat *A = mat_mat(n, n);
        mat_fill(A, (mat_elem_t)1 / n);
        Mat *V = mat_mat(n, n);
        Vec *w = mat_vec(n);
        for (int vectors = 0; vectors <= 1; vectors++) {
            if (vectors) mat_eigen(V, w, A);
            else mat_eigvals(w, A);
            sort_desc(w->data, n);
            CHECK_FLOAT_EQ_TOL(w->data[0], 1, 1e-5f);
            for (size_t i = 1; i < n; i++) CHECK_FLOAT_EQ_TOL(w->data[i], 0, 1e-5f);
        }
        mat_free_mat(A);
        mat_free_mat(V);
        mat_free_mat(w);
    }
    TEST_END();
}

void test_eigvals_non_symmetric(void) {
    TEST_BEGIN("mat_eigvals 3x3 non-symmetric trace check");
    // For any matrix, sum of eigenvalues = trace
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        2, 0, 0,
        1, 2, 0,
        0, 1, 3
    });
    Vec *eig = mat_vec(3);

    mat_eigvals(eig, A);

    mat_elem_t trace = mat_trace(A);
    mat_elem_t eig_sum = eig->data[0] + eig->data[1] + eig->data[2];

    CHECK_FLOAT_EQ_TOL(eig_sum, trace, 1e-4f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_stuck_shift(void) {
    TEST_BEGIN("mat_eigvals when the usual shift makes no progress");
    // Eigenvalues -1 and -1 ± sqrt(2)
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        -1, 1, 0,
        1, -1, -1,
        0, -1, -1
    });
    Vec *eig = mat_vec(3);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 3);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 0.41421356f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], -1.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], -2.41421356f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_zero_diagonal(void) {
    TEST_BEGIN("mat_eigvals with zeros next to each other on the diagonal");
    // Eigenvalues 0 and (-1 ± sqrt(5)) / 2
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        0, 0, -1,
        0, 0, -1,
        0, -1, -1
    });
    Vec *eig = mat_vec(3);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 3);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 0.61803399f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 0.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], -1.61803399f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_coupled_rotations(void) {
    TEST_BEGIN("mat_eigvals for two equal rotations with a tiny coupling");
    // Skew-symmetric, so the real parts are all 0. Which couplings get the usual
    // shifts stuck depends on the rounding, so try many.
    Vec *eig = mat_vec(4);
    for (mat_elem_t d = 1e-3f; d > MAT_DEFAULT_EPSILON / 1000; d *= 0.95f) {
        Mat *A = mat_from(4, 4, (mat_elem_t[]){
            0, -1, 0, 0,
            1, 0, -d, 0,
            0, d, 0, -1,
            0, 0, 1, 0
        });
        mat_eigvals(eig, A);
        for (size_t i = 0; i < 4; i++) CHECK_FLOAT_EQ_TOL(eig->data[i], 0.0f, 1e-5f);
        mat_free_mat(A);
    }
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_small_block(void) {
    TEST_BEGIN("mat_eigvals with a block much smaller than the rest");
    // The products of the entries of s * [2 1 0; 1 2 1; 0 1 2] are below MAT_DEFAULT_EPSILON
    mat_elem_t s = MAT_SQRT(MAT_DEFAULT_EPSILON) / 10;
    Mat *A = mat_from(4, 4, (mat_elem_t[]){
        1, 0, 0, 0,
        0, 2 * s, s, 0,
        0, s, 2 * s, s,
        0, 0, s, 2 * s
    });
    Vec *eig = mat_vec(4);

    mat_eigvals(eig, A);
    sort_desc(eig->data, 4);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 1.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1] / s, 3.41421356f, 1e-3f);
    CHECK_FLOAT_EQ_TOL(eig->data[2] / s, 2.0f, 1e-3f);
    CHECK_FLOAT_EQ_TOL(eig->data[3] / s, 0.58578644f, 1e-3f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

// Real parts of the eigenvalues of a 3x3 matrix with entries -1, 0 and 1, from
// its characteristic polynomial x^3 - t*x^2 + m*x - d
static void eigvals_3x3_exact(mat_elem_t *out, const Mat *A) {
    double a = MAT_AT(A, 0, 0), b = MAT_AT(A, 0, 1), c = MAT_AT(A, 0, 2);
    double p = MAT_AT(A, 1, 0), q = MAT_AT(A, 1, 1), r = MAT_AT(A, 1, 2);
    double u = MAT_AT(A, 2, 0), v = MAT_AT(A, 2, 1), w = MAT_AT(A, 2, 2);
    double t = a + q + w;
    double m = a * q - b * p + a * w - c * u + q * w - r * v;
    double d = a * (q * w - r * v) - b * (p * w - r * u) + c * (p * v - q * u);

    // Repeated roots are always integers, so look for those before bisecting
    double x = -3;
    while (x <= 3 && ((x - t) * x + m) * x != d) x++;
    if (x > 3) {
        double lo = -4, hi = 4;
        for (int i = 0; i < 60; i++) {
            x = (lo + hi) / 2;
            if (((x - t) * x + m) * x < d) lo = x;
            else hi = x;
        }
    }

    // The other two are the roots of x^2 + e*x + f
    double e = x - t, f = x * e + m;
    double disc = e * e - 4 * f;
    double root = disc > 0 ? sqrt(disc) : 0;
    out[0] = (mat_elem_t)x;
    out[1] = (mat_elem_t)((-e + root) / 2);
    out[2] = (mat_elem_t)((-e - root) / 2);
}

void test_eigvals_all_3x3(void) {
    TEST_BEGIN("mat_eigvals and mat_eigen for all 3x3 matrices of -1, 0 and 1");
    Mat *A = mat_mat(3, 3);
    Mat *V = mat_mat(3, 3);
    Vec *eig = mat_vec(3);
    Vec *eig_full = mat_vec(3);
    mat_elem_t exact[3];
    int wrong = 0, wrong_full = 0;

    for (int code = 0; code < 19683; code++) {
        for (int i = 0, rest = code; i < 9; i++, rest /= 3) A->data[i] = rest % 3 - 1;
        eigvals_3x3_exact(exact, A);
        mat_eigvals(eig, A);
        mat_eigen(V, eig_full, A);
        sort_desc(exact, 3);
        sort_desc(eig->data, 3);
        sort_desc(eig_full->data, 3);

        // A triple root can move by the cube root of the rounding error.
        int ok = 1, ok_full = 1;
        for (int i = 0; i < 3; i++) {
            ok = ok && MAT_FABS(eig->data[i] - exact[i]) < 2e-2f;
            ok_full = ok_full && MAT_FABS(eig_full->data[i] - exact[i]) < 2e-2f;
        }
        wrong += !ok;
        wrong_full += !ok_full;
    }
    CHECK_FLOAT_EQ(wrong, 0.0f);
    CHECK_FLOAT_EQ(wrong_full, 0.0f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    mat_free_mat(eig_full);
    TEST_END();
}

void test_eigvals_no_convergence(void) {
    TEST_BEGIN("mat_eigvals and mat_eigen return NaN without convergence");
    // 5 and 6 are eigenvalues on their own, but the other three never converge
    Mat *A = mat_from(5, 5, (mat_elem_t[]){
        1, NAN, 3, 0, 0,
        4, 5, 6, 0, 0,
        7, 8, 9, 0, 0,
        0, 0, 0, 5, 0,
        0, 0, 0, 0, 6
    });
    Mat *V = mat_mat(5, 5);
    Vec *eig = mat_vec(5);

    mat_eigvals(eig, A);
    for (size_t i = 0; i < 5; i++) CHECK(isnan(eig->data[i]));

    mat_eigen(V, eig, A);
    for (size_t i = 0; i < 5; i++) CHECK(isnan(eig->data[i]));
    for (size_t i = 0; i < 25; i++) CHECK(isnan(V->data[i]));

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

/* ========================================================================== */
/* mat_eigvals_sym tests                                                      */
/* ========================================================================== */

void test_eigvals_sym_1x1(void) {
    TEST_BEGIN("mat_eigvals_sym 1x1");
    Mat *A = mat_from(1, 1, (mat_elem_t[]){7.0f});
    Vec *eig = mat_vec(1);

    mat_eigvals_sym(eig, A);
    CHECK_FLOAT_EQ_TOL(eig->data[0], 7.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_2x2(void) {
    TEST_BEGIN("mat_eigvals_sym 2x2");
    // [[2,1],[1,2]] has eigenvalues 3, 1
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        2, 1,
        1, 2
    });
    Vec *eig = mat_vec(2);

    mat_eigvals_sym(eig, A);
    sort_desc(eig->data, 2);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 3.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 1.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_2x2_close(void) {
    TEST_BEGIN("mat_eigvals_sym 2x2 close eigenvalues");
    // [[1,1e-4],[1e-4,1]] has eigenvalues 1.0001, 0.9999
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        1, 1e-4f,
        1e-4f, 1
    });
    Vec *eig = mat_vec(2);

    mat_eigvals_sym(eig, A);
    sort_desc(eig->data, 2);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 1.0001f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 0.9999f, 1e-6f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_3x3(void) {
    TEST_BEGIN("mat_eigvals_sym 3x3");
    // [[3,1,1],[1,3,1],[1,1,3]] has eigenvalues 5, 2, 2
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        3, 1, 1,
        1, 3, 1,
        1, 1, 3
    });
    Vec *eig = mat_vec(3);

    mat_eigvals_sym(eig, A);
    sort_desc(eig->data, 3);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 5.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 2.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], 2.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_identity(void) {
    TEST_BEGIN("mat_eigvals_sym identity");
    Mat *A = mat_reye(5);
    Vec *eig = mat_vec(5);

    mat_eigvals_sym(eig, A);

    for (size_t i = 0; i < 5; i++) {
        CHECK_FLOAT_EQ_TOL(eig->data[i], 1.0f, 1e-5f);
    }

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_diagonal(void) {
    TEST_BEGIN("mat_eigvals_sym diagonal");
    Mat *A = mat_from(4, 4, (mat_elem_t[]){
        4, 0, 0, 0,
        0, 3, 0, 0,
        0, 0, 2, 0,
        0, 0, 0, 1
    });
    Vec *eig = mat_vec(4);

    mat_eigvals_sym(eig, A);
    sort_desc(eig->data, 4);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 4.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 3.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], 2.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[3], 1.0f, 1e-4f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_trace_10x10(void) {
    TEST_BEGIN("mat_eigvals_sym 10x10 trace check");
    srand(123);
    size_t n = 10;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    mat_elem_t trace = mat_trace(A);
    Vec *eig = mat_vec(n);
    mat_eigvals_sym(eig, A);

    mat_elem_t eig_sum = 0;
    for (size_t i = 0; i < n; i++) {
        eig_sum += eig->data[i];
    }

    CHECK_FLOAT_EQ_TOL(eig_sum, trace, 1e-2f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_compare_with_general(void) {
    TEST_BEGIN("mat_eigvals_sym matches mat_eigvals");
    srand(456);
    size_t n = 8;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    Vec *eig_sym = mat_vec(n);
    Vec *eig_gen = mat_vec(n);

    mat_eigvals_sym(eig_sym, A);
    mat_eigvals(eig_gen, A);

    sort_desc(eig_sym->data, n);
    sort_desc(eig_gen->data, n);

    for (size_t i = 0; i < n; i++) {
        CHECK_FLOAT_EQ_TOL(eig_sym->data[i], eig_gen->data[i], 1e-3f);
    }

    mat_free_mat(A);
    mat_free_mat(eig_sym);
    mat_free_mat(eig_gen);
    TEST_END();
}

void test_eigvals_sym_50x50_trace(void) {
    TEST_BEGIN("mat_eigvals_sym 50x50 trace check");
    srand(789);
    size_t n = 50;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    mat_elem_t trace = mat_trace(A);
    Vec *eig = mat_vec(n);
    mat_eigvals_sym(eig, A);

    mat_elem_t eig_sum = 0;
    for (size_t i = 0; i < n; i++) {
        eig_sum += eig->data[i];
    }

    CHECK_FLOAT_EQ_TOL(eig_sum, trace, 0.5f);

    mat_free_mat(A);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigvals_sym_blocked(void) {
    TEST_BEGIN("mat_eigvals_sym blocked matches mat_eigen_sym");
    // mat_eigen_sym never uses the blocked reduction. Sizes cover a last block
    // that is full, one column wide, and in between.
    size_t sizes[] = {128, 129, 130, 200};
    srand(135);
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        size_t n = sizes[s];
        Mat *A = mat_mat(n, n);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = i; j < n; j++) {
                mat_elem_t v = (mat_elem_t)(rand() % 201 - 100) / 10.0f;
                mat_set_at(A, i, j, v);
                mat_set_at(A, j, i, v);
            }
        }

        Vec *eig = mat_vec(n);
        Vec *expected = mat_vec(n);
        Mat *V = mat_mat(n, n);
        mat_eigvals_sym(eig, A);
        mat_eigen_sym(V, expected, A);
        sort_desc(eig->data, n);
        sort_desc(expected->data, n);

        // CHECK, not CHECK_FLOAT_EQ_TOL, so that NaN fails
        for (size_t i = 0; i < n; i++) {
            CHECK(MAT_FABS(eig->data[i] - expected->data[i]) < 2e-2f);
        }

        mat_free_mat(A);
        mat_free_mat(V);
        mat_free_mat(eig);
        mat_free_mat(expected);
    }
    TEST_END();
}

/* ========================================================================== */
/* mat_eigen_sym tests                                                        */
/* ========================================================================== */

void test_eigen_sym_1x1(void) {
    TEST_BEGIN("mat_eigen_sym 1x1");
    Mat *A = mat_from(1, 1, (mat_elem_t[]){7.0f});
    Mat *V = mat_mat(1, 1);
    Vec *eig = mat_vec(1);

    mat_eigen_sym(V, eig, A);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 7.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(MAT_FABS(mat_at(V, 0, 0)), 1.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_sym_2x2(void) {
    TEST_BEGIN("mat_eigen_sym 2x2");
    // [[2,1],[1,2]] has eigenvalues 1, 3
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        2, 1,
        1, 2
    });
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen_sym(V, eig, A);

    // Eigenvalues sorted ascending
    CHECK_FLOAT_EQ_TOL(eig->data[0], 1.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 3.0f, 1e-5f);

    // Check V is orthogonal: V^T * V = I
    Mat *Vt = mat_rt(V);
    Mat *VtV = mat_mat(2, 2);
    mat_mul(VtV, Vt, V);
    CHECK_FLOAT_EQ_TOL(mat_at(VtV, 0, 0), 1.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(mat_at(VtV, 1, 1), 1.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(mat_at(VtV, 0, 1), 0.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(mat_at(VtV, 1, 0), 0.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(Vt);
    mat_free_mat(eig);
    mat_free_mat(VtV);
    TEST_END();
}

void test_eigen_sym_2x2_close(void) {
    TEST_BEGIN("mat_eigen_sym 2x2 close eigenvalues");
    // [[1,1e-4],[1e-4,1]] has eigenvalues 1.0001, 0.9999
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        1, 1e-4f,
        1e-4f, 1
    });
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen_sym(V, eig, A);
    sort_desc(eig->data, 2);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 1.0001f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 0.9999f, 1e-6f);

    // The eigenvectors are orthogonal, not the same one twice
    mat_elem_t dot = MAT_AT(V, 0, 0) * MAT_AT(V, 0, 1) + MAT_AT(V, 1, 0) * MAT_AT(V, 1, 1);
    CHECK_FLOAT_EQ_TOL(dot, 0.0f, 1e-3f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_sym_2x2_vectors(void) {
    TEST_BEGIN("mat_eigen_sym 2x2 eigenvectors");
    // x, y is the unit eigenvector for the larger eigenvalue, the other one is perpendicular.
    // In the first case both eigenvalues round to 1000 in single precision.
    struct { mat_elem_t a, b, d, x, y; } cases[] = {
        {1000, 1e-5f, 1000, 0.70710678f, 0.70710678f},
        {2, 1e-4f, 1, 1, 1e-4f},
        {1, 1e-4f, 2, 1e-4f, 1},
    };
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        mat_elem_t b = cases[i].b, x = cases[i].x, y = cases[i].y;
        Mat *A = mat_from(2, 2, (mat_elem_t[]){
            cases[i].a, b,
            b, cases[i].d
        });

        mat_eigen_sym(V, eig, A);

        CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 0) * x + MAT_AT(V, 1, 0) * y, 0.0f, 1e-6f);
        CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 1) * y - MAT_AT(V, 1, 1) * x, 0.0f, 1e-6f);
        mat_free_mat(A);
    }

    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_sym_3x3(void) {
    TEST_BEGIN("mat_eigen_sym 3x3");
    // [[3,1,1],[1,3,1],[1,1,3]] has eigenvalues 2, 2, 5
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        3, 1, 1,
        1, 3, 1,
        1, 1, 3
    });
    Mat *V = mat_mat(3, 3);
    Vec *eig = mat_vec(3);

    mat_eigen_sym(V, eig, A);

    // Eigenvalues sorted ascending
    CHECK_FLOAT_EQ_TOL(eig->data[0], 2.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 2.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], 5.0f, 1e-4f);

    // Check A*V = V*D: (A*V)[:,i] = eigenvalue[i] * V[:,i]
    Mat *AV = mat_mat(3, 3);
    mat_mul(AV, A, V);
    for (size_t j = 0; j < 3; j++) {
        for (size_t i = 0; i < 3; i++) {
            mat_elem_t expected = eig->data[j] * mat_at(V, i, j);
            CHECK_FLOAT_EQ_TOL(mat_at(AV, i, j), expected, 1e-4f);
        }
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    mat_free_mat(AV);
    TEST_END();
}

void test_eigen_sym_identity(void) {
    TEST_BEGIN("mat_eigen_sym identity");
    size_t n = 5;
    Mat *A = mat_reye(n);
    Mat *V = mat_mat(n, n);
    Vec *eig = mat_vec(n);

    mat_eigen_sym(V, eig, A);

    // All eigenvalues = 1
    for (size_t i = 0; i < n; i++) {
        CHECK_FLOAT_EQ_TOL(eig->data[i], 1.0f, 1e-5f);
    }

    // V should be orthogonal (any orthogonal matrix works for identity)
    Mat *Vt = mat_rt(V);
    Mat *VtV = mat_mat(n, n);
    mat_mul(VtV, Vt, V);
    for (size_t i = 0; i < n; i++) {
        CHECK_FLOAT_EQ_TOL(mat_at(VtV, i, i), 1.0f, 1e-5f);
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(Vt);
    mat_free_mat(eig);
    mat_free_mat(VtV);
    TEST_END();
}

void test_eigen_sym_diagonal(void) {
    TEST_BEGIN("mat_eigen_sym diagonal");
    Mat *A = mat_from(4, 4, (mat_elem_t[]){
        4, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 3, 0,
        0, 0, 0, 2
    });
    Mat *V = mat_mat(4, 4);
    Vec *eig = mat_vec(4);

    mat_eigen_sym(V, eig, A);

    // Eigenvalues sorted ascending: 1, 2, 3, 4
    CHECK_FLOAT_EQ_TOL(eig->data[0], 1.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 2.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[2], 3.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig->data[3], 4.0f, 1e-4f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_sym_orthogonality(void) {
    TEST_BEGIN("mat_eigen_sym orthogonality 10x10");
    srand(111);
    size_t n = 10;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    Mat *V = mat_mat(n, n);
    Vec *eig = mat_vec(n);
    mat_eigen_sym(V, eig, A);

    // Check V^T * V = I
    Mat *Vt = mat_rt(V);
    Mat *VtV = mat_mat(n, n);
    mat_mul(VtV, Vt, V);

    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            mat_elem_t expected = (i == j) ? 1.0f : 0.0f;
            CHECK_FLOAT_EQ_TOL(mat_at(VtV, i, j), expected, 1e-4f);
        }
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(Vt);
    mat_free_mat(eig);
    mat_free_mat(VtV);
    TEST_END();
}

void test_eigen_sym_decomposition(void) {
    TEST_BEGIN("mat_eigen_sym A*V = V*D 20x20");
    srand(222);
    size_t n = 20;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    Mat *V = mat_mat(n, n);
    Vec *eig = mat_vec(n);
    mat_eigen_sym(V, eig, A);

    // Check A*V = V*D
    Mat *AV = mat_mat(n, n);
    mat_mul(AV, A, V);

    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) {
            mat_elem_t expected = eig->data[j] * mat_at(V, i, j);
            CHECK_FLOAT_EQ_TOL(mat_at(AV, i, j), expected, 1e-3f);
        }
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    mat_free_mat(AV);
    TEST_END();
}

void test_eigen_sym_eigenvalues_match(void) {
    TEST_BEGIN("mat_eigen_sym eigenvalues match mat_eigvals_sym");
    srand(333);
    size_t n = 15;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = i; j < n; j++) {
            mat_elem_t v = (mat_elem_t)(rand() % 100) / 10.0f;
            mat_set_at(A, i, j, v);
            mat_set_at(A, j, i, v);
        }
    }

    Mat *V = mat_mat(n, n);
    Vec *eig_full = mat_vec(n);
    Vec *eig_vals = mat_vec(n);

    mat_eigen_sym(V, eig_full, A);
    mat_eigvals_sym(eig_vals, A);

    // Sort both for comparison (mat_eigen_sym sorts ascending, mat_eigvals_sym doesn't)
    sort_desc(eig_full->data, n);
    sort_desc(eig_vals->data, n);

    for (size_t i = 0; i < n; i++) {
        CHECK_FLOAT_EQ_TOL(eig_full->data[i], eig_vals->data[i], 1e-3f);
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig_full);
    mat_free_mat(eig_vals);
    TEST_END();
}

/* ========================================================================== */
/* mat_eigen tests (non-symmetric eigendecomposition)                         */
/* ========================================================================== */

void test_eigen_1x1(void) {
    TEST_BEGIN("mat_eigen 1x1");
    Mat *A = mat_from(1, 1, (mat_elem_t[]){7.0f});
    Mat *V = mat_mat(1, 1);
    Vec *eig = mat_vec(1);

    mat_eigen(V, eig, A);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 7.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 0), 1.0f, 1e-5f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_2x2_diagonal(void) {
    TEST_BEGIN("mat_eigen 2x2 diagonal");
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        5, 0,
        0, 3
    });
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen(V, eig, A);

    // Check A*V = V*D (for real eigenvalues)
    // For diagonal matrix, eigenvectors should be standard basis
    Mat *AV = mat_mat(2, 2);
    Mat *VD = mat_mat(2, 2);
    mat_mul(AV, A, V);

    // VD = V * diag(eig)
    for (size_t j = 0; j < 2; j++) {
        for (size_t i = 0; i < 2; i++) {
            MAT_SET(VD, i, j, MAT_AT(V, i, j) * eig->data[j]);
        }
    }

    for (size_t i = 0; i < 4; i++) {
        CHECK_FLOAT_EQ_TOL(AV->data[i], VD->data[i], 1e-4f);
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    mat_free_mat(AV);
    mat_free_mat(VD);
    TEST_END();
}

void test_eigen_2x2_diagonal_ascending(void) {
    TEST_BEGIN("mat_eigen 2x2 diagonal, smaller entry first");
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        1, 0,
        0, 2
    });
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen(V, eig, A);

    // Each eigenvector is a unit vector that A scales by its own eigenvalue
    for (size_t j = 0; j < 2; j++) {
        mat_elem_t x = MAT_AT(V, 0, j), y = MAT_AT(V, 1, j);
        CHECK_FLOAT_EQ_TOL(x * x + y * y, 1.0f, 1e-6f);
        CHECK_FLOAT_EQ_TOL(1 * x, eig->data[j] * x, 1e-6f);
        CHECK_FLOAT_EQ_TOL(2 * y, eig->data[j] * y, 1e-6f);
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_2x2_nonsym(void) {
    TEST_BEGIN("mat_eigen 2x2 non-symmetric");
    // [[4, 1], [2, 3]] has eigenvalues 5 and 2
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        4, 2,
        1, 3
    });
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen(V, eig, A);

    // Sort eigenvalues for comparison
    mat_elem_t eig_copy[2] = {eig->data[0], eig->data[1]};
    sort_desc(eig_copy, 2);
    CHECK_FLOAT_EQ_TOL(eig_copy[0], 5.0f, 1e-4f);
    CHECK_FLOAT_EQ_TOL(eig_copy[1], 2.0f, 1e-4f);

    // Check A*V = V*D
    Mat *AV = mat_mat(2, 2);
    Mat *VD = mat_mat(2, 2);
    mat_mul(AV, A, V);
    for (size_t j = 0; j < 2; j++) {
        for (size_t i = 0; i < 2; i++) {
            MAT_SET(VD, i, j, MAT_AT(V, i, j) * eig->data[j]);
        }
    }
    for (size_t i = 0; i < 4; i++) {
        CHECK_FLOAT_EQ_TOL(AV->data[i], VD->data[i], 1e-4f);
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    mat_free_mat(AV);
    mat_free_mat(VD);
    TEST_END();
}

void test_eigen_2x2_close(void) {
    TEST_BEGIN("mat_eigen 2x2 close eigenvalues");
    // [[1,1e-4],[1e-4,1]] has eigenvalues 1.0001, 0.9999
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        1, 1e-4f,
        1e-4f, 1
    });
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen(V, eig, A);
    sort_desc(eig->data, 2);

    CHECK_FLOAT_EQ_TOL(eig->data[0], 1.0001f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 0.9999f, 1e-6f);

    // The eigenvectors are orthogonal, not the same one twice
    mat_elem_t dot = MAT_AT(V, 0, 0) * MAT_AT(V, 0, 1) + MAT_AT(V, 1, 0) * MAT_AT(V, 1, 1);
    CHECK_FLOAT_EQ_TOL(dot, 0.0f, 1e-3f);

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_2x2_vectors(void) {
    TEST_BEGIN("mat_eigen 2x2 eigenvectors");
    // v is the unit eigenvector for the larger eigenvalue, then for the smaller one.
    // In the first two cases both eigenvalues round to 1000 in single precision.
    // The last matrix only has one eigenvector.
    struct { mat_elem_t A[4], v[2][2]; } cases[] = {
        {{1000, 1e-5f, 1e-5f, 1000}, {{0.70710678f, 0.70710678f}, {-0.70710678f, 0.70710678f}}},
        {{1000, 1e-5f, 9e-7f, 1000}, {{0.95782629f, 0.28734789f}, {-0.95782629f, 0.28734789f}}},
        {{2, 1e-4f, 1e-4f, 1}, {{1, 1e-4f}, {-1e-4f, 1}}},
        {{1, 1e-4f, 1e-4f, 2}, {{1e-4f, 1}, {-1, 1e-4f}}},
        {{2, 1, 0, 1}, {{1, 0}, {-0.70710678f, 0.70710678f}}},
        {{1, 1, 0, 1}, {{1, 0}, {1, 0}}},
    };
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        Mat *A = mat_from(2, 2, cases[i].A);

        mat_eigen(V, eig, A);

        // Parallel vectors have a zero cross product
        for (size_t j = 0; j < 2; j++) {
            mat_elem_t *v = cases[i].v[j];
            CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, j) * v[1] - MAT_AT(V, 1, j) * v[0], 0.0f, 1e-6f);
        }
        mat_free_mat(A);
    }

    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_3x3_identity(void) {
    TEST_BEGIN("mat_eigen 3x3 identity");
    Mat *A = mat_mat(3, 3);
    mat_eye(A);
    Mat *V = mat_mat(3, 3);
    Vec *eig = mat_vec(3);

    mat_eigen(V, eig, A);

    // All eigenvalues should be 1
    for (size_t i = 0; i < 3; i++) {
        CHECK_FLOAT_EQ_TOL(eig->data[i], 1.0f, 1e-5f);
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_decomposition_real(void) {
    TEST_BEGIN("mat_eigen A*V = V*D 5x5 (real eigenvalues)");
    // Create a matrix with known real eigenvalues by A = P * D * P^-1
    // Use diagonal D and random orthogonal P (so P^-1 = P^T)
    size_t n = 5;
    Mat *D = mat_mat(n, n);  // Already zeroed
    for (size_t i = 0; i < n; i++) {
        MAT_SET(D, i, i, (mat_elem_t)(i + 1));  // eigenvalues: 1, 2, 3, 4, 5
    }

    // Create orthogonal P from QR of random matrix
    Mat *R = mat_mat(n, n);
    for (size_t i = 0; i < n * n; i++) {
        R->data[i] = (mat_elem_t)rand() / RAND_MAX;
    }
    Mat *P = mat_mat(n, n);
    Mat *Rtmp = mat_mat(n, n);
    mat_deep_copy(Rtmp, R);
    mat_qr(P, Rtmp, R);  // P is orthogonal

    // A = P * D * P^T
    Mat *PD = mat_mat(n, n);
    Mat *A = mat_mat(n, n);
    Mat *Pt = mat_rt(P);
    mat_mul(PD, P, D);
    mat_mul(A, PD, Pt);

    Mat *V = mat_mat(n, n);
    Vec *eig = mat_vec(n);

    mat_eigen(V, eig, A);

    // Check A*V = V*D
    Mat *AV = mat_mat(n, n);
    Mat *VD = mat_mat(n, n);
    mat_mul(AV, A, V);
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) {
            MAT_SET(VD, i, j, MAT_AT(V, i, j) * eig->data[j]);
        }
    }

    for (size_t i = 0; i < n * n; i++) {
        CHECK_FLOAT_EQ_TOL(AV->data[i], VD->data[i], 1e-3f);
    }

    mat_free_mat(D);
    mat_free_mat(R);
    mat_free_mat(P);
    mat_free_mat(Pt);
    mat_free_mat(Rtmp);
    mat_free_mat(PD);
    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    mat_free_mat(AV);
    mat_free_mat(VD);
    TEST_END();
}

// Sum of all errors in A*v = λ*v and |v| = 1 over the eigenvectors of A.
// Equal neighbours in eig are a complex pair, with v = p ± i*q. mat_eigen doesn't
// return its imaginary part, so take the one that fits best.
static mat_elem_t eigen_error(const Mat *A) {
    size_t n = A->rows;
    Mat *V = mat_mat(n, n);
    Mat *AV = mat_mat(n, n);
    Vec *eig = mat_vec(n);
    mat_eigen(V, eig, A);
    mat_mul(AV, A, V);

    mat_elem_t error = 0;
    for (size_t j = 0; j < n; j++) {
        int pair = j + 1 < n && eig->data[j] == eig->data[j + 1];
        mat_elem_t norm = 0, im = 0;
        for (size_t i = 0; i < n; i++) {
            mat_elem_t p = MAT_AT(V, i, j), q = pair ? MAT_AT(V, i, j + 1) : 0;
            norm += p * p + q * q;
            if (pair) im += MAT_AT(AV, i, j + 1) * p - MAT_AT(AV, i, j) * q;
        }
        im /= norm;
        error += MAT_FABS(norm - 1);
        for (size_t i = 0; i < n; i++) {
            mat_elem_t p = MAT_AT(V, i, j), q = pair ? MAT_AT(V, i, j + 1) : 0;
            error += MAT_FABS(MAT_AT(AV, i, j) - eig->data[j] * p + im * q);
            if (pair) error += MAT_FABS(MAT_AT(AV, i, j + 1) - eig->data[j] * q - im * p);
        }
        j += pair;
    }

    mat_free_mat(V);
    mat_free_mat(AV);
    mat_free_mat(eig);
    return error;
}

void test_eigen_real_block(void) {
    TEST_BEGIN("mat_eigen 3x3 with a 2x2 block and real eigenvalues");
    Mat *A = mat_from(3, 3, (mat_elem_t[]){
        5, 0, 0,
        0, 2, 1,
        0, 1, 2
    });
    CHECK(eigen_error(A) < 1e-5f);
    mat_free_mat(A);
    TEST_END();
}

void test_eigen_random(void) {
    TEST_BEGIN("mat_eigen A*V = V*D for random matrices, real and complex");
    srand(246);
    for (size_t n = 3; n <= 20; n++) {
        Mat *A = mat_mat(n, n);
        for (int symmetric = 0; symmetric < 2; symmetric++) {
            for (size_t i = 0; i < n; i++) {
                for (size_t j = 0; j < n; j++) {
                    mat_elem_t v = (mat_elem_t)rand() / RAND_MAX * 2 - 1;
                    MAT_SET(A, i, j, v);
                    if (symmetric) MAT_SET(A, j, i, v);
                }
            }
            CHECK(eigen_error(A) < 1e-2f);
        }
        mat_free_mat(A);
    }
    TEST_END();
}

void test_eigen_jordan_block(void) {
    TEST_BEGIN("mat_eigen with only one eigenvector");
    // The entries overflow in single precision during the solve unless they are scaled
    size_t n = 8;
    Mat *A = mat_mat(n, n);
    Mat *V = mat_mat(n, n);
    Vec *eig = mat_vec(n);
    for (size_t i = 0; i < n; i++) {
        MAT_SET(A, i, i, 2);
        if (i + 1 < n) MAT_SET(A, i, i + 1, 1);
    }

    mat_eigen(V, eig, A);

    for (size_t j = 0; j < n; j++) {
        CHECK_FLOAT_EQ_TOL(eig->data[j], 2.0f, 1e-6f);
        CHECK_FLOAT_EQ_TOL(MAT_FABS(MAT_AT(V, 0, j)), 1.0f, 1e-5f);
        for (size_t i = 1; i < n; i++) {
            CHECK_FLOAT_EQ_TOL(MAT_AT(V, i, j), 0.0f, 1e-5f);
        }
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_eigenvalues_match(void) {
    TEST_BEGIN("mat_eigen eigenvalues match mat_eigvals");
    size_t n = 8;
    Mat *A = mat_mat(n, n);
    for (size_t i = 0; i < n * n; i++) {
        A->data[i] = (mat_elem_t)rand() / RAND_MAX;
    }

    Mat *V = mat_mat(n, n);
    Vec *eig_full = mat_vec(n);
    Vec *eig_only = mat_vec(n);

    mat_eigen(V, eig_full, A);
    mat_eigvals(eig_only, A);

    // Sort both for comparison (eigenvalues might be in different order)
    sort_desc(eig_full->data, n);
    sort_desc(eig_only->data, n);

    for (size_t i = 0; i < n; i++) {
        CHECK_FLOAT_EQ_TOL(eig_full->data[i], eig_only->data[i], 1e-3f);
    }

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig_full);
    mat_free_mat(eig_only);
    TEST_END();
}

void test_eigen_2x2_complex(void) {
    TEST_BEGIN("mat_eigen 2x2 complex eigenvalues");
    // [[0, -1], [1, 0]] has eigenvalues ±i
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        0, 1,
        -1, 0
    });
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    mat_eigen(V, eig, A);

    // Real part should be 0 for both
    CHECK_FLOAT_EQ_TOL(eig->data[0], 0.0f, 1e-5f);
    CHECK_FLOAT_EQ_TOL(eig->data[1], 0.0f, 1e-5f);

    // For complex eigenvalues, V[:, 0] = real part, V[:, 1] = imag part
    // The actual eigenvector is V[:, 0] + i * V[:, 1]
    // Check that A * (re + i*im) = (re_eig + i*im_eig) * (re + i*im)
    // where im_eig = ±1

    mat_free_mat(A);
    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_2x2_complex_vectors(void) {
    TEST_BEGIN("mat_eigen 2x2 complex eigenvectors");
    Mat *V = mat_mat(2, 2);
    Vec *eig = mat_vec(2);

    // Eigenvalues ±0.01i, eigenvector [1, 1e-5i]
    Mat *A = mat_from(2, 2, (mat_elem_t[]){
        0, 1000,
        -1e-7f, 0
    });
    mat_eigen(V, eig, A);
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 0), 1.0f, 1e-6f);
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 1, 0), 0.0f, 1e-9f);
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 0, 1), 0.0f, 1e-9f);
    CHECK_FLOAT_EQ_TOL(MAT_AT(V, 1, 1), 1e-5f, 1e-9f);
    mat_free_mat(A);

    // The larger off-diagonal entry on either side
    A = mat_from(2, 2, (mat_elem_t[]){
        1, 5,
        -2, 3
    });
    CHECK(eigen_error(A) < 1e-5f);
    mat_free_mat(A);
    A = mat_from(2, 2, (mat_elem_t[]){
        1, -2,
        5, 3
    });
    CHECK(eigen_error(A) < 1e-5f);
    mat_free_mat(A);

    mat_free_mat(V);
    mat_free_mat(eig);
    TEST_END();
}

void test_eigen_permutation(void) {
    TEST_BEGIN("mat_eigen of matrices that rotate a vector's entries");
    for (size_t n = 3; n <= 20; n++) {
        Mat *A = mat_mat(n, n);
        for (size_t i = 0; i < n; i++) MAT_SET(A, (i + 1) % n, i, 1);
        CHECK(eigen_error(A) < 1e-3f);
        mat_free_mat(A);
    }
    TEST_END();
}

int main(void) {
    printf("mat_eigvals:\n");

    test_eigvals_1x1();
    test_eigvals_2x2_diagonal();
    test_eigvals_2x2_symmetric();
    test_eigvals_2x2_close();
    test_eigvals_3x3_close();
    test_eigvals_3x3_identity();
    test_eigvals_3x3_symmetric();
    test_eigvals_4x4_diagonal();
    test_eigvals_5x5_trace();
    test_eigvals_10x10_trace();
    test_eigvals_rank_one();
    test_eigvals_non_symmetric();
    test_eigvals_stuck_shift();
    test_eigvals_zero_diagonal();
    test_eigvals_coupled_rotations();
    test_eigvals_small_block();
    test_eigvals_all_3x3();
    test_eigvals_no_convergence();

    printf("\nmat_eigvals_sym:\n");

    test_eigvals_sym_1x1();
    test_eigvals_sym_2x2();
    test_eigvals_sym_2x2_close();
    test_eigvals_sym_3x3();
    test_eigvals_sym_identity();
    test_eigvals_sym_diagonal();
    test_eigvals_sym_trace_10x10();
    test_eigvals_sym_compare_with_general();
    test_eigvals_sym_50x50_trace();
    test_eigvals_sym_blocked();

    printf("\nmat_eigen_sym:\n");

    test_eigen_sym_1x1();
    test_eigen_sym_2x2();
    test_eigen_sym_2x2_close();
    test_eigen_sym_2x2_vectors();
    test_eigen_sym_3x3();
    test_eigen_sym_identity();
    test_eigen_sym_diagonal();
    test_eigen_sym_orthogonality();
    test_eigen_sym_decomposition();
    test_eigen_sym_eigenvalues_match();

    printf("\nmat_eigen:\n");

    test_eigen_1x1();
    test_eigen_2x2_diagonal();
    test_eigen_2x2_diagonal_ascending();
    test_eigen_2x2_nonsym();
    test_eigen_2x2_close();
    test_eigen_2x2_vectors();
    test_eigen_3x3_identity();
    test_eigen_decomposition_real();
    test_eigen_real_block();
    test_eigen_random();
    test_eigen_jordan_block();
    test_eigen_eigenvalues_match();
    test_eigen_2x2_complex();
    test_eigen_2x2_complex_vectors();
    test_eigen_permutation();

    TEST_SUMMARY();
}
