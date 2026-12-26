#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"

void test_mat_dot_basic(void) {
    TEST_BEGIN("mat_dot basic");
    Vec *a = mat_vec_from(3, (mat_elem_t[]){1, 2, 3});
    Vec *b = mat_vec_from(3, (mat_elem_t[]){4, 5, 6});
    // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    mat_elem_t result = mat_dot(a, b);
    CHECK_FLOAT_EQ(result, 32);

    mat_free_mat(a);
    mat_free_mat(b);
    TEST_END();
}

void test_mat_dot_orthogonal(void) {
    TEST_BEGIN("mat_dot orthogonal vectors");
    Vec *a = mat_vec_from(2, (mat_elem_t[]){1, 0});
    Vec *b = mat_vec_from(2, (mat_elem_t[]){0, 1});
    // Orthogonal vectors have dot product 0
    mat_elem_t result = mat_dot(a, b);
    CHECK_FLOAT_EQ(result, 0);

    mat_free_mat(a);
    mat_free_mat(b);
    TEST_END();
}

void test_mat_dot_self(void) {
    TEST_BEGIN("mat_dot self equals magnitude squared");
    Vec *a = mat_vec_from(3, (mat_elem_t[]){3, 4, 0});
    // 3*3 + 4*4 + 0*0 = 9 + 16 = 25
    mat_elem_t result = mat_dot(a, a);
    CHECK_FLOAT_EQ(result, 25);

    mat_free_mat(a);
    TEST_END();
}

void test_mat_dot_commutative(void) {
    TEST_BEGIN("mat_dot commutative");
    Vec *a = mat_vec_from(3, (mat_elem_t[]){1, 2, 3});
    Vec *b = mat_vec_from(3, (mat_elem_t[]){4, 5, 6});

    mat_elem_t ab = mat_dot(a, b);
    mat_elem_t ba = mat_dot(b, a);
    CHECK_FLOAT_EQ(ab, ba);

    mat_free_mat(a);
    mat_free_mat(b);
    TEST_END();
}

void test_mat_dot_zero(void) {
    TEST_BEGIN("mat_dot with zero vector");
    Vec *a = mat_vec_from(3, (mat_elem_t[]){1, 2, 3});
    Vec *z = mat_vec(3);

    mat_elem_t result = mat_dot(a, z);
    CHECK_FLOAT_EQ(result, 0);

    mat_free_mat(a);
    mat_free_mat(z);
    TEST_END();
}

// Whole numbers keep every sum exact, so == is safe
void test_mat_dot_sizes(void) {
    TEST_BEGIN("mat_dot sizes 1 to 70");
    mat_elem_t a_data[72], b_data[72];
    for (size_t i = 0; i < 72; i++) {
        a_data[i] = (mat_elem_t)(2 * i + 1);
        b_data[i] = (mat_elem_t)(i + 1);
    }

    mat_elem_t expected = 0;
    for (size_t n = 1; n <= 70; n++) {
        // Start at 1 so the data is not vector aligned
        Vec a = {.rows = n, .cols = 1, .data = &a_data[1]};
        Vec b = {.rows = n, .cols = 1, .data = &b_data[1]};
        expected += a_data[n] * b_data[n];
        CHECK(mat_dot(&a, &b) == expected);
    }
    TEST_END();
}

int main(void) {
    printf("mat_dot (%s):\n", MAT_ARCH);

    test_mat_dot_basic();
    test_mat_dot_orthogonal();
    test_mat_dot_self();
    test_mat_dot_commutative();
    test_mat_dot_zero();
    test_mat_dot_sizes();

    TEST_SUMMARY();
}
