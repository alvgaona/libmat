#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"

#define MAX_N 70

// Whole numbers keep every result exact, so == is safe
void test_mat_axpy_sizes(void) {
    TEST_BEGIN("mat_axpy sizes 1 to 70");
    mat_elem_t x_data[MAX_N + 2], y_data[MAX_N + 2];

    for (size_t n = 1; n <= MAX_N; n++) {
        for (size_t i = 0; i < MAX_N + 2; i++) {
            x_data[i] = (mat_elem_t)(2 * i + 1);
            y_data[i] = (mat_elem_t)i;
        }
        // Start at 1 so the data is not vector aligned
        Vec x = {.rows = n, .cols = 1, .data = &x_data[1]};
        Vec y = {.rows = n, .cols = 1, .data = &y_data[1]};

        mat_axpy(&y, -3, &x);

        bool ok = true;
        for (size_t i = 0; i < MAX_N + 2; i++) {
            bool inside = i >= 1 && i <= n;
            mat_elem_t expected = (mat_elem_t)i - (inside ? 3 * x_data[i] : 0);
            ok = ok && y_data[i] == expected;
        }
        CHECK(ok);
    }
    TEST_END();
}

int main(void) {
    printf("mat_axpy (%s):\n", MAT_ARCH);

    test_mat_axpy_sizes();

    TEST_SUMMARY();
}
