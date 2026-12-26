CC = cc
CXX = c++
CFLAGS = -Wall -Wextra -I.
CXXFLAGS = -Wall -Wextra -I.
LDLIBS = -lm

# Examples
EXAMPLES = $(patsubst %.c,%,$(wildcard examples/*.c))
EXAMPLES_CXX = $(patsubst %.cpp,%,$(wildcard examples/*.cpp))

# Tests
TESTS = $(patsubst %.c,%,$(wildcard tests/*.c))

# ZAP benchmarks
ZAP_BENCH_DIR = tests/bench/zap
ZAP_BENCHES = $(ZAP_BENCH_DIR)/bench_zap_blas1 \
              $(ZAP_BENCH_DIR)/bench_zap_blas2 \
              $(ZAP_BENCH_DIR)/bench_zap_blas3 \
              $(ZAP_BENCH_DIR)/bench_zap_reductions \
              $(ZAP_BENCH_DIR)/bench_zap_decomp \
              $(ZAP_BENCH_DIR)/bench_zap_solvers \
              $(ZAP_BENCH_DIR)/bench_zap_matrix_ops \
              $(ZAP_BENCH_DIR)/bench_zap_advanced \
              $(ZAP_BENCH_DIR)/bench_zap_trsv \
              $(ZAP_BENCH_DIR)/bench_zap_elementwise \
              $(ZAP_BENCH_DIR)/bench_zap_stats \
              $(ZAP_BENCH_DIR)/bench_zap_norms \
              $(ZAP_BENCH_DIR)/bench_zap_misc

.PHONY: all examples test check clean \
        bench bench-zap bench-zap-blas1 bench-zap-blas2 bench-zap-blas3 \
        bench-zap-reductions bench-zap-decomp bench-zap-solvers \
        bench-zap-matrix-ops bench-zap-advanced bench-zap-trsv \
        bench-zap-elementwise bench-zap-stats bench-zap-norms bench-zap-misc \
        bench-blood

all: examples test

examples: $(EXAMPLES) $(EXAMPLES_CXX)

test: $(TESTS)

examples/%: examples/%.c mat.h
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

examples/%: examples/%.cpp mat.h
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

# Exclude ZAP benchmarks from generic test rule (they need -O3)
tests/%: tests/%.c mat.h
	@if echo "$@" | grep -q "bench/zap"; then \
		$(CC) $(CFLAGS) -O3 -o $@ $< $(LDLIBS); \
	else \
		$(CC) $(CFLAGS) -o $@ $< $(LDLIBS); \
	fi

check: test
	@for t in $(TESTS); do echo "Running $$t..."; ./$$t || exit 1; done
	@echo "All tests passed!"

# ZAP benchmark build rules
$(ZAP_BENCH_DIR)/%: $(ZAP_BENCH_DIR)/%.c $(ZAP_BENCH_DIR)/zap.h mat.h
	$(CC) $(CFLAGS) -O3 -o $@ $< $(LDLIBS)

# Main benchmark target (uses ZAP)
bench: bench-zap

# ZAP benchmark targets
bench-zap: $(ZAP_BENCHES)
	@for b in $(ZAP_BENCHES); do echo "Running $$b..."; ./$$b || exit 1; done

bench-zap-blas1: $(ZAP_BENCH_DIR)/bench_zap_blas1
	./$(ZAP_BENCH_DIR)/bench_zap_blas1

bench-zap-blas2: $(ZAP_BENCH_DIR)/bench_zap_blas2
	./$(ZAP_BENCH_DIR)/bench_zap_blas2

bench-zap-blas3: $(ZAP_BENCH_DIR)/bench_zap_blas3
	./$(ZAP_BENCH_DIR)/bench_zap_blas3

bench-zap-reductions: $(ZAP_BENCH_DIR)/bench_zap_reductions
	./$(ZAP_BENCH_DIR)/bench_zap_reductions

bench-zap-decomp: $(ZAP_BENCH_DIR)/bench_zap_decomp
	./$(ZAP_BENCH_DIR)/bench_zap_decomp

bench-zap-solvers: $(ZAP_BENCH_DIR)/bench_zap_solvers
	./$(ZAP_BENCH_DIR)/bench_zap_solvers

bench-zap-matrix-ops: $(ZAP_BENCH_DIR)/bench_zap_matrix_ops
	./$(ZAP_BENCH_DIR)/bench_zap_matrix_ops

bench-zap-advanced: $(ZAP_BENCH_DIR)/bench_zap_advanced
	./$(ZAP_BENCH_DIR)/bench_zap_advanced

bench-zap-trsv: $(ZAP_BENCH_DIR)/bench_zap_trsv
	./$(ZAP_BENCH_DIR)/bench_zap_trsv

bench-zap-elementwise: $(ZAP_BENCH_DIR)/bench_zap_elementwise
	./$(ZAP_BENCH_DIR)/bench_zap_elementwise

bench-zap-stats: $(ZAP_BENCH_DIR)/bench_zap_stats
	./$(ZAP_BENCH_DIR)/bench_zap_stats

bench-zap-norms: $(ZAP_BENCH_DIR)/bench_zap_norms
	./$(ZAP_BENCH_DIR)/bench_zap_norms

bench-zap-misc: $(ZAP_BENCH_DIR)/bench_zap_misc
	./$(ZAP_BENCH_DIR)/bench_zap_misc

# Compare benchmarks (vs Eigen and OpenBLAS)
COMPARE_BENCH_DIR = tests/bench/compare
COMPARE_CXXFLAGS = $(CXXFLAGS) -O3 -I$(COMPARE_BENCH_DIR) -I$(ZAP_BENCH_DIR)
COMPARE_LDLIBS = $(LDLIBS) -lopenblas -llapacke

$(COMPARE_BENCH_DIR)/%: $(COMPARE_BENCH_DIR)/%.cpp $(ZAP_BENCH_DIR)/zap.h mat.h
	$(CXX) $(COMPARE_CXXFLAGS) -o $@ $< $(COMPARE_LDLIBS)

bench-compare-eigvals: $(COMPARE_BENCH_DIR)/bench_eigvals
	./$(COMPARE_BENCH_DIR)/bench_eigvals

bench-compare-svd: $(COMPARE_BENCH_DIR)/bench_svd
	./$(COMPARE_BENCH_DIR)/bench_svd

# Blood comparison (needs the Blood toolchain: https://github.com/anomalyco/blood)
BLOOD ?= blood
BLOOD_BENCH_DIR = tests/bench/blood
ifeq ($(OS),Windows_NT)
BLOOD_EMIT = cdylib
BLOOD_LIB = $(BLOOD_BENCH_DIR)/gemm.dll
else
BLOOD_EMIT = staticlib
BLOOD_LIB = $(BLOOD_BENCH_DIR)/gemm.a
endif

$(BLOOD_LIB): $(BLOOD_BENCH_DIR)/gemm.blood $(BLOOD_BENCH_DIR)/package.blood
	cd $(BLOOD_BENCH_DIR) && BLOOD_CPU=native $(BLOOD) build gemm --emit $(BLOOD_EMIT) -o $(notdir $@)

$(BLOOD_BENCH_DIR)/bench_gemm: $(BLOOD_BENCH_DIR)/bench_gemm.c $(BLOOD_LIB) zap.h mat.h
	$(CC) $(CFLAGS) -O3 -march=native -o $@ $< $(BLOOD_LIB) $(LDLIBS)

bench-blood: $(BLOOD_BENCH_DIR)/bench_gemm
	./$(BLOOD_BENCH_DIR)/bench_gemm

clean:
	find examples tests -type f ! -name "*.c" ! -name "*.cpp" ! -name "*.h" ! -name "*.blood" -delete
	rm -rf examples/*.dSYM tests/*.dSYM
