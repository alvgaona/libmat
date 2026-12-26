# Turns `make -s bench-compare BENCH_ARGS=--json` output into a Markdown table.
# Usage: jq -rsf .github/bench-summary.jq bench.jsonl

def round2: . * 100 | round / 100;

(map(select(.type == "environment"))[0] | "\(.compiler), one thread"),
"",
"Median times. Ratios are the other library's time divided by libmat's, so above 1 means libmat is faster.",
"",
"| Benchmark | Size | libmat (µs) | vs Eigen | vs OpenBLAS |",
"|---|---|---:|---:|---:|",
(.[] | select(.type == "comparison")
  | (.implementations | map({(.name): .median_ns}) | add) as $t
  | def ratio($lib): if $t[$lib] then "\($t[$lib] / $t.libmat | round2)x" else "-" end;
    "| \(.group) | \(.name) | \($t.libmat / 1000 | round2) | \(ratio("Eigen")) | \(ratio("OpenBLAS")) |")
