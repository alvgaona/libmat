# Turns `make -s bench-compare BENCH_ARGS=--json` output into HTML for the job summary.
# Usage: jq -rsf .github/bench-summary.jq bench.jsonl
# Markdown ends an HTML block at a blank line, so there are none inside the tables.

def round2: . * 100 | round / 100;
def fixed2: (. * 100 | round) as $c | "\($c / 100 | floor).\("0\($c % 100)"[-2:])";
def mark: if . > 1.05 then "🟢" elif . < 0.95 then "🔴" else "⚪" end;
def ratio: if . then "\(mark) \(fixed2)x" else "-" end;
def filled: (.[1] // "") != "";
def bytes: tonumber | if . >= 1048576 then "\(. / 1048576 | round2) MB" else "\(. / 1024 | round2) KB" end;

map(select(.type == "environment"))[0] as $env
# Only the bench workflow writes this one
| (map(select(.type == "platform"))[0] // {cpu: $env.cpu}) as $platform
| map(select(.type == "comparison")
    | (.implementations | map({(.name): .median_ns}) | add) as $t
    | def ratio_to($lib): if $t[$lib] then $t[$lib] / $t.libmat | round2 else null end;
      {group, n: (.name | ltrimstr("n/")), us: ($t.libmat / 1000),
       Eigen: ratio_to("Eigen"), OpenBLAS: ratio_to("OpenBLAS")}) as $rows
| def count($lib; $color): [$rows[][$lib] | values | select(mark == $color)] | length;

"\($platform.cpu), \($env.compiler), single precision, one thread",
"",
"<table>",
"<tr><th align=\"left\">libmat vs</th><th>🟢 faster</th><th>⚪ within 5%</th><th>🔴 slower</th></tr>",
("Eigen", "OpenBLAS" | . as $lib
  | "<tr><td>\($lib)</td>\(["🟢", "⚪", "🔴"] | map("<td align=\"right\">\(count($lib; .))</td>") | add)</tr>"),
"</table>",
"",
"<details>",
"<summary>Platform</summary>",
"<table>",
(["CPU", $platform.cpu],
 ["Caches", ([["L1d", $platform.l1], ["L2", $platform.l2], ["L3", $platform.l3]]
              | map(select(filled) | "\(.[0]) \(.[1] | bytes)") | join(", "))],
 ["SIMD in the CPU", ($env.simd | join(", "))],
 ["SIMD flags", ([$platform.flags // "" | scan("-m\\S+")] | join(" "))],
 ["System", $env.os],
 ["Runner image", $platform.image],
 ["Compiler", $env.compiler],
 ["Eigen", $platform.eigen],
 ["OpenBLAS", $platform.openblas]
 | select(filled) | "<tr><th align=\"left\">\(.[0])</th><td>\(.[1])</td></tr>"),
"</table>",
"</details>",
"<details>",
"<summary>All \($rows | length) results</summary>",
"<p>Median times. Ratios are the other library's time divided by libmat's, so above 1 means libmat is faster.</p>",
"<table>",
"<tr><th>Benchmark</th><th>n</th><th>libmat (µs)</th><th>vs Eigen</th><th>vs OpenBLAS</th></tr>",
($rows | group_by(.group)[] | length as $sizes | to_entries[] | .key as $i | .value
  | "<tr>\(if $i == 0 then "<th rowspan=\"\($sizes)\" align=\"left\" valign=\"top\">\(.group)</th>" else "" end)"
    + ([.n, (.us | fixed2), (.Eigen | ratio), (.OpenBLAS | ratio)] | map("<td align=\"right\">\(.)</td>") | add)
    + "</tr>"),
"</table>",
"</details>",
""
