#!/usr/bin/env python3
import json
import re
import sys
from collections import defaultdict

NAME_RE = re.compile(r"^(\w+)<([^>]*)>((?:/\w+:\d+)*)")


def parse(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    has_aggregates = any("aggregate_name" in b for b in data["benchmarks"])
    for b in data["benchmarks"]:
        skipped = b.get("error_occurred") or b.get("skipped") or "skip_message" in b
        if has_aggregates and not skipped and b.get("aggregate_name") != "median":
            continue
        m = NAME_RE.match(b["name"])
        if not m:
            continue
        family, targs, args = m.groups()
        params = dict(p.split(":") for p in args.strip("/").split("/") if p)
        rows.append({
            "family": family,
            "targs": [t.strip() for t in targs.split(",")],
            "params": {k: int(v) for k, v in params.items()},
            "time": b.get("real_time"),
            "unit": b.get("time_unit"),
            "gbs": b.get("GB/s"),
            "gflops": b.get("GFLOPS"),
            "bps": b.get("bytes_per_second"),
            "skipped": bool(skipped),
        })
    return data.get("context", {}), rows


def fmt(v):
    if v is None:
        return "н/д"
    return f"{v:,.1f}".replace(",", " ")


def table(title, rows, row_key, col_key, value, cols=None):
    cells = defaultdict(dict)
    for r in rows:
        cells[row_key(r)][col_key(r)] = None if r["skipped"] else value(r)
    cols = cols or sorted({c for d in cells.values() for c in d},
                          key=lambda c: (isinstance(c, str), c))
    out = [f"### {title}", "", "| " + " | ".join(["n"] + [str(c) for c in cols]) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for rk in sorted(cells):
        out.append("| " + " | ".join([str(rk)] + [fmt(cells[rk].get(c)) for c in cols]) + " |")
    return "\n".join(out) + "\n"


def select(rows, family, **params):
    return [r for r in rows if r["family"] == family
            and all(r["params"].get(k) == v for k, v in params.items())]


def main(path):
    ctx, rows = parse(path)
    n = lambda r: r["params"]["n"]
    gbs = lambda r: r["gbs"]
    gflops = lambda r: r["gflops"]
    print(f"Устройство: **{ctx.get('device', '?')}**, файл `{path}`\n")

    print(table("Арифметика (map2), GB/s, block=256",
                select(rows, "BM_map2", block=256), n,
                lambda r: f"{r['targs'][0]} {r['targs'][1]}", gbs))
    print(table("Арифметика float32 Add: влияние block size, GB/s",
                [r for r in select(rows, "BM_map2") if r["targs"] == ["float32_t", "Add"]],
                n, lambda r: r["params"]["block"], gbs))
    print(table("Арифметика: время ядра, мкс, block=256",
                select(rows, "BM_map2", block=256), n,
                lambda r: f"{r['targs'][0]} {r['targs'][1]}", lambda r: r["time"]))
    print(table("Активации (map), GB/s, block=256",
                select(rows, "BM_map", block=256), n,
                lambda r: f"{r['targs'][0]} {r['targs'][1]}", gbs))
    print(table("Активации float32 GELU: влияние block size, GB/s",
                [r for r in select(rows, "BM_map") if r["targs"] == ["float32_t", "Gelu"]],
                n, lambda r: r["params"]["block"], gbs))
    print(table("Сумма (reduce), GB/s, block=256",
                select(rows, "BM_sum", block=256), n, lambda r: r["targs"][0], gbs))
    print(table("Сумма float32: влияние block size, GB/s",
                [r for r in select(rows, "BM_sum") if r["targs"] == ["float32_t"]],
                n, lambda r: r["params"]["block"], gbs))
    print(table("Matmul, GFLOPS (n x n x n)", select(rows, "BM_matmul"), n,
                lambda r: f"{r['targs'][0]} {'tiled' if r['targs'][1] == 'true' else 'naive'} TS={r['params']['tile']}",
                gflops))
    print(table("Полный путь host->GPU->host (add float32), wall-clock",
                select(rows, "BM_add_e2e"), n, lambda r: "время, мкс",
                lambda r: r["time"]))
    print(table("Полный путь host->GPU->host (add float32), GB/s",
                select(rows, "BM_add_e2e"), n, lambda r: "GB/s",
                lambda r: r["bps"] / 1e9 if r["bps"] else None))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 scripts/make_tables.py results/bench_<name>.json")
    main(sys.argv[1])
