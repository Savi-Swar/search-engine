"""Autocomplete served over HTTP: ``/suggest`` on the demo's 2M-title table.

    uv run --with pyarrow python -m search_engine.bench.suggest_served --build --out suggest_served
    uv run python -m search_engine.bench.suggest_served --dir data/demo --out suggest_served

``autocomplete_demo`` times the table in process, with no HTTP. This times what
the demo page waits for: ``GET /suggest?q=...&k=8`` (the page's own ``k``, sent
from the second character typed) answered by ``serve`` under uvicorn, one
worker, with only the autocomplete table loaded, through the compiled load
generator (``se-loadgen``) over loopback.

With ``--build`` the table is rebuilt the way ``build_demo --fill-other`` builds
it (the pinned arXiv parquet in ``data/arxiv``, the first 2,000,000 papers,
CS-primary first, the title cut at the first ". ", weight 1) and its sha256 is
recorded, so a runner's table can be compared with the demo's file.

The strings are what someone typing a title sends: for ``--titles`` titles of
the table's own source, drawn with a seeded generator, every prefix of 2 to
``--max-len`` characters (``typed``). A second set, ``worst``, holds for 2 to 5
characters the prefix with the largest range in the table among the most common
openings, each repeated: the slowest lookups of those lengths a client can ask
for (as ``autocomplete_demo`` finds them).

Order of work: the server starts and is warmed with every string once (each
answer checked against the in-process ``complete`` of the same table, so a wrong
answer stops the run); then the closed-loop rows run, client counts forward then
back (``--clients``), each ``--seconds`` long after ``--warmup``; then the
in-process times of the same strings (``--rounds`` rounds, median per string).
The run file keeps every request's external latency (``raw``) so any percentile
can be recomputed. Writes ``results/<out>.json`` after every row.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import httpx

from search_engine import Autocomplete
from search_engine.bench import loadgen
from search_engine.bench.load import arrivals, closed_summary, open_summary
from search_engine.bench.util import RESULTS_DIR, machine, percentiles, save
from search_engine.bench.xproc_scale import Procs, proc_cpu_s, wait_healthy

K = 8  # docs/index.html: /suggest?q=...&k=8


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_table(n: int, out: Path) -> tuple[list[str], dict]:
    """``build_demo --fill-other``'s autocomplete table and its titles."""
    from search_engine.bench.embed import load_cs_abstracts

    t0 = time.perf_counter()
    ids, raw = load_cs_abstracts(n, fill_other=True)
    titles = [t.partition(". ")[0] for t in raw]
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ac = Autocomplete(precomputed_k=10)
    for t in titles:
        ac.add(t, 1)
    ac.build()
    ac.save(str(out))
    return titles, {
        "papers": len(ids),
        "load_s": load_s,
        "build_save_s": time.perf_counter() - t0,
        "entries": len(ac),
        "bytes": out.stat().st_size,
        "sha256": sha256(out),
    }


def read_titles(docs: Path) -> list[str]:
    with docs.open() as f:
        return [json.loads(line)["title"] for line in f]


def typed(titles: list[str], n: int, max_len: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    for t in rng.sample(titles, min(n, len(titles))):
        for i in range(2, min(max_len, len(t)) + 1):
            p = t[:i]
            if p.strip():
                out.append(p)
    return out


def worst(ac: Autocomplete, titles: list[str], lengths: range, candidates: int) -> dict:
    """Per length, the most common title opening with the largest range."""
    out = {}
    for n in lengths:
        common = Counter(t[:n].lower() for t in titles if len(t) >= n).most_common(candidates)
        sized = [(len(ac.complete(p, len(ac), block_max=False)), p) for p, _ in common]
        size, prefix = max(sized)
        out[str(n)] = {"prefix": prefix, "range": size}
    return out


def paths(strings: list[str]) -> list[str]:
    return ["/suggest?" + urlencode({"q": s, "k": K}) for s in strings]


def warm_and_check(url: str, ac: Autocomplete, strings: list[str]) -> dict:
    wrong = 0
    t0 = time.perf_counter()
    with httpx.Client(base_url=url, timeout=30) as c:
        for s in dict.fromkeys(strings):
            got = c.get("/suggest", params={"q": s, "k": K}).json()["suggestions"]
            want = [{"text": t, "weight": w} for t, w in ac.complete(s, K)]
            wrong += got != want
    if wrong:
        raise SystemExit(f"{wrong} served answers differ from the in-process table")
    return {"strings": len(set(strings)), "wrong": wrong, "s": time.perf_counter() - t0}


def closed(url: str, ps: list[str], clients: int, args: argparse.Namespace) -> tuple[dict, list]:
    rng = random.Random(args.seed + clients)
    spec = {
        "kind": "closed",
        "addr": loadgen.addr(url),
        "addrs": [loadgen.addr(url)],
        "paths": ps,
        "sequence": [rng.randrange(len(ps)) for _ in range(loadgen.SEQUENCE_LEN)],
        "concurrency": clients,
        "warmup": args.warmup,
        "seconds": args.seconds,
    }
    out, cpu = loadgen.execute(spec, args.client_cpus)
    row = closed_summary(
        "suggest",
        K,
        clients,
        args.seconds,
        args.warmup,
        out["external_ms"],
        out["took_ms"],
        out["errors"],
        out["wall_s"],
        cpu,
    )
    ext = out["external_ms"]
    row["external_p999_ms"] = sorted(ext)[min(len(ext) - 1, round(0.999 * (len(ext) - 1)))]
    row = loadgen.generator_fields(row, args.client_cpus, 1, out.get("retries"))
    return row, [round(x, 4) for x in ext]


def open_row(url: str, ps: list[str], rate: float, args: argparse.Namespace) -> tuple[dict, list]:
    """Poisson arrivals at ``rate``; latency from each request's scheduled send
    time, so a queue in front of the server counts (``load.open_summary``)."""
    rng = random.Random(args.seed + int(rate))
    offsets = arrivals(rate, args.warmup + args.seconds, rng)
    spec = {
        "kind": "open",
        "addr": loadgen.addr(url),
        "paths": ps,
        "offsets": offsets,
        "picks": [rng.randrange(len(ps)) for _ in offsets],
        "warmup": args.warmup,
        "seconds": args.seconds,
        "max_in_flight": 512,
        "drain": 5.0,
    }
    out, cpu = loadgen.execute(spec, args.client_cpus)
    records = [(off, lat, status) for off, lat, status in out["records"]]
    row = open_summary(
        "suggest",
        K,
        rate,
        args.seconds,
        args.seed,
        512,
        records,
        out["finished_at"],
        out["send_lag_ms"],
        out["took_ms"],
        out["wall_s"],
        cpu,
    )
    ok = sorted(lat for _, lat, status in records if status == 200 and lat is not None)
    row["latency_p999_ms"] = ok[min(len(ok) - 1, round(0.999 * (len(ok) - 1)))] if ok else None
    row = loadgen.generator_fields(row, args.client_cpus, 1, out.get("retries"))
    return row, [round(x, 4) for x in ok]


def in_process(ac: Autocomplete, strings: list[str], rounds: int) -> dict:
    per = {s: [] for s in dict.fromkeys(strings)}
    for _ in range(rounds):
        for s in per:
            t0 = time.perf_counter_ns()
            ac.complete(s, K)
            per[s].append((time.perf_counter_ns() - t0) / 1e6)
    med = [statistics.median(v) for v in per.values()]
    return {"strings": len(per), "rounds": rounds, "median_per_string_ms": percentiles(med)}


# -- The frozen prediction's claims (results/suggest_served_prediction.json) --

DEMO_TABLE_SHA256 = "e3ff61d3402e87da338de0359b6d9c3f3b45e83d8a5489b084e10c7165d5ee84"


def closed_rows(r: dict, name: str, clients: int) -> list[dict]:
    return [x for x in r["rows"] if x["set"] == name and x["concurrency"] == clients]


def open_rows(r: dict, rate: float) -> list[dict]:
    return [x for x in r["open_rows"] if x["offered_qps"] == rate]


def values(r: dict) -> dict:
    """Every claim's measured value, from a run file alone."""

    def worst_p99(rows: list[dict], key: str) -> float | None:
        # None when the run has no such row: the claim then does not hold
        return max((x[key]["p99"] for x in rows), default=None)

    every = r["rows"] + r["open_rows"]
    return {
        "table_sha256": r["table"]["sha256"],
        "wrong_answers": sum(w["wrong"] for w in r["warm"].values()),
        "failed_requests": sum(x.get("errors", 0) for x in r["rows"])
        + sum(sum(x["failed"].values()) for x in r["open_rows"]),
        "typed_1_p99_ms": worst_p99(closed_rows(r, "typed", 1), "external_latency_ms"),
        "worst_1_p99_ms": worst_p99(closed_rows(r, "worst", 1), "external_latency_ms"),
        "typed_4_p99_ms": worst_p99(closed_rows(r, "typed", 4), "external_latency_ms"),
        "typed_4_qps": min((x["qps"] for x in closed_rows(r, "typed", 4)), default=None),
        "open_1000_p99_ms": worst_p99(open_rows(r, 1000), "latency_ms"),
        "open_2000_p99_ms": worst_p99(open_rows(r, 2000), "latency_ms"),
        "open_sustained": min((x["sustained_share"] for x in r["open_rows"]), default=None),
        "lookup_1_p99_ms": worst_p99(closed_rows(r, "typed", 1), "server_took_ms"),
        "blocks": len(every),
    }


CLAIMS: list[tuple[str, str, str, float | str]] = [
    # (name, value key, comparison, bound)
    ("table_is_the_demos", "table_sha256", "==", DEMO_TABLE_SHA256),
    ("no_wrong_answers", "wrong_answers", "==", 0),
    ("no_failed_requests", "failed_requests", "==", 0),
    ("target_one_client", "typed_1_p99_ms", "<", 10.0),
    ("one_client_under_1ms", "typed_1_p99_ms", "<", 1.0),
    ("largest_ranges_one_client", "worst_1_p99_ms", "<", 1.0),
    ("four_clients_p99", "typed_4_p99_ms", "<", 5.0),
    ("four_clients_qps", "typed_4_qps", ">=", 2500.0),
    ("target_at_1000_per_s", "open_1000_p99_ms", "<", 10.0),
    ("p99_at_2000_per_s", "open_2000_p99_ms", "<", 20.0),
    ("rates_sustained", "open_sustained", ">=", 0.999),
    ("lookup_is_small", "lookup_1_p99_ms", "<", 0.2),
]
DECISIVE = ["table_is_the_demos", "no_wrong_answers", "target_one_client", "target_at_1000_per_s"]


def score(r: dict) -> dict:
    v = values(r)
    ops = {"==": lambda a, b: a == b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b}
    claims = {
        name: {
            "value": v[key],
            "op": op,
            "bound": bound,
            "held": v[key] is not None and ops[op](v[key], bound),
        }
        for name, key, op, bound in CLAIMS
    }
    met = all(claims[n]["held"] for n in DECISIVE)
    return {
        "claims": claims,
        "held": sum(c["held"] for c in claims.values()),
        "of": len(claims),
        "decisive": DECISIVE,
        "row_met": met,
    }


def outcome(name: str = "suggest_served") -> Path:
    r = json.loads((RESULTS_DIR / f"{name}.json").read_text())
    path = RESULTS_DIR / f"{name}_outcome.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {k: v for k, v in old.items() if k in ("reading", "disclosures", "run")}
    out.update(score(r))
    path.write_text(json.dumps(out, indent=2) + "\n")
    return path


def main() -> None:
    import sys

    if sys.argv[1:2] == ["outcome"]:
        print(outcome(*sys.argv[2:3]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("data/demo"))
    ap.add_argument("--build", action="store_true", help="rebuild the table from data/arxiv")
    ap.add_argument("--papers", type=int, default=2_000_000)
    ap.add_argument("--titles", type=int, default=2000)
    ap.add_argument("--max-len", type=int, default=12)
    ap.add_argument("--worst-reps", type=int, default=50)
    ap.add_argument("--candidates", type=int, default=50)
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--rates", type=float, nargs="*", default=[500, 1000, 2000])
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--server-cpus", default=None)
    ap.add_argument("--client-cpus", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="suggest_served")
    args = ap.parse_args()

    payload: dict = {"machine": machine(), "args": {k: str(v) for k, v in vars(args).items()}}
    work = Path(tempfile.mkdtemp(prefix="suggest_served_"))
    if args.build:
        table = work / "autocomplete.bin"
        titles, payload["table"] = build_table(args.papers, table)
    else:
        table = args.dir / "autocomplete.bin"
        titles = read_titles(args.dir / "docs.jsonl")
        payload["table"] = {"bytes": table.stat().st_size, "sha256": sha256(table)}
    ac = Autocomplete.load(str(table))
    payload["table"]["entries_loaded"] = len(ac)

    sets = {"typed": typed(titles, args.titles, args.max_len, args.seed)}
    payload["worst"] = worst(ac, titles, range(2, 6), args.candidates)
    sets["worst"] = [w["prefix"] for w in payload["worst"].values()] * args.worst_reps
    del titles
    payload["sets"] = {k: {"strings": len(v), "distinct": len(set(v))} for k, v in sets.items()}

    raw: dict[str, list] = {}
    payload["rows"] = []
    with Procs(args.server_cpus) as procs:
        url = procs.start("search_engine.serve:app", {"SE_AUTOCOMPLETE": str(table)})
        payload["server_ready_s"] = wait_healthy(url)
        payload["warm"] = {k: warm_and_check(url, ac, v) for k, v in sets.items()}
        order = args.clients + args.clients[::-1]
        for block, c in enumerate(order):
            for name, strings in sets.items():
                pids = procs.pids()
                c0, t0 = proc_cpu_s(pids), time.perf_counter()
                row, ext = closed(url, paths(strings), c, args)
                c1 = proc_cpu_s(pids)
                row["server_cpu_s"] = None if c0 is None or c1 is None else c1 - c0
                row["server_cpu_ms_per_request"] = (
                    None
                    if row["server_cpu_s"] is None or not row["requests"]
                    else 1e3 * row["server_cpu_s"] / row["requests"]
                )
                row.update(set=name, block=block, wall_with_warmup_s=time.perf_counter() - t0)
                payload["rows"].append(row)
                raw[f"{block}:{name}:{c}"] = ext
                save(args.out, payload)
                print(
                    f"{name} c={c} block={block}: {row['qps']:.0f} q/s, "
                    f"p50 {row['external_latency_ms']['p50']:.3f} "
                    f"p99 {row['external_latency_ms']['p99']:.3f} "
                    f"p99.9 {row['external_p999_ms']:.3f} ms, errors {row['errors']}",
                    flush=True,
                )
        payload["open_rows"] = []
        for block, rate in enumerate(args.rates + args.rates[::-1]):
            pids = procs.pids()
            c0 = proc_cpu_s(pids)
            row, ok = open_row(url, paths(sets["typed"]), rate, args)
            c1 = proc_cpu_s(pids)
            row["server_cpu_s"] = None if c0 is None or c1 is None else c1 - c0
            row.update(set="typed", block=block)
            payload["open_rows"].append(row)
            raw[f"open:{block}:typed:{rate:g}"] = ok
            save(args.out, payload)
            lat = row["latency_ms"] or {}
            print(
                f"open typed {rate:g}/s block={block}: achieved {row['achieved_qps']:.0f}, "
                f"p50 {lat.get('p50', float('nan')):.3f} p99 {lat.get('p99', float('nan')):.3f} "
                f"p99.9 {row['latency_p999_ms'] or float('nan'):.3f} ms, failed {row['failed']}",
                flush=True,
            )
    payload["in_process"] = {k: in_process(ac, v, args.rounds) for k, v in sets.items()}
    payload["machine_after"] = machine()
    save(args.out, payload)
    with gzip.open(RESULTS_DIR / f"{args.out}_raw.json.gz", "wt") as f:
        json.dump(raw, f)


if __name__ == "__main__":
    main()
