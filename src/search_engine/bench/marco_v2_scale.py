"""One index over the first 50,000,000 passages of MS MARCO v2, built in bounded memory.

MS MARCO v2 passage is 138,364,198 passages in 70 gzipped JSON-lines files
(``msmarco_passage_00.gz`` to ``_69.gz``) inside one 21.8 GB tar. The run
indexes a prefix fixed by rule: the passages in file order and line order, the
first ``--limit`` of them. Each file is fetched by its own byte range of the
tar (the member table is read from the tar's headers), so the rest of the tar
is never downloaded.

Scored on the dev and dev2 queries with at least one judged passage in the
prefix, against the judged passages in the prefix: MRR@100, R@100 and R@1000
as trec_eval computes them (mean over queries; recall is the share of a
query's judged passages in its first k results). The JSON is saved after
every phase and copied to ``SE_KEEP_DIR`` or ``OUT``.

MS MARCO's terms allow non-commercial research use only. No passage text and
no index leaves the run: the results hold counts, times and passage ids.

    uv run python -m search_engine.bench.marco_v2_scale --out marco_v2_scale
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import shutil
import sys
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex
from search_engine.bench.evaluator_ab import keep
from search_engine.bench.index_scale import (
    build_in_parts_and_save,
    disk,
    memory,
    phase,
    query_time,
)
from search_engine.bench.tie_orders import (
    PID_PREFIX,
    anserini_order,
    kept_hits,
    short_pid,
    short_score,
)
from search_engine.bench.util import machine, run_commit
from search_engine.evaluation import trec_order

BASE = "https://msmarco.z22.web.core.windows.net/msmarcoranking/"
TAR_URL = BASE + "msmarco_v2_passage.tar"
SETS = {
    "dev": ("passv2_dev_queries.tsv", "passv2_dev_qrels.tsv"),
    "dev2": ("passv2_dev2_queries.tsv", "passv2_dev2_qrels.tsv"),
}
DATA_DIR = Path("data/msmarco_v2")
CHUNK = 8 << 20
DEPTHS = (100, 1000)


def chunks(src: str | Path, offset: int, size: int) -> Iterator[bytes]:
    """``size`` bytes of ``src`` from ``offset``: an HTTP range of a URL, or a
    slice of a local file (the tests' tar)."""
    if isinstance(src, Path):
        with src.open("rb") as f:
            f.seek(offset)
            left = size
            while left:
                b = f.read(min(CHUNK, left))
                if not b:
                    raise OSError(f"{src} ends {left} bytes early")
                left -= len(b)
                yield b
        return
    req = urllib.request.Request(src, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206 and not (offset == 0 and r.status == 200):
            raise OSError(f"range request answered {r.status}")
        left = size
        while left:
            b = r.read(min(CHUNK, left))
            if not b:
                raise OSError(f"{src} range ends {left} bytes early")
            left -= len(b)
            yield b


def members(src: str | Path) -> list[dict[str, Any]]:
    """The tar's regular files in order: name, where the data starts, size.
    Read from the 512-byte headers alone."""
    out, off = [], 0
    while True:
        h = b"".join(chunks(src, off, 512))
        if h == b"\0" * 512:
            return out
        name = h[:100].rstrip(b"\0").decode()
        size = int(h[124:136].rstrip(b"\0 ").decode() or "0", 8)
        if h[156:157] in (b"0", b"\0"):
            out.append({"name": name.rsplit("/", 1)[-1], "offset": off + 512, "size": size})
        off += 512 + (size + 511) // 512 * 512


def fetch_member(src: str | Path, m: dict[str, Any], dest: Path, tries: int = 3) -> Path:
    """One member to ``dest`` through a temporary name, its size checked; a
    cut download is retried, then raised."""
    if dest.exists() and dest.stat().st_size == m["size"]:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with tmp.open("wb") as f:
                for b in chunks(src, m["offset"], m["size"]):
                    f.write(b)
            if tmp.stat().st_size != m["size"]:
                raise OSError(f"{dest.name}: {tmp.stat().st_size} of {m['size']} bytes")
            tmp.replace(dest)
            return dest
        except OSError as e:
            print(f"fetch {dest.name} attempt {attempt}: {e}", file=sys.stderr, flush=True)
            if attempt == tries:
                raise
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def iter_passages(
    paths: Iterator[Path], limit: int, counts: dict[str, int]
) -> Iterator[tuple[str, str]]:
    """(pid, passage) in file and line order, the first ``limit`` (0: all).
    ``counts`` gets each file's number of passages read."""
    n = 0
    for path in paths:
        counts[path.name] = 0
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if limit and n >= limit:
                    return
                rec = json.loads(line)
                counts[path.name] += 1
                n += 1
                yield rec["pid"], rec["passage"]


def load_queries(path: Path) -> dict[str, str]:
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            qid, text = line.rstrip("\n").split("\t", 1)
            out[qid] = text
    return out


def load_qrels(path: Path) -> dict[str, set[str]]:
    """Judged passages with relevance above 0, by query."""
    out: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            qid, _, pid, rel = line.split()
            if int(rel) > 0:
                out.setdefault(qid, set()).add(pid)
    return out


def per_query(hits: list[str], rel: set[str]) -> dict[str, float]:
    """trec_eval's recip_rank cut at 100 and recall at 100 and 1000."""
    rr = next((1.0 / r for r, pid in enumerate(hits[:100], 1) if pid in rel), 0.0)
    out = {"rr100": rr}
    for k in DEPTHS:
        out[f"r{k}"] = len(rel.intersection(hits[:k])) / len(rel)
    return out


def means(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = ("rr100", *(f"r{k}" for k in DEPTHS))
    return {k: sum(r[k] for r in rows) / len(rows) if rows else 0.0 for k in keys}


ORDERS = ("trec", "anserini")
NORMS = ("exact", "lucene")


def score_arms(
    ix: InvertedIndex,
    searched: dict[str, tuple[list[str], dict[str, set[str]], list[Any]]],
    texts: dict[str, list[str]],
    args: argparse.Namespace,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Score every set under each length norm and each tie order: the exact
    lengths reuse the hits already searched; Lucene's one-byte norms search
    again on the same index. Returns the means, the per-query values and the
    hits kept per query (the top ``keep_hits`` and every hit within
    ``hit_margin`` of the last of them, so a later re-sort needs no rebuild)."""
    means_out: dict[str, Any] = {}
    per_query_out: dict[str, Any] = {}
    hits_out: dict[str, Any] = {}
    depth = max(DEPTHS)
    for norms in NORMS:
        ix.lucene_norms = norms == "lucene"
        hits_out[norms] = {}
        for name, (kept, judged, exact_found) in searched.items():
            if norms == "exact":
                found = exact_found
            else:
                found, payload["phases"][f"search_{name}_lucene_norms"] = phase(
                    lambda name=name: ix.search_batch(texts[name], k=depth)
                )
            for order in ORDERS:
                sort = trec_order if order == "trec" else lambda h: anserini_order(h, args.k1)
                rows = [
                    per_query([pid for pid, _s in sort(h)], judged[q])
                    for q, h in zip(kept, found, strict=True)
                ]
                arm = f"{norms}_{order}"
                means_out.setdefault(arm, {})[name] = {"kept": len(kept), **means(rows)}
                per_query_out.setdefault(arm, {})[name] = (
                    {k: [r[k] for r in rows] for k in rows[0]} if rows else {}
                )
            kept_lists = [kept_hits(h, args.keep_hits, args.hit_margin) for h in found]
            hits_out[norms][name] = {
                "qid": kept,
                "pid": [[short_pid(pid) for pid, _s in h] for h in kept_lists],
                "score": [[short_score(s) for _pid, s in h] for h in kept_lists],
            }
    ix.lucene_norms = False
    hits_out["pid_prefix"] = PID_PREFIX
    return means_out, per_query_out, hits_out


def run(args: argparse.Namespace) -> dict[str, Any]:
    data = args.data_root
    index_dir = args.index_dir or data.parent / "indexes"
    watched = [p for p in (Path("/"), Path("/mnt"), Path.cwd()) if p.exists()]
    watched += [data, index_dir]
    src: str | Path = args.tar or TAR_URL
    payload: dict[str, Any] = {
        "phase": "start",
        "bench": "marco_v2_scale",
        "limit": args.limit or None,
        "part_docs": args.part_docs,
        "bm25": {"k1": args.k1, "b": args.b},
        "where": os.environ.get("SE_WHERE", "local"),
        "argv": sys.argv[1:],
        "machine": machine(),
        **run_commit(),
        "disk": {"start": disk(watched)},
        "memory": {"start": memory()},
        "phases": {},
    }
    keep(args.out, payload)

    # --- the member table, the first files, the queries and judgments ---
    t0 = time.perf_counter()
    table = members(src)
    files = [m for m in table if m["name"].endswith(".gz")]
    first = files[: args.prefetch]
    with ThreadPoolExecutor(args.fetch_threads) as pool:
        list(pool.map(lambda m: fetch_member(src, m, data / m["name"]), first))
    sets = {}
    for name, (qf, rf) in SETS.items():
        local = args.queries_dir
        paths = []
        for f in (qf, rf):
            p = (local or data) / f
            if not p.exists():
                urllib.request.urlretrieve(BASE + f, p.with_name(f + ".part"))
                p.with_name(f + ".part").replace(p)
            paths.append(p)
        sets[name] = (load_queries(paths[0]), load_qrels(paths[1]))
    payload["corpus"] = {
        "tar": str(src),
        "tar_files": len(files),
        "prefetched": [m["name"] for m in first],
        "prefetched_gz_bytes": sum(m["size"] for m in first),
        "download_s": time.perf_counter() - t0,
    }
    payload["disk"]["after_download"] = disk(watched)
    payload["phase"] = "corpus"
    keep(args.out, payload)

    # --- build in parts, merge; files past the prefetched ones are fetched as reached ---
    index_dir.mkdir(parents=True, exist_ok=True)
    path = index_dir / f"{args.out}.idx"
    counts: dict[str, int] = {}
    late: list[dict[str, Any]] = []

    def paths() -> Iterator[Path]:
        for m in files:
            dest = data / m["name"]
            if not dest.exists():
                t = time.perf_counter()
                fetch_member(src, m, dest)
                late.append(
                    {"name": m["name"], "gz_bytes": m["size"], "s": time.perf_counter() - t}
                )
            yield dest

    last: list[str] = []

    def source() -> Iterator[tuple[str, str]]:
        for pid, text in iter_passages(paths(), args.limit, counts):
            if not last:
                last.append(pid)
            last[-1] = pid
            yield pid, text

    build_in_parts_and_save(args, source, path, payload, watched)
    payload["corpus"].update(
        {
            "passages_by_file": counts,
            "fetched_during_build": late,
            "fetched_during_build_s": sum(x["s"] for x in late),
            "last_pid": last[0] if last else None,
        }
    )
    keep(args.out, payload)

    # --- load (memory-mapped), keep the queries with a judged passage in the index ---
    gc.collect()
    ix, payload["phases"]["load"] = phase(lambda: InvertedIndex.load(str(path), args.k1, args.b))
    payload["loaded"] = {"is_mapped": ix.is_mapped, "is_packed": ix.is_packed}
    payload["loaded"]["heap_bytes"] = ix.heap_bytes
    scored: dict[str, Any] = {}
    raw: dict[str, Any] = {}
    depth = max(DEPTHS)
    timing_texts: list[str] = []
    searched: dict[str, tuple[list[str], dict[str, set[str]], list[Any]]] = {}
    for name, (queries, qrels) in sets.items():
        judged = {q: {p for p in ps if ix.contains(p)} for q, ps in qrels.items() if q in queries}
        kept = sorted((q for q, ps in judged.items() if ps), key=int)
        if args.max_queries:
            kept = kept[: args.max_queries]
        found, payload["phases"][f"search_{name}"] = phase(
            lambda kept=kept, queries=queries: ix.search_batch([queries[q] for q in kept], k=depth)
        )
        # trec_eval ranks equal scores by passage id, highest first; duplicate
        # passages tie, so the hits are put in its order before scoring
        searched[name] = (kept, judged, found)
        ordered = [trec_order(h) for h in found]
        rows = [
            per_query([pid for pid, _s in h], judged[q]) for q, h in zip(kept, ordered, strict=True)
        ]
        scored[name] = {
            "queries": len(queries),
            "judged_queries": len(qrels),
            "kept": len(kept),
            "judged_passages": sum(len(ps) for ps in qrels.values()),
            "judged_passages_in_index": sum(len(judged[q]) for q in kept),
            "queries_with_fewer_hits": sum(len(h) < depth for h in found),
            "queries_reordered_by_ties": sum(
                list(o) != list(h) for o, h in zip(ordered, found, strict=True)
            ),
            **means(rows),
        }
        raw[name] = {"qid": kept, **{k: [r[k] for r in rows] for k in rows[0]}} if rows else {}
        if name == "dev":
            timing_texts = [queries[q] for q in kept[: args.time_queries]]
    payload["retrieval"] = {"depth": depth, **scored}
    payload["memory"]["after_search"] = memory()
    payload["phase"] = "retrieval"
    keep(args.out, payload, raw)

    # --- the arms: both tie orders, with exact lengths and with Lucene's norms ---
    if args.arms:
        texts = {name: [qs[q] for q in searched[name][0]] for name, (qs, _r) in sets.items()}
        payload["arms"], raw["arms"], raw["hits"] = score_arms(ix, searched, texts, args, payload)
        payload["phase"] = "arms"
        keep(args.out, payload, raw)

    # --- one-thread query time on the first kept dev queries ---
    payload["query_time"] = {
        f"k{k}": query_time(ix, timing_texts, k, args.rounds) for k in args.time_k
    }
    payload["memory"]["end"] = memory()
    if args.drop_index:
        path.unlink()
    if args.drop_corpus:  # the fetched copies, also when they came from a local tar
        shutil.rmtree(data, ignore_errors=True)
    payload["disk"]["end"] = disk(watched)
    payload["phase"] = "done"
    keep(args.out, payload, raw)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="results/<out>.json")
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--index-dir", type=Path, default=None, help="default: <data-root>/../indexes")
    ap.add_argument("--tar", type=Path, default=None, help="a local tar instead of the URL")
    ap.add_argument("--queries-dir", type=Path, default=None, help="local query and qrels files")
    ap.add_argument("--limit", type=int, default=50_000_000)
    ap.add_argument("--prefetch", type=int, default=26, help="files fetched before the build")
    ap.add_argument("--fetch-threads", type=int, default=4)
    ap.add_argument("--part-docs", type=int, default=500_000)
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--time-queries", type=int, default=1000)
    ap.add_argument("--time-k", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--drop-index", action="store_true")
    ap.add_argument("--drop-corpus", action="store_true", help="delete the fetched files")
    ap.add_argument(
        "--arms",
        action="store_true",
        help="also score Anserini's tie order and Lucene's one-byte norms, and keep the top hits",
    )
    ap.add_argument("--keep-hits", type=int, default=100, help="hits kept per query and norm")
    ap.add_argument("--hit-margin", type=float, default=0.01, help="also keep hits this close")
    args = ap.parse_args()
    out = run(args)
    b, ix, r = out["build_summary"], out["index"], out["retrieval"]
    print(
        f"{ix['docs']} passages, {ix['postings']} postings, file {ix['file_bytes']} bytes; "
        f"{b['parts']} parts, build {b['add_build_save_s']:.1f} s, "
        f"peak {b['peak_rss_bytes'] / 2**30:.2f} GiB; "
        + "; ".join(
            f"{n}: {r[n]['kept']} queries, MRR@100 {r[n]['rr100']:.4f}, R@1000 {r[n]['r1000']:.4f}"
            for n in SETS
        )
    )


if __name__ == "__main__":
    main()
