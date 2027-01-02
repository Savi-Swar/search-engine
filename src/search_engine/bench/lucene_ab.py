"""Lucene (Anserini 2.4.0, Lucene 10.5.0) against this engine on one machine:
index build time and one-thread query latency, with rankings checked.

    uv run python -m search_engine.bench.lucene_ab run --dataset nq --out lucene_ab_nq_smoke

Phases, each saved before the next starts (``results/<out>.json``, raw
per-query series in ``<out>_raw.json.gz``, both through ``write_atomic``):

* ``setup``: the Anserini fatjar is fetched and checked against its pinned
  sha256, ``bench/lucene/LuceneTimer.java`` is compiled against it.
* ``--dataset msmarco-v2 --v2-limit N``: MS MARCO v2's first N passages in
  file order (``marco_v2_scale``'s reader, each tar member fetched by byte
  range and deleted once read), and the dev and dev2 queries with a judged
  passage among them (ids prefixed ``dev:`` and ``dev2:``); with
  ``--ours-format packed`` ours queries the merged file as built (a raw file
  of 50M passages would not fit a runner's memory).
* ``split``: the BEIR corpus is written as ``--files`` JSON-lines files of
  ``{"id", "contents"}`` (contents = ``beir.iter_corpus``'s ``title + " " +
  text``), contiguous in corpus order. Both engines read these files, so the
  input is the same bytes; Anserini's ``JsonCollection`` splits its work by
  file, ours gives each worker a contiguous run of files.
* ``build``: in the order of ``--build-order`` (default A1 O1 O4 A4 A4 O4 O1
  A1: every arm twice, each in both positions). ``A<t>`` is
  ``IndexCollection -threads t`` without ``-optimize`` (Anserini's faster
  build), wall time of the whole JVM; ``O<t>`` is ``t`` spawned workers that
  each build their files as packed parts (``parts.write_parts``), then
  ``InvertedIndex.merge_files`` over every part in order, wall time from the
  first worker's start to the merged file. Both end with a searchable index on
  local disk. Each build deletes the previous one of its engine first. No build
  is pinned: both see every vCPU; the process pins itself (``--cpu``) only
  after the builds, for the queries.
* ``optimize``: the last Anserini index is force-merged to one segment
  (``LuceneTimer merge``, the codec it was written with), as ``-optimize``
  would; timed and reported apart from the build.
* ``convert``: our last (packed) file is rewritten raw (``unpack`` + ``save``),
  timed and reported apart; the queries run on the raw file, our faster format.
* ``analyzer``: every document and query run through Lucene's analyzer
  (``LuceneTimer analyze``) and ours; the ids of documents whose token
  streams differ, and the terms whose document frequency can differ (a token
  one side has more of in some document), are kept for ``rank``.
* ``rank``: every query's top ``k`` from both engines (warm, untimed),
  compared by ``compare_hits``; each query that is not identical with
  agreeing scores is checked by ``attribute``: it is attributed to the
  analyzers when a document in either list has a differing token stream or
  a query term's document frequency can differ.
* ``warm``: untimed passes of every query on each engine, ``--warm`` passes
  or as many as it takes to run ``--warm-min`` queries on each (the JIT's
  warm-up on a small query set), whichever is more (``warm_passes``).
* ``paired``: ``--rounds`` rounds; in each, every query runs Lucene, ours,
  ours, Lucene.
* ``blocks``: ``--rounds`` rounds; in each, four whole passes, Lucene, ours,
  ours, Lucene.
* ``quality`` (``msmarco`` only): MRR@10 and R@1000 of our index with exact
  lengths and with Lucene's norms over the dev queries, ranked as trec_eval
  ranks ties, the row README's correction says is rerun with the fixed norms.

Timed span, both engines: query string to top ``k``, on one thread.
Lucene: ``BagOfWordsQueryGenerator`` over Anserini's default English analyzer,
then ``IndexSearcher.search(query, k)`` with ``BM25Similarity(k1, b)``
(``System.nanoTime`` in ``LuceneTimer``). Ours: ``profile_batch([q], k)``
(Rust's own clock), ``lucene_norms`` on (the same scores as Lucene), the norm
table and prefetch 8 (the ``maxscore+nt+pf8`` baseline). Turning internal ids
into collection ids is outside both timers. On Linux this process (ours) is
pinned to ``--cpu`` and the JVM to ``--cpu`` and ``--jvm-cpu`` (its JIT and
collector get a vCPU of their own); the topology is recorded.

The MS MARCO terms hold: no passage text and no index leaves the machine; the
files written hold times, counts and hit ids.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex
from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.util import (
    REPO_ROOT,
    RESULTS_DIR,
    lscpu_topology,
    machine,
    run_commit,
    write_atomic,
)
from search_engine.evaluation import mrr_at_k, recall_at_k

ANSERINI = {
    "version": "2.4.0",
    "lucene": "10.5.0",
    "url": "https://repo1.maven.org/maven2/io/anserini/anserini/2.4.0/anserini-2.4.0-fatjar.jar",
    "bytes": 117_264_821,
    "sha256": "f08cb2f36401899e59288620328a5f258b990bf9488ed11134ab4434633d7d90",
}
TIMER_SRC = REPO_ROOT / "bench" / "lucene" / "LuceneTimer.java"
K1, B = 0.9, 0.4
TIE_REL = 1e-5  # adjacent scores this close are one tie group
SCORE_REL = 1e-4  # the same document's two scores must agree this closely
DEFAULT_ORDER = "A1 O1 O4 A4 A4 O4 O1 A1"


def build_order(text: str) -> str:
    """``--build-order`` with commas or spaces between arms, as one string
    with single spaces: a comma list survives an unquoted ``$(...)`` in a
    shell command, and the recorded config is the same either way."""
    return " ".join(text.replace(",", " ").split())


# ---------------------------------------------------------------- comparison


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-30)


def tie_groups(scores: list[float]) -> list[tuple[int, int]]:
    """[start, end) runs of adjacent scores within ``TIE_REL`` of their
    neighbour, in rank order."""
    groups, start = [], 0
    for i in range(1, len(scores) + 1):
        if i == len(scores) or rel(scores[i - 1], scores[i]) > TIE_REL:
            groups.append((start, i))
            start = i
    return groups


def compare_hits(
    lucene: list[tuple[str, float]], ours: list[tuple[str, float]], k: int
) -> dict[str, Any]:
    """One query's verdict. ``ours`` scores are already divided by k1 + 1.
    ``identical``: the same ids in the same order. ``tie_only``: the lists
    differ only inside tie groups (each group holds the same ids on both
    sides; the last group may run past k, so where it reaches position k it
    only needs the same scores). Otherwise ``mismatch``, with the first
    differing position. ``max_rel`` is the largest relative score difference
    of a document in both lists; ``score_ok`` that it is within SCORE_REL and
    that the score at each position agrees within SCORE_REL."""
    li, oi = [d for d, _ in lucene], [d for d, _ in ours]
    ls, os_ = [s for _, s in lucene], [s for _, s in ours]
    common = dict(ours)
    max_rel = max((rel(s, common[d]) for d, s in lucene if d in common), default=0.0)
    pos_ok = len(ls) == len(os_) and all(
        rel(a, b) <= SCORE_REL for a, b in zip(ls, os_, strict=True)
    )
    out: dict[str, Any] = {"max_rel": max_rel, "score_ok": max_rel <= SCORE_REL and pos_ok}
    if li == oi:
        return {**out, "verdict": "identical"}
    first = next(
        (i for i, (a, b) in enumerate(zip(li, oi, strict=False)) if a != b), min(len(li), len(oi))
    )
    if len(li) != len(oi) or not pos_ok:
        return {**out, "verdict": "mismatch", "first": first}
    for start, end in tie_groups(ls):
        if set(li[start:end]) == set(oi[start:end]):
            continue
        if end == len(li) and len(li) == k:  # the group at the cut may run past k
            continue
        return {**out, "verdict": "mismatch", "first": first}
    return {**out, "verdict": "tie_only", "first": first}


def ranking_summary(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(verdicts)
    count = {
        v: sum(x["verdict"] == v for x in verdicts) for v in ("identical", "tie_only", "mismatch")
    }
    return {
        "queries": n,
        **count,
        "score_not_ok": sum(not x["score_ok"] for x in verdicts),
        "max_rel": max((x["max_rel"] for x in verdicts), default=0.0),
    }


def attribute(
    lucene: list[tuple[str, float]],
    ours: list[tuple[str, float]],
    query_terms: list[str],
    diff_docs: set[str],
    diff_terms: set[str],
) -> dict[str, Any]:
    """Why a query's two lists may disagree: documents in either list whose
    token streams differ, and query terms whose document frequency can
    differ. ``attributed`` when either is non-empty."""
    docs = sorted(({d for d, _ in lucene} | {d for d, _ in ours}) & diff_docs)
    terms = sorted(set(query_terms) & diff_terms)
    return {"docs": docs, "terms": terms, "attributed": bool(docs or terms)}


def flagged(v: dict[str, Any]) -> bool:
    """A verdict the ranking rules do not accept: a mismatch, or a score
    outside SCORE_REL (tie-only lists are accepted)."""
    return v["verdict"] == "mismatch" or not v["score_ok"]


def lucene_stats(jar: Path, classes: Path, index: Path) -> dict[str, Any]:
    out = subprocess.run(
        [
            java_bin("java"),
            "-cp",
            f"{jar}{os.pathsep}{classes}",
            "LuceneTimer",
            "stats",
            str(index),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    if not out or out[0] != "stats":
        raise SystemExit(f"LuceneTimer stats: {out}")
    bits = int(out[4], 16)
    return {
        "max_doc": int(out[1]),
        "doc_count": int(out[2]),
        "sum_total_term_freq": int(out[3]),
        "avgdl_bits": bits,
        "avgdl": struct.unpack("<f", struct.pack("<I", bits))[0],
    }


def set_header_avgdl(path: Path, bits: int) -> int:
    """Write ``bits`` as the f32 avgdl of a version-2/3 index file (bytes
    8..12) and return the bits it replaces."""
    with open(path, "r+b") as f:
        f.seek(8)
        old = struct.unpack("<I", f.read(4))[0]
        f.seek(8)
        f.write(struct.pack("<I", bits))
    return old


def avgdl_summary(built: list[dict[str, Any]], patched: list[dict[str, Any]]) -> dict[str, Any]:
    """Every query the rules flag as built is cleared by Lucene's avgdl,
    attributed to a token stream, or unexplained. ``patched`` verdicts carry
    the same ``why`` as their built ones (attribution is per query)."""
    out = {"flagged_built": 0, "cleared_by_avgdl": 0, "token_attributed": 0, "unexplained": 0}
    for b, p in zip(built, patched, strict=True):
        if flagged(p):
            out["token_attributed" if p["why"]["attributed"] else "unexplained"] += 1
        if flagged(b):
            out["flagged_built"] += 1
            out["cleared_by_avgdl"] += not flagged(p)
    out["flagged_patched"] = out["token_attributed"] + out["unexplained"]
    return out


def attribution_summary(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    flagged = [v for v in verdicts if v["verdict"] != "identical" or not v["score_ok"]]
    unexplained = [v for v in flagged if v["verdict"] == "mismatch" or not v["score_ok"]]
    return {
        "flagged": len(flagged),
        "mismatch_or_score": len(unexplained),
        "attributed": sum(v["why"]["attributed"] for v in unexplained),
        "not_attributed": sum(not v["why"]["attributed"] for v in unexplained),
    }


def compare_analyzers(
    jar: Path, classes: Path, items, analyze_ours
) -> tuple[dict[str, Any], set[str], set[str]]:
    """``items`` yields (id, text). Lucene's tokens come from one JVM fed on
    a thread, so neither pipe fills."""
    import collections
    import threading

    proc = subprocess.Popen(
        [java_bin("java"), "-cp", f"{jar}{os.pathsep}{classes}", "LuceneTimer", "analyze"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1 << 16,
    )
    ids: list[str] = []
    texts: list[str] = []
    lock = threading.Condition()

    def feed():
        for doc_id, text in items:
            line = " ".join(text.split())
            with lock:
                ids.append(doc_id)
                texts.append(line)
            proc.stdin.write(line + "\n")
        proc.stdin.close()

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    n = 0
    diff_docs: set[str] = set()
    only_l: collections.Counter = collections.Counter()
    only_o: collections.Counter = collections.Counter()
    lens: collections.Counter = collections.Counter()
    for out in proc.stdout:
        with lock:
            doc_id, text = ids[n], texts[n]
            ids[n] = texts[n] = None  # type: ignore[call-overload]
        n += 1
        lt = [x for x in out.rstrip("\n").split("\u0001") if x]
        ot = analyze_ours(text)
        if lt != ot:
            diff_docs.add(doc_id)
            lens[len(lt) - len(ot)] += 1
            cl, co = collections.Counter(lt), collections.Counter(ot)
            only_l.update((cl - co).elements())
            only_o.update((co - cl).elements())
    writer.join()
    if proc.wait() != 0 or n != len(ids):
        raise SystemExit(f"LuceneTimer analyze failed after {n} of {len(ids)} lines")
    summary = {
        "n": n,
        "differ": len(diff_docs),
        "length_lucene_minus_ours": sorted(lens.items()),
        "only_lucene_top": only_l.most_common(30),
        "only_ours_top": only_o.most_common(30),
    }
    return summary, diff_docs, set(only_l) | set(only_o)


# ---------------------------------------------------------------- timing summary


def p99(xs: list[float]) -> float:
    """The 99th percentile as numpy's default (linear between order statistics)."""
    s = sorted(xs)
    h = (len(s) - 1) * 0.99
    lo = math.floor(h)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (h - lo)


def per_query(rounds: list[list[list[int]]]) -> list[float]:
    """rounds[r][q] = that query's reps (ns) in round r: mean of the reps in a
    round, then the median over rounds."""
    nq = len(rounds[0])
    return [statistics.median(sum(r[q]) / len(r[q]) for r in rounds) for q in range(nq)]


def timing_summary(lucene: list[float], ours: list[float]) -> dict[str, Any]:
    ml, mo = statistics.fmean(lucene), statistics.fmean(ours)
    pl, po = p99(lucene), p99(ours)
    return {
        "lucene_mean_ms": ml / 1e6,
        "ours_mean_ms": mo / 1e6,
        "lucene_p99_ms": pl / 1e6,
        "ours_p99_ms": po / 1e6,
        "mean_ratio": ml / mo,  # Lucene's time over ours: above 1, ours is faster
        "p99_ratio": pl / po,
        "lucene_p50_ms": statistics.median(lucene) / 1e6,
        "ours_p50_ms": statistics.median(ours) / 1e6,
    }


# ---------------------------------------------------------------- environment


def java_bin(name: str) -> str:
    for var in ("JAVA_HOME_21_X64", "JAVA_HOME_21_ARM64", "JAVA_HOME"):
        home = os.environ.get(var)
        if home and (Path(home) / "bin" / name).exists():
            return str(Path(home) / "bin" / name)
    brew = Path("/opt/homebrew/opt/openjdk@21/bin") / name
    return str(brew) if brew.exists() else name


def fetch_jar(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    jar = cache / f"anserini-{ANSERINI['version']}-fatjar.jar"
    if not jar.exists():
        tmp = jar.with_suffix(".part")
        urllib.request.urlretrieve(ANSERINI["url"], tmp)
        tmp.rename(jar)
    digest = hashlib.sha256(jar.read_bytes()).hexdigest()
    if digest != ANSERINI["sha256"] or jar.stat().st_size != ANSERINI["bytes"]:
        raise SystemExit(f"{jar}: sha256 {digest}, {jar.stat().st_size} bytes: not the pinned jar")
    return jar


def compile_timer(jar: Path, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [java_bin("javac"), "-proc:none", "-cp", str(jar), "-d", str(out), str(TIMER_SRC)],
        check=True,
    )
    return out


def java_version() -> str:
    r = subprocess.run([java_bin("java"), "-version"], capture_output=True, text=True)
    return (r.stderr or r.stdout).strip().splitlines()[0]


def taskset(cpus: str | None) -> list[str]:
    return ["taskset", "-c", cpus] if cpus and shutil.which("taskset") else []


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


# ---------------------------------------------------------------- input


def split_corpus(d: Path, files: int, out: Path) -> dict[str, Any]:
    """The corpus as ``files`` contiguous JSON-lines files of id and contents."""
    out.mkdir(parents=True, exist_ok=True)
    with open(d / "corpus.jsonl", encoding="utf-8") as f:
        total = sum(1 for _ in f)
    per = -(-total // files)
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        handles = [
            stack.enter_context(open(out / f"docs{i:02d}.jsonl", "w", encoding="utf-8"))
            for i in range(files)
        ]
        for n, (doc_id, text) in enumerate(iter_corpus(d)):
            handles[n // per].write(json.dumps({"id": doc_id, "contents": text}) + "\n")
    paths = sorted(out.glob("docs*.jsonl"))
    return {
        "docs": total,
        "files": len(paths),
        "bytes": sum(p.stat().st_size for p in paths),
        "split_s": time.perf_counter() - t0,
    }


def split_v2(limit: int, files: int, out: Path, data: Path, judged: set[str]) -> dict[str, Any]:
    """MS MARCO v2's first ``limit`` passages in file and line order (as
    marco_v2_scale reads them), as ``files`` contiguous JSON-lines files.
    Each tar member is fetched by its byte range when reached and deleted
    once read; ``judged`` is reduced in place to the judged passages seen."""
    from search_engine.bench import marco_v2_scale as mv

    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    table = [m for m in mv.members(mv.TAR_URL) if m["name"].endswith(".gz")]
    per = -(-limit // files)
    seen: set[str] = set()
    counts: dict[str, int] = {}
    t0 = time.perf_counter()

    def paths():
        for m in table:
            dest = mv.fetch_member(mv.TAR_URL, m, data / m["name"])
            yield dest
            dest.unlink(missing_ok=True)

    n = 0
    with contextlib.ExitStack() as stack:
        handles = [
            stack.enter_context(open(out / f"docs{i:02d}.jsonl", "w", encoding="utf-8"))
            for i in range(files)
        ]
        for pid, text in mv.iter_passages(paths(), limit, counts):
            handles[n // per].write(json.dumps({"id": pid, "contents": text}) + "\n")
            if pid in judged:
                seen.add(pid)
            n += 1
    judged &= seen
    paths_ = sorted(out.glob("docs*.jsonl"))
    return {
        "docs": n,
        "files": len(paths_),
        "bytes": sum(p.stat().st_size for p in paths_),
        "tar_members_read": len(counts),
        "split_s": time.perf_counter() - t0,
    }


def v2_queries(data: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    """dev and dev2 queries and judged passages, query ids prefixed by set."""
    from search_engine.bench import marco_v2_scale as mv

    queries: dict[str, str] = {}
    qrels: dict[str, set[str]] = {}
    data.mkdir(parents=True, exist_ok=True)
    for name, (qf, rf) in mv.SETS.items():
        for f in (qf, rf):
            if not (data / f).exists():
                urllib.request.urlretrieve(mv.BASE + f, data / (f + ".part"))
                (data / (f + ".part")).replace(data / f)
        for qid, text in mv.load_queries(data / qf).items():
            queries[f"{name}:{qid}"] = text
        for qid, pids in mv.load_qrels(data / rf).items():
            qrels[f"{name}:{qid}"] = pids
    return queries, qrels


def read_files(paths: list[Path]):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                yield d["id"], d["contents"]


# ---------------------------------------------------------------- builds


def build_anserini(jar: Path, inputs: Path, index: Path, threads: int, cpus: str | None) -> dict:
    shutil.rmtree(index, ignore_errors=True)
    cmd = [
        *taskset(cpus),
        java_bin("java"),
        "-Xms8g",
        "-Xmx8g",
        "--add-modules",
        "jdk.incubator.vector",
        "-cp",
        str(jar),
        "io.anserini.index.IndexCollection",
        "-collection",
        "JsonCollection",
        "-generator",
        "DefaultLuceneDocumentGenerator",
        "-input",
        str(inputs),
        "-index",
        str(index),
        "-threads",
        str(threads),
    ]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    log = (r.stdout + r.stderr).splitlines()
    if r.returncode != 0:
        raise SystemExit("IndexCollection failed:\n" + "\n".join(log[-30:]))
    done = [x for x in log if "documents indexed" in x]
    return {
        "engine": "anserini",
        "threads": threads,
        "wall_s": wall,
        "index_bytes": dir_bytes(index),
        "segments": len(list(index.glob("*.si"))),
        "log_tail": done[-2:],
    }


def _worker(paths: list[str], work: str, part_docs: int) -> None:
    from search_engine.parts import write_parts

    write_parts(read_files([Path(p) for p in paths]), Path(work), part_docs)


def build_ours(inputs: Path, out: Path, workers: int, part_docs: int) -> dict:
    """``workers`` spawned processes, each over a contiguous run of input
    files, then one merge of every part in order: the file one build of the
    same documents saves packed (the merge's tested invariant)."""
    files = sorted(inputs.glob("docs*.jsonl"))
    work = out.with_name(out.name + ".parts")
    shutil.rmtree(work, ignore_errors=True)
    out.unlink(missing_ok=True)
    per = -(-len(files) // workers)
    groups = [files[i : i + per] for i in range(0, len(files), per)]
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    procs = [
        ctx.Process(target=_worker, args=([str(p) for p in g], str(work / f"w{i:02d}"), part_docs))
        for i, g in enumerate(groups)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode != 0 for p in procs):
        raise SystemExit(f"a build worker failed: {[p.exitcode for p in procs]}")
    t1 = time.perf_counter()
    parts = [str(p) for i in range(len(groups)) for p in sorted((work / f"w{i:02d}").glob("*.idx"))]
    stats = InvertedIndex.merge_files(parts, str(out))
    t2 = time.perf_counter()
    shutil.rmtree(work, ignore_errors=True)
    return {
        "engine": "ours",
        "threads": workers,
        "wall_s": t2 - t0,
        "parts_s": t1 - t0,
        "merge_s": t2 - t1,
        "part_files": len(parts),
        "index_bytes": out.stat().st_size,
        "merge": stats,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- query engines


class Lucene:
    def __init__(self, jar: Path, classes: Path, index: Path, cpus: str | None):
        cmd = [
            *taskset(cpus),
            java_bin("java"),
            "-Xms2g",
            "-Xmx2g",
            "--add-modules",
            "jdk.incubator.vector",
            "-cp",
            f"{jar}{os.pathsep}{classes}",
            "LuceneTimer",
            str(index),
            str(K1),
            str(B),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
        ready = self.proc.stdout.readline().split()
        if not ready or ready[0] != "ready":
            raise SystemExit(f"LuceneTimer did not start: {ready}")
        self.docs, self.segments = int(ready[1]), int(ready[3])

    def search(self, q: str, k: int) -> tuple[int, list[tuple[str, float]]]:
        self.proc.stdin.write(f"q {k} {q}\n")
        self.proc.stdin.flush()
        f = self.proc.stdout.readline().split()
        hits = []
        for h in f[2:]:
            doc, bits = h.rsplit(":", 1)
            hits.append((doc, struct.unpack("<f", struct.pack("<I", int(bits, 16)))[0]))
        return int(f[0]), hits

    def close(self) -> None:
        try:
            self.proc.stdin.write("exit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()


class Ours:
    def __init__(self, path: Path):
        self.ix = InvertedIndex.load(str(path), k1=K1, b=B, lucene_norms=True)
        self.ix.norm_table = True
        self.ix.prefetch = 8

    def hits(self, q: str, k: int) -> list[tuple[str, float]]:
        """Collection ids and scores (untimed): ``search`` runs the same
        evaluator with the same switches as ``profile_batch``."""
        return self.ix.search(q, k)

    def search(self, q: str, k: int) -> tuple[int, list[tuple[int, float]]]:
        ((top, ns, _work),) = self.ix.profile_batch([q], k)
        return ns, [(d, struct.unpack("<f", struct.pack("<I", bits))[0]) for d, bits in top]


# ---------------------------------------------------------------- the run


class Run:
    def __init__(self, out: str, out_dir: Path):
        self.name, self.dir = out, out_dir
        self.payload: dict[str, Any] = {}
        self.raw: dict[str, Any] = {}

    def save(self, phase: str) -> None:
        self.payload["phase"] = phase
        self.dir.mkdir(parents=True, exist_ok=True)
        write_atomic(
            self.dir / f"{self.name}.json", (json.dumps(self.payload, indent=1) + "\n").encode()
        )
        raw = gzip.compress(json.dumps(self.raw).encode(), mtime=0)
        write_atomic(self.dir / f"{self.name}_raw.json.gz", raw)


def clean(q: str) -> str:
    return " ".join(q.split())


def warm_passes(queries: int, passes: int, minimum: int) -> int:
    return max(passes, -(-minimum // max(queries, 1)))


def run(args: argparse.Namespace) -> None:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    r = Run(args.out, Path(args.out_dir))
    all_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    jvm_cpus = None if args.cpu is None else ",".join(x for x in (args.cpu, args.jvm_cpu) if x)
    r.payload = {
        "config": {k: v for k, v in vars(args).items() if k != "func"},
        "machine": machine(),
        "topology": lscpu_topology() if platform.system() == "Linux" else None,
        **run_commit(),
        "anserini": ANSERINI,
        "bm25": {"k1": K1, "b": B},
        "rules": {"tie_rel": TIE_REL, "score_rel": SCORE_REL},
    }

    # setup
    jar = fetch_jar(Path(args.jar_cache))
    classes = compile_timer(jar, work / "classes")
    r.payload["java"] = java_version()
    v2 = args.dataset == "msmarco-v2"
    if v2:
        if not args.v2_limit:
            raise SystemExit("msmarco-v2 needs --v2-limit")
        queries, v2_qrels = v2_queries(work / "v2")
        judged = set().union(*v2_qrels.values())
        # split first: only queries with a judged passage in the prefix count
        inputs = work / "input"
        shutil.rmtree(inputs, ignore_errors=True)
        r.payload["input"] = split_v2(args.v2_limit, args.files, inputs, work / "v2", judged)
        # every dev and dev2 query is timed, as the design names the set; the
        # count with a judged passage in the prefix is reported
        r.payload["v2_queries_judged_in_prefix"] = sum(
            bool(v2_qrels.get(q, set()) & judged) for q in queries
        )
        qrels = {}
    else:
        d = download(args.dataset)
        queries, qrels = judged_queries(d, split_for(args.dataset))
    qids = list(queries)[: args.limit_queries or None]
    texts = [clean(queries[q]) for q in qids]
    r.payload["queries"] = len(qids)
    r.raw["qids"] = qids
    r.save("setup")

    # split
    if not v2:
        inputs = work / "input"
        shutil.rmtree(inputs, ignore_errors=True)
        r.payload["input"] = split_corpus(d, args.files, inputs)
    r.save("split")

    # analyzer
    from search_engine import analyze

    t0 = time.perf_counter()
    docs_summary, diff_docs, diff_terms = compare_analyzers(
        jar, classes, read_files(sorted(inputs.glob("docs*.jsonl"))), analyze
    )
    q_summary, diff_queries, _ = compare_analyzers(
        jar, classes, zip(qids, texts, strict=True), analyze
    )
    r.payload["analyzer"] = {
        "docs": docs_summary,
        "queries": q_summary,
        "s": time.perf_counter() - t0,
    }
    r.raw["analyzer_diff_docs"] = sorted(diff_docs)
    r.raw["analyzer_diff_queries"] = sorted(diff_queries)
    r.save("analyzer")

    # build
    lucene_index, ours_packed = work / "lucene.idx", work / "ours.v3"
    builds = []
    for arm in args.build_order.split():
        engine, threads = arm[0], int(arm[1:])
        # no build is pinned: both engines see every vCPU and differ only in
        # their thread (worker) count; the JVM's collector and compiler threads
        # are part of Anserini's build as it ships
        if engine == "A":
            b = build_anserini(jar, inputs, lucene_index, threads, None)
        else:
            b = build_ours(inputs, ours_packed, threads, args.part_docs)
        builds.append({"arm": arm, **b})
        r.payload["builds"] = builds
        r.save("build")
    r.payload["ours_file_sha256"] = sha256_file(ours_packed)
    r.payload["build_summary"] = {
        arm: {
            "median_s": statistics.median(b["wall_s"] for b in builds if b["arm"] == arm),
            "all_s": [b["wall_s"] for b in builds if b["arm"] == arm],
        }
        for arm in dict.fromkeys(args.build_order.split())
    }

    # optimize, convert
    m = subprocess.run(
        [
            java_bin("java"),
            "-Xmx8g",
            "-cp",
            f"{jar}{os.pathsep}{classes}",
            "LuceneTimer",
            "merge",
            str(lucene_index),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    f = m.stdout.split()
    r.payload["optimize"] = {
        "ms": int(f[1]),
        "segments_before": int(f[3]),
        "segments_after": int(f[4]),
        "codec": f[6],
        "index_bytes": dir_bytes(lucene_index),
    }
    if args.ours_format == "raw":
        t0 = time.perf_counter()
        ix = InvertedIndex.load(str(ours_packed))
        ix.unpack()
        ours_file = work / "ours.v2"
        ix.save(str(ours_file), packed=False)
        del ix
        r.payload["convert"] = {
            "s": time.perf_counter() - t0,
            "raw_bytes": ours_file.stat().st_size,
        }
        ours_packed.unlink()
    else:
        ours_file = ours_packed
        r.payload["convert"] = None
    r.save("convert")

    # quality (msmarco): the README correction's row, with the fixed norms
    if args.dataset == "msmarco":
        ixq = InvertedIndex.load(str(ours_file), k1=K1, b=B)
        quality = {}
        for norms in (False, True):
            ixq.lucene_norms = norms
            hits = ixq.search_batch([queries[q] for q in qids], k=1000)
            runq = dict(zip(qids, hits, strict=True))
            quality["lucene_norms" if norms else "exact"] = {
                "mrr@10": mrr_at_k(runq, qrels, 10, trec_ties=True),
                "recall@1000": recall_at_k(runq, qrels, 1000),
            }
        del ixq
        r.payload["quality"] = quality
        r.save("quality")

    # rank, warm: only now is this process pinned (the builds' children
    # inherit this process's affinity, so pinning earlier put every build
    # thread on one vCPU)
    if args.cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(args.cpu)})
    r.payload["affinity"] = {
        "builds": all_cpus,
        "ours_queries": sorted(os.sched_getaffinity(0)) if all_cpus is not None else None,
        "jvm_queries": jvm_cpus,
    }
    lu = Lucene(jar, classes, lucene_index, jvm_cpus)
    ours = Ours(ours_file)
    r.payload["lucene_reader"] = {"docs": lu.docs, "segments": lu.segments}
    verdicts = []
    for q in texts:
        _, lh = lu.search(q, args.k)
        oh = [(dd, s / (K1 + 1)) for dd, s in ours.hits(q, args.k)]
        v = compare_hits(lh, oh, args.k)
        if v["verdict"] != "identical" or not v["score_ok"]:
            v["why"] = attribute(lh, oh, analyze(q), diff_docs, diff_terms)
            v["lucene"], v["ours"] = lh, oh  # ids and scores only, no text
        verdicts.append(v)
    r.payload["ranking"] = ranking_summary(verdicts)
    r.payload["ranking"]["analyzer"] = attribution_summary(verdicts)
    r.raw["verdicts"] = verdicts
    r.save("rank")
    r.payload["warm_passes"] = warm_passes(len(texts), args.warm, args.warm_min)
    for _ in range(r.payload["warm_passes"]):
        for q in texts:
            lu.search(q, args.k)
            ours.search(q, args.k)
    r.save("warm")

    # paired: L, O, O, L inside each query
    lr, orr = [], []
    for rnd in range(args.rounds):
        lt, ot = [], []
        for q in texts:
            a1, _ = lu.search(q, args.k)
            b1, _ = ours.search(q, args.k)
            b2, _ = ours.search(q, args.k)
            a2, _ = lu.search(q, args.k)
            lt.append([a1, a2])
            ot.append([b1, b2])
        lr.append(lt)
        orr.append(ot)
        r.raw.setdefault("paired", []).append({"lucene": lt, "ours": ot})
        r.payload["paired"] = {"rounds": rnd + 1, **timing_summary(per_query(lr), per_query(orr))}
        r.save("paired")

    # blocks: whole passes L, O, O, L
    lr, orr = [], []
    for rnd in range(args.rounds):
        a1 = [lu.search(q, args.k)[0] for q in texts]
        b1 = [ours.search(q, args.k)[0] for q in texts]
        b2 = [ours.search(q, args.k)[0] for q in texts]
        a2 = [lu.search(q, args.k)[0] for q in texts]
        lr.append([[x, y] for x, y in zip(a1, a2, strict=True)])
        orr.append([[x, y] for x, y in zip(b1, b2, strict=True)])
        r.raw.setdefault("blocks", []).append({"lucene": lr[-1], "ours": orr[-1]})
        r.payload["blocks"] = {"rounds": rnd + 1, **timing_summary(per_query(lr), per_query(orr))}
        r.save("blocks")

    # avgdl, after every timed round: the file our engine was timed on, with
    # Lucene's avgdl in its header, ranked again. The token-stream differences
    # move avgdl, and that alone moves every score a little.
    del ours
    st = lucene_stats(jar, classes, lucene_index)
    old = set_header_avgdl(ours_file, st["avgdl_bits"])
    ours = Ours(ours_file)
    patched = []
    for q, built in zip(texts, verdicts, strict=True):
        _, lh = lu.search(q, args.k)
        oh = [(dd, s / (K1 + 1)) for dd, s in ours.hits(q, args.k)]
        v = compare_hits(lh, oh, args.k)
        v["why"] = built.get("why") or attribute(lh, oh, analyze(q), diff_docs, diff_terms)
        if flagged(v):
            v["lucene"], v["ours"] = lh, oh
        patched.append(v)
    r.payload["avgdl"] = {
        "lucene": st,
        "ours_bits": old,
        "ours": struct.unpack("<f", struct.pack("<I", old))[0],
        "ours_docs": ours.ix.num_docs,
        "ours_total_len": ours.ix.total_len,
        "ranking": ranking_summary(patched),
        **avgdl_summary(verdicts, patched),
    }
    r.raw["verdicts_avgdl"] = patched
    del ours
    lu.close()
    r.save("done")
    print(
        json.dumps(
            {
                k: r.payload.get(k)
                for k in ("build_summary", "ranking", "avgdl", "paired", "blocks", "quality")
            },
            indent=1,
        )
    )


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--dataset", required=True, help="a BEIR name, or msmarco-v2")
    p.add_argument("--v2-limit", type=int, default=0, help="msmarco-v2: the first N passages")
    p.add_argument(
        "--ours-format",
        choices=("raw", "packed"),
        default="raw",
        help="the file our engine queries (raw: converted after the builds, untimed)",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    p.add_argument("--work", default=str(REPO_ROOT / "data" / "lucene_ab"))
    p.add_argument("--jar-cache", default=str(Path.home() / ".cache" / "anserini"))
    p.add_argument("--files", type=int, default=16)
    p.add_argument("--part-docs", type=int, default=500_000)
    p.add_argument(
        "--build-order",
        type=build_order,
        default=DEFAULT_ORDER,
        help="arms in order, separated by spaces or commas (recorded with spaces)",
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--warm-min", type=int, default=20_000)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--limit-queries", type=int, default=0)
    p.add_argument("--cpu", default=None, help="vCPU for ours and the JVM's search (Linux)")
    p.add_argument("--jvm-cpu", default=None, help="a second vCPU for the JVM's own threads")
    p.set_defaults(func=run)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
