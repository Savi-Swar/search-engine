"""What one inverted index costs to build and hold as the collection grows.

    uv run python -m search_engine.bench.index_scale nq --out index_scale_nq
    uv run python -m search_engine.bench.index_scale msmarco --out index_scale_msmarco \\
        --drop-zip --drop-index

Streams a BEIR-format corpus into ``InvertedIndex`` (no list of documents is
held in Python, so the memory is the builder's), then reports per phase (add,
build, save, load): seconds, resident memory after it and the peak inside it;
the saved file's bytes by section; what the postings would take delta-encoded
and bit-packed (``InvertedIndex.packed_estimate``); free disk before and after;
BM25 quality on the judged queries (MRR@10, nDCG@10, recall@1000) with exact
lengths and with Lucene's one-byte norms; and one-thread query time at k = 10.

The JSON is saved after every phase and copied to ``SE_KEEP_DIR`` or ``OUT``
(the folder an offload runner uploads), so a run that dies keeps what it had.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from search_engine import InvertedIndex
from search_engine.beir import DATA_DIR, ZIP_NAMES, download, iter_corpus, judged_queries, split_for
from search_engine.bench.evaluator_ab import keep
from search_engine.bench.util import RESULTS_DIR, machine
from search_engine.evaluation import mrr_at_k, ndcg_at_k, recall_at_k
from search_engine.parts import write_parts

# The fields of /proc/self/status this reads, in kB there.
STATUS_FIELDS = {
    "VmRSS": "rss_bytes",
    "VmHWM": "peak_rss_bytes",
    "RssAnon": "anon_bytes",
    "RssFile": "file_bytes",
    "VmSwap": "swap_bytes",
}
MEMINFO_FIELDS = {"MemAvailable": "mem_available_bytes", "SwapFree": "swap_free_bytes"}
PACKED_BLOCK_SIZES = (64, 128, 256)


def parse_status(text: str) -> dict[str, int]:
    """Resident memory from the text of ``/proc/<pid>/status``, in bytes:
    current, the high-water mark, and the anonymous and file-backed parts."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in STATUS_FIELDS:
            parts = rest.split()
            if len(parts) == 2 and parts[1] == "kB":
                out[STATUS_FIELDS[name]] = int(parts[0]) * 1024
    return out


def parse_meminfo(text: str) -> dict[str, int]:
    """The machine's available memory and free swap from ``/proc/meminfo``, in bytes."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if name in MEMINFO_FIELDS and len(parts) == 2 and parts[1] == "kB":
            out[MEMINFO_FIELDS[name]] = int(parts[0]) * 1024
    return out


def machine_memory() -> dict[str, int]:
    try:
        return parse_meminfo(Path("/proc/meminfo").read_text())
    except OSError:
        return {}


def maxrss_bytes(ru_maxrss: int, platform: str) -> int:
    """``getrusage``'s peak resident size in bytes: macOS reports bytes, Linux kB."""
    return ru_maxrss if platform == "darwin" else ru_maxrss * 1024


def memory() -> dict[str, int]:
    """This process's resident memory now and its peak. On Linux the peak is
    since the last ``reset_peak``; elsewhere it is since the process started."""
    try:
        out = parse_status(Path("/proc/self/status").read_text())
    except OSError:
        out = {}
    if "peak_rss_bytes" not in out:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["peak_rss_bytes"] = maxrss_bytes(ru, sys.platform)
    return out


def reset_peak() -> bool:
    """Start the resident high-water mark again from the current size (Linux:
    writing 5 to ``/proc/self/clear_refs``). False where that is not possible."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    return True


def disk(paths: list[Path]) -> dict[str, Any]:
    """Free and total bytes of the filesystem under each path that exists
    (keyed by the path as given, with its device number), plus ``df -k``."""
    out: dict[str, Any] = {"paths": {}}
    for p in paths:
        probe = p
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            u = shutil.disk_usage(probe)
            out["paths"][str(p)] = {
                "probed": str(probe),
                "device": os.stat(probe).st_dev,
                "total_bytes": u.total,
                "used_bytes": u.used,
                "free_bytes": u.free,
            }
        except OSError as e:
            out["paths"][str(p)] = {"error": str(e)}
    try:
        out["df_k"] = subprocess.check_output(["df", "-k"], text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        out["df_k_error"] = str(e)
    return out


def phase(fn: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    """Run ``fn``; its wall and CPU seconds, the memory after it, and whether
    the peak is this phase's own (``peak_is_phase``) or the process's so far."""
    own = reset_peak()
    t0, c0 = time.perf_counter(), time.process_time()
    value = fn()
    stats: dict[str, Any] = {
        "wall_s": time.perf_counter() - t0,
        "cpu_s": time.process_time() - c0,
        "peak_is_phase": own,
        **memory(),
    }
    return value, stats


def packed_summary(est: dict[str, Any], raw_bytes: int) -> dict[str, Any]:
    """Bits per posting of a ``packed_estimate``: the packed doc-id gaps, the
    packed frequencies, and both plus two width bytes per block; and the
    ratio of that total to the raw postings' bytes (8 per posting)."""
    postings, blocks = est["postings"], est["blocks"]
    total = est["doc_bytes"] + est["tf_bytes"] + 2 * blocks
    per = (lambda b: 8 * b / postings) if postings else (lambda b: 0.0)
    return {
        **est,
        "width_bytes": 2 * blocks,
        "packed_bytes": total,
        "doc_bits_per_posting": per(est["doc_bytes"]),
        "tf_bits_per_posting": per(est["tf_bytes"]),
        "bits_per_posting": per(total),
        "packed_over_raw": total / raw_bytes if raw_bytes else 0.0,
    }


def file_plan(sections: dict[str, int], packed_bytes: int, blocks: int) -> dict[str, Any]:
    """The saved file's bytes split into postings and everything else, and the
    size with the postings packed: the other sections unchanged, plus an
    8-byte offset per block to find its bytes."""
    postings = sections["docs"] + sections["tfs"]
    total = sum(sections.values())
    other = total - postings
    planned = other + packed_bytes + 8 * blocks
    return {
        "section_total_bytes": total,
        "postings_bytes": postings,
        "other_bytes": other,
        "postings_share": postings / total if total else 0.0,
        "planned_bytes": planned,
        "planned_over_current": planned / total if total else 0.0,
        "other_share_of_planned": other / planned if planned else 0.0,
    }


def quality(ix: InvertedIndex, queries: dict[str, str], qrels: dict, depth: int) -> dict[str, Any]:
    """MRR@10 (in our order and with trec_eval's tie order), nDCG@10 and
    recall at ``depth``, from one batch search of ``depth`` hits a query."""
    qids = list(queries)
    t0 = time.perf_counter()
    hits = ix.search_batch([queries[q] for q in qids], k=depth)
    seconds = time.perf_counter() - t0
    run = dict(zip(qids, hits, strict=True))
    return {
        "queries": len(qids),
        "depth": depth,
        "mrr@10": mrr_at_k(run, qrels, 10),
        "mrr@10_trec_ties": mrr_at_k(run, qrels, 10, trec_ties=True),
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        f"recall@{depth}": recall_at_k(run, qrels, depth),
        "batch_seconds": seconds,
    }


def query_time(ix: InvertedIndex, texts: list[str], k: int, rounds: int) -> dict[str, Any]:
    """Mean milliseconds a query, one thread, one query at a time, per round."""
    per_round = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for q in texts:
            ix.search(q, k=k)
        per_round.append((time.perf_counter() - t0) * 1e3 / max(len(texts), 1))
    return {
        "queries": len(texts),
        "k": k,
        "rounds": rounds,
        "mean_ms_by_round": per_round,
        "mean_ms_median": statistics.median(per_round) if per_round else None,
        "mean_ms_min": min(per_round, default=None),
        "mean_ms_max": max(per_round, default=None),
    }


DEV_QUERIES = 6980


def claim_values(nq: dict[str, Any], msmarco: dict[str, Any]) -> dict[str, Any]:
    """The value each claim of ``results/packed_postings_prediction.json`` is
    about, read from the two runs' JSON. A claim over both corpora gets a
    list; an MRR or recall claim gets None unless the run scored the 6,980
    dev queries."""
    q = msmarco.get("quality", {})
    exact, lucene = q.get("exact_lengths", {}), q.get("lucene_norms", {})
    dev = exact.get("queries") == DEV_QUERIES

    def packed(run: dict[str, Any]) -> float:
        return run["packed_estimate"]["128"]["bits_per_posting"]

    return {
        "nq_postings": nq["index"]["postings"],
        "nq_postings_share": nq["file_plan"]["postings_share"],
        "nq_bits": packed(nq),
        "msmarco_bits": packed(msmarco),
        "nq_plan": nq["file_plan"]["planned_over_current"],
        "nq_other_share": nq["file_plan"]["other_share_of_planned"],
        "nq_peak": nq["build_summary"]["peak_rss_bytes"],
        "peak_per_posting": [
            nq["build_summary"]["peak_rss_bytes_per_posting"],
            msmarco["build_summary"]["peak_rss_bytes_per_posting"],
        ],
        "msmarco_postings": msmarco["index"]["postings"],
        "msmarco_file": msmarco["index"]["file_bytes"],
        "msmarco_peak_fits": msmarco["build_summary"]["peak_rss_bytes"],
        "msmarco_peak": msmarco["build_summary"]["peak_rss_bytes"],
        "nq_build_s": nq["build_summary"]["add_build_save_s"],
        "msmarco_build_s": msmarco["build_summary"]["add_build_save_s"],
        "msmarco_mrr": exact.get("mrr@10_trec_ties") if dev else None,
        "msmarco_mrr_lucene_norms": lucene.get("mrr@10_trec_ties") if dev else None,
        "msmarco_recall": exact.get("recall@1000") if dev else None,
    }


def claim_held(claim: dict[str, Any], value: Any) -> bool | None:
    """Whether ``value`` (a number, or a list that must hold throughout) is
    inside the claim's ``low``/``high`` or within ``tolerance`` of its
    ``reference``; None when there is no value to score."""
    if value is None:
        return None
    if isinstance(value, list):
        each = [claim_held(claim, v) for v in value]
        return None if None in each else all(each)
    if "reference" in claim:
        return abs(value - claim["reference"]) <= claim["tolerance"]
    return claim.get("low", float("-inf")) <= value <= claim.get("high", float("inf"))


def score_claims(
    prediction: dict[str, Any], nq: dict[str, Any], msmarco: dict[str, Any]
) -> list[dict[str, Any]]:
    """Every baseline claim with its value and whether it held."""
    values = claim_values(nq, msmarco)
    return [
        {**c, "value": values[c["id"]], "held": claim_held(c, values[c["id"]])}
        for c in prediction["claims"]
    ]


def streaming_build_needed(
    nq: dict[str, Any], msmarco: dict[str, Any], passages: int = 21_015_324, limit_gib: float = 12.0
) -> dict[str, Any]:
    """The prediction's first decision rule: the 21M-passage build's peak,
    estimated from NQ's postings per passage and the larger peak per posting."""
    per_doc = nq["index"]["postings_per_doc"]
    per_posting = max(r["build_summary"]["peak_rss_bytes_per_posting"] for r in (nq, msmarco))
    peak = passages * per_doc * per_posting
    return {
        "passages": passages,
        "postings_per_passage": per_doc,
        "peak_bytes_per_posting": per_posting,
        "estimated_postings": passages * per_doc,
        "estimated_peak_gib": peak / 2**30,
        "limit_gib": limit_gib,
        "streaming_build_first": peak / 2**30 > limit_gib,
    }


def outcome(
    prediction: dict[str, Any], nq: dict[str, Any], msmarco: dict[str, Any]
) -> dict[str, Any]:
    """What ``results/packed_postings_outcome.json`` holds: every baseline
    claim scored from the two runs, and the two decision rules they settle."""
    claims = score_claims(prediction, nq, msmarco)
    other = nq["file_plan"]["other_share_of_planned"]
    return {
        "prediction": "results/packed_postings_prediction.json",
        "runs": {
            "nq": "results/index_scale_nq.json",
            "msmarco": "results/index_scale_msmarco.json",
        },
        "claims": claims,
        "held": sum(c["held"] is True for c in claims),
        "missed": [c["id"] for c in claims if c["held"] is False],
        "not_scored": [c["id"] for c in claims if c["held"] is None],
        "of": len(claims),
        "streaming_build": streaming_build_needed(nq, msmarco),
        "pack_other_sections_first": {
            "nq_other_share_of_planned": other,
            "msmarco_other_share_of_planned": msmarco["file_plan"]["other_share_of_planned"],
            "threshold": 0.40,
            "by_the_rule": other >= 0.40,
        },
    }


def build_and_save(
    args: argparse.Namespace, d: Path, path: Path, payload: dict[str, Any], watched: list[Path]
) -> None:
    """Add, build and save, filling ``payload``; the built index is dropped on return."""
    # --- add: analyze every document into the builder's postings ---
    ix = InvertedIndex(k1=args.k1, b=args.b)
    growth: list[dict[str, Any]] = []

    def add_all() -> tuple[int, int]:
        n = chars = 0
        t = time.perf_counter()
        for doc_id, text in iter_corpus(d):
            ix.add(doc_id, text)
            n += 1
            chars += len(text)
            if args.progress_every and n % args.progress_every == 0:
                growth.append({"docs": n, "wall_s": time.perf_counter() - t, **memory()})
                print(f"added {n} docs, {growth[-1]}", flush=True)
            if args.limit and n >= args.limit:
                break
        return n, chars

    (docs, chars), payload["phases"]["add"] = phase(add_all)
    payload["corpus"].update({"docs": docs, "text_chars": chars})
    payload["add_growth"] = growth
    payload["phase"] = "add"
    keep(args.out, payload)

    _, payload["phases"]["build"] = phase(ix.build)
    payload["phase"] = "build"
    keep(args.out, payload)

    _, payload["phases"]["save"] = phase(lambda: ix.save(str(path)))
    payload["disk"]["after_save"] = disk(watched)
    sections = dict(ix.section_bytes())
    postings = ix.num_postings
    payload["index"] = {
        "file_bytes": path.stat().st_size,
        "docs": ix.num_docs,
        "terms": ix.num_terms,
        "postings": postings,
        "blocks": ix.num_blocks,
        "total_len": ix.total_len,
        "postings_per_doc": postings / docs if docs else 0.0,
        "file_bytes_per_doc": path.stat().st_size / docs if docs else 0.0,
        "sections": sections,
        "heap_bytes_built": ix.heap_bytes,
    }
    build_peak = max(payload["phases"][p]["peak_rss_bytes"] for p in ("add", "build", "save"))
    payload["build_summary"] = {
        "add_build_save_s": sum(payload["phases"][p]["wall_s"] for p in ("add", "build", "save")),
        "peak_rss_bytes": build_peak,
        "peak_rss_bytes_per_posting": build_peak / postings if postings else 0.0,
        "peak_over_file": build_peak / path.stat().st_size,
    }
    payload["phase"] = "save"
    keep(args.out, payload)

    # --- what the postings would take packed ---
    packed = {}
    for size in PACKED_BLOCK_SIZES:
        t0 = time.perf_counter()
        est = packed_summary(ix.packed_estimate(size), sections["docs"] + sections["tfs"])
        est["seconds"] = time.perf_counter() - t0
        packed[str(size)] = est
    payload["packed_estimate"] = packed
    payload["file_plan"] = file_plan(
        sections, packed["128"]["packed_bytes"], packed["128"]["blocks"]
    )
    payload["phase"] = "packed_estimate"
    keep(args.out, payload)


class Sampler:
    """The largest resident, anonymous, file-backed and swapped memory seen
    while a block ran, read from ``/proc/self/status`` every ``every`` seconds
    on a thread, and the machine's least available memory and free swap
    (``/proc/meminfo``). The kernel keeps a high-water mark only for the total; a merge's
    total includes the pages of the part files it has mapped, which the kernel
    can drop, so the anonymous part is the one that has to fit. Empty where
    ``/proc`` does not exist. The work must release the GIL to be sampled."""

    def __init__(
        self,
        every: float = 0.1,
        read: Callable[[], dict[str, int]] | None = None,
        read_machine: Callable[[], dict[str, int]] | None = None,
    ):
        self.every, self.read = every, read or memory
        self.read_machine = read_machine or machine_memory
        self.peak: dict[str, int] = {}
        self.low: dict[str, int] = {}
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _take(self) -> None:
        now = self.read()
        for key in ("rss_bytes", "anon_bytes", "file_bytes", "swap_bytes"):
            if key in now:
                self.peak[key] = max(self.peak.get(key, 0), now[key])
        for key, value in self.read_machine().items():
            self.low[key] = min(self.low.get(key, value), value)
        self.samples += 1

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            self._take()

    def __enter__(self) -> Sampler:
        self._take()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._take()

    def summary(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            **{f"sampled_peak_{k}": v for k, v in self.peak.items()},
            **{f"sampled_low_{k}": v for k, v in self.low.items()},
        }


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parts_summary(
    parts: list[dict[str, Any]], merge: dict[str, Any], postings: int, file_bytes: int
) -> dict[str, Any]:
    """``build_summary`` of a build in parts: seconds over every part and the
    merge, and the peak resident memory, which is the larger of the heaviest
    part's and the merge's. ``merge_anon_peak_bytes`` is the merge's sampled
    anonymous peak where it was sampled (its total counts mapped part files)."""
    part_peak = max(p["peak_rss_bytes"] for p in parts)
    peak = max(part_peak, merge["peak_rss_bytes"])
    return {
        "add_build_save_s": sum(p["add_s"] + p["build_s"] + p["save_s"] for p in parts)
        + merge["wall_s"],
        "parts": len(parts),
        "parts_s": sum(p["add_s"] + p["build_s"] + p["save_s"] for p in parts),
        "merge_s": merge["wall_s"],
        "part_peak_rss_bytes": part_peak,
        "merge_peak_rss_bytes": merge["peak_rss_bytes"],
        "merge_anon_peak_bytes": merge.get("sampled_peak_anon_bytes"),
        "peak_rss_bytes": peak,
        "peak_rss_bytes_per_posting": peak / postings if postings else 0.0,
        "peak_over_file": peak / file_bytes if file_bytes else 0.0,
        "parts_bytes": sum(p["file_bytes"] for p in parts),
    }


def build_in_parts_and_save(
    args: argparse.Namespace,
    source: Callable[[], Iterable[tuple[str, str]]],
    path: Path,
    payload: dict[str, Any],
    watched: list[Path],
) -> None:
    """The bounded-memory build: parts of ``--part-docs`` documents saved
    packed, then one streaming merge. ``source()`` gives the documents as
    (id, text). Fills the keys ``build_and_save`` fills, except the packed
    estimate (the file is already packed)."""
    work = path.with_name(path.name + ".parts")
    parts: list[dict[str, Any]] = []
    chars = 0

    def docs() -> Any:
        nonlocal chars
        for doc_id, text in source():
            chars += len(text)
            yield doc_id, text

    def on_part(info: dict[str, Any]) -> None:
        gc.collect()
        # memory() names the file-backed resident memory "file_bytes", which
        # is the part's own key for the size of its file
        now = memory()
        if "file_bytes" in now:
            now["rss_file_bytes"] = now.pop("file_bytes")
        info.update(now)
        info["peak_is_part"] = reset_peak()
        parts.append(info)
        print(f"part {info['part']}: {info['docs']} docs, {info['file_bytes']} bytes", flush=True)
        payload["parts"] = parts
        keep(args.out, payload)

    reset_peak()
    paths, payload["phases"]["parts"] = phase(
        lambda: write_parts(docs(), work, args.part_docs, limit=args.limit, on_part=on_part)
    )
    n = sum(p["docs"] for p in parts)
    payload["corpus"].update({"docs": n, "text_chars": chars})
    payload["parts"] = parts
    payload["disk"]["after_parts"] = disk(watched)
    payload["phase"] = "parts"
    keep(args.out, payload)

    gc.collect()
    with Sampler() as sampler:
        stats, merged = phase(lambda: InvertedIndex.merge_files([str(p) for p in paths], str(path)))
    merged.update(sampler.summary())
    payload["phases"]["merge"] = merged
    payload["merge"] = stats
    payload["disk"]["after_merge"] = disk(watched)
    shutil.rmtree(work)
    payload["phase"] = "merge"
    keep(args.out, payload)

    file_bytes = path.stat().st_size
    one = InvertedIndex.load(str(path))
    payload["index"] = {
        "file_bytes": file_bytes,
        "docs": one.num_docs,
        "terms": one.num_terms,
        "postings": one.num_postings,
        "blocks": one.num_blocks,
        "total_len": one.total_len,
        "postings_per_doc": one.num_postings / n if n else 0.0,
        "file_bytes_per_doc": file_bytes / n if n else 0.0,
        "sections": dict(one.section_bytes()),
        "is_packed": one.is_packed,
    }
    del one
    payload["build_summary"] = parts_summary(parts, merged, stats["postings"], file_bytes)
    if getattr(args, "same_as", None):
        t0 = time.perf_counter()
        ours, theirs = file_sha256(path), file_sha256(args.same_as)
        payload["same_as"] = {
            "other": str(args.same_as),
            "other_bytes": args.same_as.stat().st_size,
            "sha256": ours,
            "other_sha256": theirs,
            "identical": ours == theirs,
            "seconds": time.perf_counter() - t0,
        }
    payload["phase"] = "save"
    keep(args.out, payload)


def measure_loaded(args: argparse.Namespace, d: Path, path: Path, payload: dict[str, Any]) -> None:
    """Load the saved file (memory-mapped), then quality and query time on it."""
    # --- drop the built index, load the file (memory-mapped) ---
    gc.collect()
    payload["memory"]["after_drop"] = memory()
    loaded, payload["phases"]["load"] = phase(
        lambda: InvertedIndex.load(str(path), args.k1, args.b)
    )
    payload["loaded"] = {"is_mapped": loaded.is_mapped, "heap_bytes": loaded.heap_bytes}
    payload["phase"] = "load"
    keep(args.out, payload)

    # --- BM25 quality on the judged queries, then one-thread query time ---
    if not args.no_quality:
        split = split_for(args.dataset)
        queries, qrels = judged_queries(d, split)
        payload["quality"] = {"split": split}
        payload["quality"]["exact_lengths"] = quality(loaded, queries, qrels, args.depth)
        keep(args.out, payload)
        loaded.lucene_norms = True
        payload["quality"]["lucene_norms"] = quality(loaded, queries, qrels, args.depth)
        loaded.lucene_norms = False
        payload["phase"] = "quality"
        keep(args.out, payload)
        texts = [queries[q] for q in list(queries)[: args.time_queries]]
        _, payload["phases"]["query_time"] = phase(
            lambda: payload.__setitem__("query_time", query_time(loaded, texts, 10, args.rounds))
        )
    payload["memory"]["end"] = memory()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", help="a BEIR dataset name (nq, msmarco, ...), or 'outcome'")
    ap.add_argument("--out", help="results/<out>.json")
    ap.add_argument("--limit", type=int, default=0, help="index only the first N documents")
    ap.add_argument("--data-root", type=Path, default=DATA_DIR)
    ap.add_argument("--index-dir", type=Path, default=None, help="default: <data-root>/../indexes")
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--depth", type=int, default=1000, help="hits a query for the quality run")
    ap.add_argument("--time-queries", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--progress-every", type=int, default=500_000)
    ap.add_argument("--drop-zip", action="store_true", help="delete the archive after unpacking")
    ap.add_argument("--drop-index", action="store_true", help="delete the index file at the end")
    ap.add_argument("--no-quality", action="store_true")
    ap.add_argument(
        "--part-docs",
        type=int,
        default=0,
        help="build in parts of N documents and merge them (bounded memory); 0 builds in one go",
    )
    ap.add_argument(
        "--same-as",
        type=Path,
        default=None,
        help="with --part-docs: a version-3 file of the same corpus built in one go, to compare",
    )
    args = ap.parse_args()
    if args.dataset == "outcome":
        # score the committed runs; the notes of an existing outcome file are kept
        read = lambda n: json.loads((RESULTS_DIR / f"{n}.json").read_text())  # noqa: E731
        out = outcome(
            read("packed_postings_prediction"), read("index_scale_nq"), read("index_scale_msmarco")
        )
        path = RESULTS_DIR / "packed_postings_outcome.json"
        if path.exists():
            out.update({k: v for k, v in json.loads(path.read_text()).items() if k not in out})
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"{out['held']} of {out['of']} held; missed {out['missed']}")
        return
    if not args.out:
        ap.error("--out is required")

    index_dir = args.index_dir or args.data_root.parent / "indexes"
    watched = [Path("/"), Path("/mnt"), args.data_root, index_dir, Path.cwd()]
    watched = [p for p in watched if p == args.data_root or p == index_dir or p.exists()]
    payload: dict[str, Any] = {
        "phase": "start",
        "dataset": args.dataset,
        "limit": args.limit or None,
        "bm25": {"k1": args.k1, "b": args.b},
        "where": os.environ.get("SE_WHERE", "local"),
        "argv": sys.argv[1:],
        "machine": machine(),
        "disk": {"start": disk(watched)},
        "memory": {"start": memory()},
        "phases": {},
    }
    keep(args.out, payload)

    # --- the corpus ---
    t0 = time.perf_counter()
    d = download(args.dataset, args.data_root)
    zip_path = args.data_root / f"{ZIP_NAMES.get(args.dataset, args.dataset)}.zip"
    payload["corpus"] = {
        "download_unpack_s": time.perf_counter() - t0,
        "zip_bytes": zip_path.stat().st_size if zip_path.exists() else None,
        "corpus_jsonl_bytes": (d / "corpus.jsonl").stat().st_size,
    }
    payload["disk"]["after_download"] = disk(watched)
    if args.drop_zip and zip_path.exists():
        zip_path.unlink()
        payload["disk"]["after_drop_zip"] = disk(watched)
    payload["phase"] = "corpus"
    keep(args.out, payload)

    index_dir.mkdir(parents=True, exist_ok=True)
    path = index_dir / f"{args.out}.idx"
    if args.part_docs:
        build_in_parts_and_save(args, lambda: iter_corpus(d), path, payload, watched)
    else:
        build_and_save(args, d, path, payload, watched)
    measure_loaded(args, d, path, payload)
    gc.collect()
    if args.drop_index:
        path.unlink()
    payload["disk"]["end"] = disk(watched)
    payload["phase"] = "done"
    keep(args.out, payload)
    b, ix = payload["build_summary"], payload["index"]
    tail = (
        f"{b['parts']} parts, same as one build: {payload.get('same_as', {}).get('identical')}"
        if args.part_docs
        else f"packed {payload['packed_estimate']['128']['bits_per_posting']:.2f} bits a posting"
    )
    print(
        f"{args.dataset}: {ix['docs']} docs, {ix['postings']} postings, "
        f"file {ix['file_bytes']} bytes; add+build+save {b['add_build_save_s']:.1f} s, "
        f"peak {b['peak_rss_bytes'] / 2**30:.2f} GiB; {tail}"
    )


if __name__ == "__main__":
    main()
