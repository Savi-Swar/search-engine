"""SPLADE on a large BEIR corpus: encode and score it in slices, on one or more GPUs.

    uv run python -m search_engine.bench.splade_slices nq --model DIR \\
        --slice-docs 400000 --gpus 2 --amp --out beir_splade13_big

``bench/beir_splade.py`` holds every document vector of a dataset in one
``SparseIndex``. A corpus of millions of documents does not fit that way in a
free GPU session's memory, so here the documents (``title + " " + text``, in
corpus order) are cut into contiguous slices of ``--slice-docs``. Each slice is
encoded, put in its own ``SparseIndex``, searched with every query for its top
``k + 1``, and dropped; only those candidates are kept. The top ``k + 1`` of a
query over the whole corpus is among the union of its slices' top ``k + 1``,
so merging the candidates by score gives the same list as one index, up to the
order of equal scores (a score is the same sum over the query's terms in the
same order either way). ``--check NAME...`` keeps those datasets' slice
vectors, builds the one index over all of them and counts the queries whose
top ``k`` differ between the two beyond ties; it is for datasets small enough
to hold, and it tests the slicing and the merge, not the encoder.

With ``--gpus P`` the slices are shared out by slice number modulo P among P
worker processes, one per CUDA device; queries are encoded once.

A group ``a+b`` encodes the union of the datasets' corpora once and searches
it with each dataset's queries over that dataset's own documents
(``union_corpus``, ``run_group``); a document id whose text differs between the
corpora is refused.

Encoding is ``Splade.encode``'s with two speed changes: documents go in
batches of at most ``--batch-tokens`` padded tokens (sorted by length, so
short passages go many to a batch; as in ``Splade.encode`` a vector does not
depend on its batch beyond float rounding), and the pooling takes the maximum
over positions before ``log1p(relu(.))``, which is monotonic, so no float32
copy of the (batch, tokens, vocabulary) logits is made (``pooled``; tested
equal to ``Splade.forward`` on the same batch). Settings
match ``beir_splade``: documents at 256 tokens, their 256 heaviest terms,
queries at 64 tokens, the query id removed from its own hits.

Rows merge into ``results/<out>.json`` by (dataset, q_len) in ``beir_splade``'s
row form, with the slice settings and timings beside them.
"""

from __future__ import annotations

import argparse
import faulthandler
import gzip
import hashlib
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from search_engine.beir import download, iter_corpus, judged_queries, split_for
from search_engine.bench.beir_bm25 import remove_query
from search_engine.bench.util import RESULTS_DIR, machine, save, write_atomic
from search_engine.evaluation import ndcg_at_k, ndcg_by_query, recall_at_k
from search_engine.splade import SparseBatch, SparseIndex, Splade


def memory() -> str:
    """This process's resident memory and the machine's available memory
    (Linux; empty elsewhere), for the phase log."""
    out = []
    for path, key, name in (
        ("/proc/self/status", "VmRSS:", "rss"),
        ("/proc/meminfo", "MemAvailable:", "avail"),
    ):
        try:
            with open(path) as f:
                kb = next(int(line.split()[1]) for line in f if line.startswith(key))
            out.append(f"{name} {kb / 2**20:.2f} GiB")
        except (OSError, StopIteration):
            pass
    return ", ".join(out)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg} ({memory()})", flush=True)


def heartbeat(stop: threading.Event, every_s: float = 30.0) -> None:
    while not stop.wait(every_s):
        log("heartbeat")


def pooled(model: Splade, texts: list[str], max_length: int):
    """``Splade.forward`` without gradients and without a float32 copy of the
    logits: max over valid positions first, then ``log1p(relu(.))``. Equal to
    ``forward`` bit for bit, since both functions are monotonic and the max is
    exact in any precision."""
    torch = model.torch
    enc = model.tokenizer(
        list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16, enabled=model.amp):
            logits = model.model(**enc).logits  # (batch, seq, vocab)
        valid = enc["attention_mask"].bool().unsqueeze(-1)
        top = logits.masked_fill(~valid, float("-inf")).max(dim=1).values
        return torch.log1p(torch.relu(top.float()))


def token_lengths(tokenizer, texts: list[str], max_length: int, chunk: int = 10_000) -> list[int]:
    """Each text's token count, tokenized ``chunk`` texts at a time: one call
    over a 200,000-document slice of long texts held about 12 GiB of
    encodings per worker (Touche-2020, probe v4)."""
    out: list[int] = []
    for s in range(0, len(texts), chunk):
        ids = tokenizer(texts[s : s + chunk], truncation=True, max_length=max_length)["input_ids"]
        out.extend(len(x) for x in ids)
    return out


def encode(
    model: Splade,
    texts: list[str],
    max_length: int,
    top_k: int | None,
    batch_tokens: int,
    max_batch: int = 512,
) -> SparseBatch:
    """Sparse vectors in the order of ``texts``, each keeping its ``top_k``
    heaviest terms (all non-zero ones for None), as ``Splade.encode``."""
    model.model.eval()
    lengths = token_lengths(model.tokenizer, texts, max_length)
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    idx_out: list[np.ndarray] = [np.zeros(0, np.int32)] * len(texts)
    val_out: list[np.ndarray] = [np.zeros(0, np.float32)] * len(texts)
    s = 0
    while s < len(order):
        # the batch's padded length is its longest text's, the last in sorted order
        e = s + 1
        while (
            e < len(order) and e - s < max_batch and (e + 1 - s) * lengths[order[e]] <= batch_tokens
        ):
            e += 1
        part = order[s:e]
        dense = pooled(model, [texts[i] for i in part], max_length)
        if top_k:
            vals, ids = dense.topk(min(top_k, dense.shape[1]), dim=1)
        else:
            vals, ids = dense, None
        vals = vals.cpu().numpy()
        ids = ids.cpu().numpy() if ids is not None else None
        for row, i in enumerate(part):
            if ids is None:
                nz = np.flatnonzero(vals[row])
                idx_out[i], val_out[i] = nz.astype(np.int32), vals[row][nz].astype(np.float32)
            else:
                keep = vals[row] > 0
                idx_out[i] = ids[row][keep].astype(np.int32)
                val_out[i] = vals[row][keep].astype(np.float32)
        s = e
        del dense
    return SparseBatch(idx_out, val_out)


def top_candidates(index: SparseIndex, qvec: SparseBatch, k: int, offset: int):
    """Per query, the slice's top ``k`` as (global position, score) arrays."""
    pos = {d: j for j, d in enumerate(index.ids)}
    out = []
    for hits in index.search(qvec, k=k):
        out.append(
            (
                np.array([offset + pos[d] for d, _ in hits], dtype=np.int64),
                np.array([s for _, s in hits], dtype=np.float32),
            )
        )
    return out


def own_candidates(
    index: SparseIndex, qvec: SparseBatch, k: int, offset: int, mem: np.ndarray | None
):
    """``top_candidates`` over only the documents ``mem`` (a boolean array
    over global positions) marks, or all of them when ``mem`` is None: the
    slice's top ``k`` plus as many as it has unmarked, then the marked ones'
    top ``k``."""
    if mem is None:
        return top_candidates(index, qvec, k, offset)
    lacks = int((~mem[offset : offset + len(index.ids)]).sum())
    return [
        (p[keep][:k], s[keep][:k])
        for p, s in top_candidates(index, qvec, k + lacks, offset)
        for keep in [mem[p]]
    ]


def merge(cands: list[list[tuple[np.ndarray, np.ndarray]]], k: int):
    """Per query, the top ``k`` of the union of every slice's candidates, by
    score, ties by corpus position."""
    out = []
    for q in range(len(cands[0])):
        p = np.concatenate([c[q][0] for c in cands])
        s = np.concatenate([c[q][1] for c in cands])
        o = np.lexsort((p, -s))[:k]
        out.append((p[o], s[o]))
    return out


def same_up_to_ties(a: list[tuple[str, float]], b: list[tuple[str, float]]) -> bool:
    """Equal score lists, and equal documents above the lowest score."""
    if [s for _, s in a] != [s for _, s in b]:
        return False
    if not a:
        return True
    low = a[-1][1]
    return {d for d, s in a if s > low} == {d for d, s in b if s > low}


def _dataset(name: str, args: dict) -> Path:
    return download(name, Path(args["root"])) if args.get("root") else download(name)


def slices(n: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(n, s + size)) for s in range(0, n, size)]


def worker(
    rank: int,
    gpus: int,
    names: list[str],
    model_dir: str,
    args: dict,
    qfiles: list[str],
    outdir: str,
) -> None:
    """Encode this worker's slices of the group's union corpus; search each
    with every query set on a thread while the next slice encodes (one search
    in flight); one candidates file per slice and query set. A query set whose
    corpus lacks some of the union's documents (``members{j}.npy``) asks the
    slice for its top ``k + 1`` plus the number it lacks there and keeps the
    top ``k + 1`` of its own documents, which is its corpus's top ``k + 1``."""
    from concurrent.futures import ThreadPoolExecutor

    faulthandler.enable()
    if args["device"] == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    model = Splade(model_dir, dev=args["device"], max_length=args["max_length"], amp=args["amp"])
    _, texts, _ = union_corpus([_dataset(n, args) for n in names])
    name = "+".join(names)
    qvecs = [_unflat(Path(f)) for f in qfiles]
    members = [
        np.load(m) if (m := Path(outdir) / f"members{j}.npy").exists() else None
        for j in range(len(qfiles))
    ]
    vocab = model.tokenizer.vocab_size

    def search(i: int, a: int, b: int, dvec: SparseBatch, enc_s: float) -> None:
        index = SparseIndex([str(j) for j in range(b - a)], dvec, vocab)
        if args.get("keep_vectors"):
            np.savez(Path(outdir) / f"vectors{i}.npz", **_flat(dvec))
        for j, qvec in enumerate(qvecs):
            t1 = time.perf_counter()
            c = own_candidates(index, qvec, args["k"] + 1, a, members[j])
            meta = {
                "slice": i,
                "docs": b - a,
                "encode_s": enc_s,
                "search_s": time.perf_counter() - t1,
                "postings": index.postings,
                "rank": rank,
            }
            np.savez(
                Path(outdir) / f"slice{i}_q{j}.npz",
                pos=np.concatenate([x[0] for x in c]) if c else np.zeros(0, np.int64),
                score=np.concatenate([x[1] for x in c]) if c else np.zeros(0, np.float32),
                counts=np.array([len(x[0]) for x in c], dtype=np.int64),
                meta=np.array(json.dumps(meta)),
            )
        log(f"[{name} gpu {rank}] slice {i} searched ({len(qvecs)} query sets)")

    pending = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, (a, b) in enumerate(slices(len(texts), args["slice_docs"])):
            if i % gpus != rank:
                continue
            t0 = time.perf_counter()
            dvec = encode(
                model, texts[a:b], args["max_length"], args["doc_top_k"], args["batch_tokens"]
            )
            enc_s = time.perf_counter() - t0
            log(f"[{name} gpu {rank}] slice {i}: {b - a} docs encoded in {enc_s:.0f} s")
            if pending is not None:
                pending.result()  # raises a search's error here
            pending = pool.submit(search, i, a, b, dvec, enc_s)
            del dvec
        if pending is not None:
            pending.result()


def _flat(b: SparseBatch) -> dict[str, np.ndarray]:
    indptr = np.zeros(len(b.indices) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(x) for x in b.indices])
    return {
        "indptr": indptr,
        "indices": np.concatenate(b.indices) if b.indices else np.zeros(0, np.int32),
        "values": np.concatenate(b.values) if b.values else np.zeros(0, np.float32),
    }


def _unflat(path: Path) -> SparseBatch:
    z = np.load(path)
    ptr, ind, val = z["indptr"], z["indices"], z["values"]
    return SparseBatch(
        [ind[ptr[j] : ptr[j + 1]] for j in range(len(ptr) - 1)],
        [val[ptr[j] : ptr[j + 1]] for j in range(len(ptr) - 1)],
    )


def load_candidates(path: Path):
    # Each array is read once: ``z[key]`` reads the whole array from the file
    # every time, and a slice of it keeps that copy alive, so reading per
    # query held one copy per query (22 GiB on Quora, probe v3).
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        counts, pos, score = z["counts"], z["pos"], z["score"]
    ends = np.cumsum(counts)
    starts = ends - counts
    c = [(pos[s:e], score[s:e]) for s, e in zip(starts, ends, strict=True)]
    return meta, c


def union_corpus(
    dirs: list[Path], keep_texts: bool = True
) -> tuple[list[str], list[str], list[np.ndarray]]:
    """The documents of several corpora once each: the first corpus in its
    order, then each later corpus's documents not seen before, in its order.
    Returns the ids, the texts (empty unless ``keep_texts``) and per corpus a
    boolean array over the union saying which documents it has. Refuses an id
    whose text differs between corpora (compared by a 16-byte BLAKE2b
    digest)."""
    import hashlib

    ids: list[str] = []
    texts: list[str] = []
    digests: list[bytes] = []
    where: dict[str, int] = {}
    has: list[list[int]] = []
    for d in dirs:
        mine = []
        for i, t in iter_corpus(d):
            h = hashlib.blake2b(t.encode(), digest_size=16).digest()
            j = where.get(i)
            if j is None:
                j = where[i] = len(ids)
                ids.append(i)
                digests.append(h)
                if keep_texts:
                    texts.append(t)
            elif digests[j] != h:
                raise SystemExit(f"{[x.name for x in dirs]}: document {i} differs between corpora")
            mine.append(j)
        has.append(mine)
    members = []
    for mine in has:
        m = np.zeros(len(ids), dtype=bool)
        m[mine] = True
        members.append(m)
    return ids, texts, members


def run_dataset(name: str, model_dir: str, args: dict, check: bool = False) -> dict:
    return run_group([name], model_dir, args, {name} if check else set())[0]


def run_group(names: list[str], model_dir: str, args: dict, check: set[str]) -> list[dict]:
    """Datasets with (nearly) the same corpus (FEVER and Climate-FEVER, whose
    corpora share 5,416,536 documents, with 32 and 57 of their own): the union
    of the corpora (``union_corpus``) is encoded once and searched with each
    dataset's queries, each over its own corpus's documents only. Refuses an
    id whose text differs between the corpora, and ``--check`` on a group
    whose corpora differ."""
    import multiprocessing as mp

    info = machine()
    dirs = [_dataset(n, args) for n in names]
    ids, _, members = union_corpus(dirs, keep_texts=False)
    partial = [not m.all() for m in members]
    if any(partial) and check & set(names):
        raise SystemExit(f"{names}: --check needs corpora with the same documents")
    k = args["k"]
    model = Splade(model_dir, dev=args["device"], max_length=args["max_length"], amp=args["amp"])
    sets = []
    for n, d in zip(names, dirs, strict=True):
        queries, qrels = judged_queries(d, split_for(n))
        qids = list(queries)
        t0 = time.perf_counter()
        qvec = model.encode(
            [queries[q] for q in qids], batch_size=64, max_length=args["q_len"]
        )  # as beir_splade encodes queries
        sets.append((n, qids, qrels, qvec, time.perf_counter() - t0))
    vocab = model.tokenizer.vocab_size
    del model
    if args["device"] == "cuda":
        import torch

        torch.cuda.empty_cache()  # the workers need GPU 0's memory
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        qfiles = []
        for j, (_, _, _, qvec, _) in enumerate(sets):
            qfiles.append(str(Path(tmp) / f"queries{j}.npz"))
            np.savez(qfiles[-1], **_flat(qvec))
            if partial[j]:
                np.save(Path(tmp) / f"members{j}.npy", members[j])
        wargs = {**args, "keep_vectors": bool(check & set(names))}
        t1 = time.perf_counter()
        gpus = args["gpus"]
        if gpus == 1:
            worker(0, 1, names, model_dir, wargs, qfiles, tmp)
        else:
            ctx = mp.get_context("spawn")
            procs = [
                ctx.Process(target=worker, args=(r, gpus, names, model_dir, wargs, qfiles, tmp))
                for r in range(gpus)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            bad = [p.exitcode for p in procs if p.exitcode]
            if bad:
                raise SystemExit(f"{names}: a worker failed with {bad}")
        wall = time.perf_counter() - t1
        n_slices = len(slices(len(ids), args["slice_docs"]))
        whole = None
        for j, (name, qids, qrels, qvec, q_s) in enumerate(sets):
            log(f"[{name}] slices done, merging")
            parts = [load_candidates(Path(tmp) / f"slice{i}_q{j}.npz") for i in range(n_slices)]
            merged = merge([c for _, c in parts], k + 1)
            hits = [[(ids[p], float(s)) for p, s in zip(pp, ss, strict=True)] for pp, ss in merged]
            checked = None
            if name in check:
                log(f"[{name}] checking against one index")
                if whole is None:
                    whole = [_unflat(Path(tmp) / f"vectors{i}.npz") for i in range(n_slices)]
                checked = check_one_index(ids, whole, vocab, qvec, qids, hits, k)
            metas = [m for m, _ in parts]
            row = score_row(name, qids, hits, qrels, k)
            if args.get("hits_out"):
                row["hits_file"] = save_hits(Path(args["hits_out"]), name, qids, hits, k)
            row.update(
                {
                    "q_len": args["q_len"],
                    "machine": info,
                    "num_docs": int(members[j].sum()),
                    "slices": n_slices,
                    "slice_gpu": [m["rank"] for m in metas],
                    "slice_docs": args["slice_docs"],
                    "gpus": gpus,
                    "batch_tokens": args["batch_tokens"],
                    "encode_docs_s": sum(m["encode_s"] for m in metas),
                    "slice_wall_s": wall,
                    "docs_per_s": len(ids) / wall,
                    "query_encode_s": q_s,
                    "search_s": sum(m["search_s"] for m in metas),
                    "postings": sum(m["postings"] for m in metas),
                    "mean_terms_per_doc": sum(m["postings"] for m in metas) / max(1, len(ids)),
                    "mean_terms_per_query": (
                        statistics.mean(len(x) for x in qvec.indices) if qids else 0
                    ),
                }
            )
            if len(names) > 1:
                row["corpus_shared_with"] = [n for n in names if n != name]
                row["union_docs"] = len(ids)
            if checked is not None:
                row["slice_check"] = checked
            rows.append(row)
    return rows


def save_hits(out_dir: Path, name: str, qids: list[str], hits, k: int) -> dict:
    """Each query's top ``k`` as scored (the query's own id removed, as in
    ``score_row``), for a later stage to rerank: ``{qid: [[doc id, score],
    ...]}`` in rank order, gzip without a name or time in the header. Ids and
    scores only, no text. Returns the file's name, query count and sha256."""
    run = remove_query(dict(zip(qids, hits, strict=True)))
    data = {q: [[d, s] for d, s in h[:k]] for q, h in run.items()}
    blob = gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.hits.json.gz"
    write_atomic(path, blob)
    return {
        "file": path.name,
        "queries": len(data),
        "k": k,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def load_hits(path: Path) -> dict[str, list[tuple[str, float]]]:
    """A ``save_hits`` file back as ``{qid: [(doc id, score), ...]}``."""
    data = json.loads(gzip.decompress(path.read_bytes()))
    return {q: [(d, float(s)) for d, s in h] for q, h in data.items()}


def score_row(name, qids, hits, qrels, k) -> dict:
    run = remove_query(dict(zip(qids, hits, strict=True)))
    run = {q: h[:k] for q, h in run.items()}
    return {
        "dataset": name,
        "num_queries": len(qids),
        "ndcg@10": ndcg_at_k(run, qrels, 10),
        "ndcg@10_by_query": ndcg_by_query(run, qrels, 10),
        "recall@100": recall_at_k(run, qrels, 100),
    }


def check_one_index(ids, slice_vectors, vocab, qvec, qids, hits, k) -> dict:
    """The slices' own vectors in one ``SparseIndex``: queries whose top ``k``
    differ from the merged slices beyond ties."""
    whole = SparseBatch(
        [x for b in slice_vectors for x in b.indices],
        [x for b in slice_vectors for x in b.values],
    )
    one = SparseIndex(ids, whole, vocab).search(qvec, k=k)
    bad = [q for q, a, b in zip(qids, hits, one, strict=True) if not same_up_to_ties(a[:k], b)]
    return {"queries": len(qids), "k": k, "mismatched_queries": len(bad), "examples": bad[:5]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datasets", nargs="+", help='names; "a+b" shares one corpus encode')
    ap.add_argument("--model", required=True)
    ap.add_argument("--slice-docs", type=int, default=400_000)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--batch-tokens", type=int, default=16_384)
    ap.add_argument("--doc-top-k", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--q-len", type=int, default=64)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--check", nargs="*", default=[], help="datasets also searched as one index, compared"
    )
    ap.add_argument("--out", default="beir_splade_slices")
    ap.add_argument(
        "--hits-out", default=None, help="directory for each dataset's top-100 (ids and scores)"
    )
    a = ap.parse_args()
    faulthandler.enable()
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    from search_engine.bench.beir_splade import _weights_sha256, commit, merge_rows
    from search_engine.splade import device

    dev = a.device or device()
    args = {
        "slice_docs": a.slice_docs,
        "gpus": a.gpus,
        "batch_tokens": a.batch_tokens,
        "doc_top_k": a.doc_top_k or None,
        "max_length": a.max_length,
        "q_len": a.q_len,
        "amp": a.amp and dev == "cuda",
        "device": dev,
        "k": 100,
        "hits_out": a.hits_out,
    }
    sha = _weights_sha256(Path(a.model))
    bm25 = {
        r["dataset"]: r["ndcg@10"]
        for r in json.loads((RESULTS_DIR / "beir_bm25.json").read_text())["results"]
    }
    path = RESULTS_DIR / f"{a.out}.json"
    # saved after each group, so a late failure keeps the earlier rows; "a+b"
    # is one group: one corpus encoded once, searched with both query sets
    for group in a.datasets:
        names = group.split("+")
        new = (
            run_group(names, a.model, args, set(a.check) & set(names))
            if len(names) > 1
            else [run_dataset(names[0], a.model, args, check=names[0] in a.check)]
        )
        for row in new:
            row["model_sha256"] = sha
            if row["dataset"] in bm25:
                row["bm25_ndcg@10"] = bm25[row["dataset"]]
                row["delta_ndcg10_points"] = (row["ndcg@10"] - bm25[row["dataset"]]) * 100
            print(
                f"{row['dataset']}: nDCG@10 {row['ndcg@10']:.4f} "
                f"(BM25 {row.get('bm25_ndcg@10', float('nan')):.4f}) "
                f"{row['docs_per_s']:.0f} docs/s over {row['slices']} slices"
                + (
                    f", check {row['slice_check']['mismatched_queries']} mismatched"
                    if "slice_check" in row
                    else ""
                ),
                flush=True,
            )
        old = json.loads(path.read_text()) if path.exists() else {}
        rows = merge_rows(old.get("results", []), new)
        payload = {
            "model": a.model,
            "model_sha256": sha,
            "commit": commit(),
            "doc_top_k": args["doc_top_k"],
            "doc_max_length": args["max_length"],
            "amp_float16": args["amp"],
            "settings": {k: v for k, v in args.items() if k not in ("device", "hits_out")},
            "results": rows,
        }
        payload.update(shard_check(rows))
        save(a.out, payload)


def shard_check(rows: list[dict]) -> dict:
    """``{"shard_check": ...}``: the slices check summed over the rows that ran it."""
    checks = [r for r in rows if "slice_check" in r]
    if not checks:
        return {}
    return {
        "shard_check": {
            "datasets": [r["dataset"] for r in checks],
            "queries": sum(r["slice_check"]["queries"] for r in checks),
            "mismatched_queries": sum(r["slice_check"]["mismatched_queries"] for r in checks),
        }
    }


SAME = ("model_sha256", "doc_top_k", "doc_max_length", "amp_float16", "settings")


def merge_parts(parts: dict[str, dict]) -> dict:
    """One results file from several runs' files (``{name: payload}``), e.g. the
    large datasets scored over two Kaggle sessions. The runs must agree on
    ``SAME`` and score no dataset twice; each run's commit is kept by name."""
    first = next(iter(parts.values()))
    for name, p in parts.items():
        diff = [k for k in SAME if p.get(k) != first.get(k)]
        if diff:
            raise SystemExit(f"{name} differs from the first part in {diff}")
    rows = [r for p in parts.values() for r in p["results"]]
    keys = [(r["dataset"], r.get("q_len")) for r in rows]
    twice = sorted({k[0] for k in keys if keys.count(k) > 1})
    if twice:
        raise SystemExit(f"scored in more than one part: {twice}")
    return {
        "model": first.get("model"),
        **{k: first.get(k) for k in SAME},
        "parts": {
            name: {"commit": p.get("commit"), "datasets": [r["dataset"] for r in p["results"]]}
            for name, p in parts.items()
        },
        "results": rows,
        **shard_check(rows),
    }


def merge_main(argv: list[str]) -> None:
    """``merge OUT PART...``: write ``results/OUT.json`` from ``results/PART.json``."""
    out, names = argv[0], argv[1:]
    parts = {n: json.loads((RESULTS_DIR / f"{n}.json").read_text()) for n in names}
    save(out, merge_parts(parts))


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        merge_main(sys.argv[2:])
    else:
        main()
