"""Unscored: a cross-encoder's reranking speed and GPU memory, with no evaluation.

    python -m search_engine.bench.rerank_timing --base REPO --distil DIR --name NAME

For the fallback of the rerank13 row (a larger cross-encoder): how many
(query, passage) pairs a second a base model scores on one and on two GPUs,
and how much GPU memory it takes, before a prediction is frozen for it. The
pairs come from the pinned MS MARCO MarginMSE training data (each training
query with its positive and its negative passage), so no BEIR set and no test
query is read, and nothing is scored against judgments. A second set holds
the same queries with passages long enough that every pair fills ``max_len``
tokens: the slowest case (ArguAna's pairs are like that).

The model is the pinned base with a fresh one-logit head: its scores mean
nothing, but a trained head costs the same time. Scoring is
``rerank13.score_pairs``, the code the scored sessions rerank with. Writes
``results/<name>.json``: pairs per second for each set and GPU count, the
load time apart, and each GPU's peak allocated memory.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

from search_engine.bench.rerank13 import score_pairs
from search_engine.bench.train_splade import load_margin_triples
from search_engine.bench.util import machine, save
from search_engine.pins import revision_for


def margin_pairs(rows: list[tuple], n: int) -> tuple[list[str], list[str]]:
    """``n`` (query, passage) pairs: each row's query with its positive, then
    with its negative, until ``n``."""
    qs: list[str] = []
    ds: list[str] = []
    for r in rows:
        for passage in (r[1], r[2]):
            if len(qs) == n:
                return qs, ds
            qs.append(r[0])
            ds.append(passage)
    if len(qs) < n:
        raise SystemExit(f"{len(rows)} rows give {len(qs)} pairs, fewer than {n}")
    return qs, ds


def full_length(passages: list[str], words: int) -> list[str]:
    """Each passage repeated until it has at least ``words`` words, so with
    ``words`` well over ``max_len`` every pair is cut to exactly ``max_len``
    tokens."""
    out = []
    for p in passages:
        w = p.split() or ["x"]
        out.append(" ".join((w * (words // len(w) + 1))[:words]))
    return out


def peak_memory(gpus: int) -> list[int]:
    import torch

    return [torch.cuda.max_memory_allocated(g) for g in range(gpus)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="a pinned repo id (search_engine/pins.py)")
    ap.add_argument("--distil", type=Path, required=True, help="pinned margin data directory")
    ap.add_argument("--pairs", type=int, default=40_000, help="margin pairs timed per GPU count")
    ap.add_argument("--full-pairs", type=int, default=16_000, help="max_len pairs per GPU count")
    ap.add_argument("--gpus", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--name", required=True)
    a = ap.parse_args(argv)
    rev = revision_for(a.base)
    if rev is None:
        raise SystemExit(f"--base {a.base} is not a pinned repo (search_engine/pins.py)")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() < max(a.gpus):
        raise SystemExit(f"needs {max(a.gpus)} CUDA devices")
    rows = load_margin_triples(a.distil, (a.pairs + 1) // 2, a.seed)
    qs, ds = margin_pairs(rows, a.pairs)
    fq, fd = qs[: a.full_pairs], full_length(ds[: a.full_pairs], 4 * a.max_len)
    payload: dict[str, Any] = {
        "unscored": True,
        "what": "pairs/s and GPU memory of a base model with a fresh head; no evaluation",
        "base": a.base,
        "base_revision": rev,
        "pairs_source": "MS MARCO MarginMSE training rows (query with positive, then negative)",
        "settings": vars(a) | {"distil": str(a.distil)},
        "machine": machine(),
        "gpu": torch.cuda.get_device_name(0),
        "runs": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        tok = AutoTokenizer.from_pretrained(a.base, revision=rev)
        model = AutoModelForSequenceClassification.from_pretrained(
            a.base, revision=rev, num_labels=1
        )
        model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        payload["parameters"] = sum(p.numel() for p in model.parameters())
        del model
        lens = [len(x) for x in tok(fq[:200], fd[:200], truncation="longest_first",
                                    max_length=a.max_len)["input_ids"]]  # fmt: skip
        payload["full_set_tokens_min"] = min(lens)
        for gpus in a.gpus:
            for label, q, d in (("margin", qs, ds), ("full_length", fq, fd)):
                for g in range(gpus):
                    torch.cuda.reset_peak_memory_stats(g)
                _, load_s, score_s = score_pairs(q, d, tmp, a.max_len, a.batch, gpus, True, "cuda")
                run = {
                    "set": label,
                    "gpus": gpus,
                    "pairs": len(q),
                    "load_s": load_s,
                    "score_s": score_s,
                    "pairs_per_s": len(q) / score_s,
                    "peak_allocated_bytes": peak_memory(gpus),
                }
                payload["runs"].append(run)
                peak = max(run["peak_allocated_bytes"]) / 2**30
                print(f"{label} gpus={gpus}: {run['pairs_per_s']:.0f} pairs/s, peak {peak:.2f} GiB",
                      flush=True)  # fmt: skip
                save(a.name, payload)


if __name__ == "__main__":
    main()
