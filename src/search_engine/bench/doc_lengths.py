"""Document lengths of BEIR corpora in a model's wordpiece tokens.

Texts are joined as ``beir.iter_corpus`` joins them for every model here, and
counts include the ``[CLS]`` and ``[SEP]`` tokens, so ``share_over_128`` is the
share of documents that a 128-token training length would cut. No model runs:
only the tokenizer (a ``tokenizer.json``, whose sha256 is recorded).

``--msmarco N`` adds a row for MS MARCO training passages: the positive and
negative passages of N seeded random rows of the pinned ``MSMARCO_TRIPLETS``
file. Those come from the same passage collection as the MarginMSE data SPLADE
trains on, so the row estimates how many training passages a 128-token
``d_len`` cuts.

    uv run --with tokenizers python -m search_engine.bench.doc_lengths \\
        scifact nfcorpus arguana scidocs fiqa trec-covid \\
        --tokenizer data/models/splade-co-condenser-marco-kaggle/tokenizer.json
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
from pathlib import Path

from search_engine.beir import DATA_DIR, download, iter_corpus
from search_engine.bench.util import save
from search_engine.pins import MSMARCO_TRIPLETS


def summarize(lengths: list[int]) -> dict:
    s = sorted(lengths)
    n = len(s)
    return {
        "docs": n,
        "median_tokens": statistics.median(s),
        "p90_tokens": s[int(0.9 * (n - 1))],
        "share_over_128": sum(x > 128 for x in s) / n,
        "share_over_256": sum(x > 256 for x in s) / n,
    }


def main() -> None:
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--msmarco", type=int, default=0, help="rows of training triples to sample")
    ap.add_argument("--tokenizer", type=Path, required=True, help="a tokenizer.json")
    ap.add_argument("--out", default="beir_doc_lengths")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_truncation()
    tok.no_padding()  # a saved tokenizer may pad every text to one length
    rows = []
    for name in args.datasets:
        texts = [text for _, text in iter_corpus(download(name, args.data_dir))]
        row = {"dataset": name, **summarize([len(e.ids) for e in tok.encode_batch(texts)])}
        print(row, flush=True)
        rows.append(row)
    if args.msmarco:
        import numpy as np
        import pyarrow.parquet as pq

        table = pq.read_table(MSMARCO_TRIPLETS["local"], columns=["positive", "negative"])
        pick = np.random.default_rng(0).choice(table.num_rows, args.msmarco, replace=False)
        sample = table.take(np.sort(pick))
        texts = sample["positive"].to_pylist() + sample["negative"].to_pylist()
        lengths = [len(e.ids) for e in tok.encode_batch(texts)]
        row = {
            "dataset": "msmarco-train-passages",
            "source": {k: MSMARCO_TRIPLETS[k] for k in ("repo", "revision", "file")},
            "sampled_rows": args.msmarco,
            "seed": 0,
            **summarize(lengths),
        }
        print(row, flush=True)
        rows.append(row)
    payload = {
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "results": rows,
    }
    print(f"wrote {save(args.out, payload)}")


if __name__ == "__main__":
    main()
