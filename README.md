# search-engine

A search and ranking engine with AI answers, built from the inverted index up. Lexical index and BM25, HNSW vector index, hybrid fusion, cross-encoder reranking and a cited-answer layer, each written here and each measured against the strongest open reference on public benchmarks.

## Problem

Search quality is usually assembled from black boxes: Lucene for text, FAISS or hnswlib for vectors, a reranker from a model hub. This project builds every layer itself, in Rust where the hot path is and Python where the models are, and reports how far each layer is from the reference it replaces. The design and evaluation rules are in [DESIGN.md](DESIGN.md).

## Planned result (Dec 2026 to Feb 2027)

| Component                              | Target                                                | Reference                                      |
| -------------------------------------- | ----------------------------------------------------- | ---------------------------------------------- |
| Inverted index + BM25                  | within 1.0 nDCG@10 of Lucene on 5 BEIR datasets       | Pyserini BM25 (`k1 = 0.9`, `b = 0.4`)          |
| HNSW (no FAISS, no hnswlib in serving) | recall@10 ≥ 0.95 on 1M vectors at 5k QPS, p99 < 20 ms | brute force; hnswlib for build time and memory |
| Hybrid fusion + reranker               | +5 nDCG@10 over BM25                                  | our BM25                                       |
| Answer layer with citations            | 90% citation precision on 200 questions               | hand judgements                                |
| 2M-document arXiv CS demo              | end-to-end p99 < 100 ms                               | load generator                                 |

## Results

Filled in with measured numbers only. Machine: Apple M4 (10 cores), 16 GB, macOS 27. Each table names its reference and its noise floor.

### BM25 on BEIR (nDCG@10)

Not yet measured.

### HNSW recall and throughput

Not yet measured.

## How to run

```bash
uv sync                 # builds the Rust core via maturin
uv run pytest           # tests
uv run ruff check .     # lint
cargo test              # Rust unit tests
```

Benchmarks download datasets into the gitignored `data/` directory and write JSON into `results/`:

```bash
uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa
uv run python -m search_engine.bench.hnsw --n 100000
```

## Limits

To be written as results land. Known at the start: single machine, `f32` vectors only, no incremental updates, benchmarks run locally and not in CI.

## License

MIT.
