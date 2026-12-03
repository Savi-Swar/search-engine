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

Reference: Pyserini's Lucene BM25 (`k1 = 0.9`, `b = 0.4`, prebuilt `beir-v1.0.0-<dataset>.flat` index), run on this machine; the numbers match Pyserini's published BEIR reproduction table to four decimals. Our index is built from the same `title + " " + text`, and our `trec_eval`-compatible nDCG reproduces Pyserini's `trec_eval` output on Pyserini's own run files to four decimals. Quality numbers are deterministic; build time is the median of 5 runs with the min-max spread; latency is per-query, single-threaded, k = 100.

| Dataset | Docs | Queries | Pyserini (Lucene) BM25 | Ours, exact lengths | Delta | Ours, Lucene 1-byte norms | Delta | Ours R@100 / Pyserini R@100 | Build s (median, min-max of 5) | p50 / p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact | 5,183 | 300 | 0.6789 | 0.6777 | -0.12 | 0.6789 | +0.00 | 0.9253 / 0.9253 | 0.33 (0.26-0.34) | 0.08 / 0.22 |
| nfcorpus | 3,633 | 323 | 0.3218 | 0.3206 | -0.12 | 0.3217 | -0.01 | 0.2456 / 0.2457 | 0.20 (0.18-0.22) | 0.01 / 0.06 |
| fiqa | 57,638 | 648 | 0.2361 | 0.2353 | -0.08 | 0.2356 | -0.05 | 0.5400 / 0.5395 | 1.42 (1.37-1.81) | 0.50 / 1.49 |

Mean gap to Lucene: -0.10 nDCG@10 points with exact document lengths, -0.02 with Lucene's norm quantisation. Target was within 1.0 point on 5 datasets; 3 of 5 done.

**Where the gap comes from.** Two things differ from Lucene, both deliberate and both measured:

1. Lucene stores each document's length in one byte (`SmallFloat.intToByte4`: exact below 40 tokens, 4 significant bits above, rounded down). Our index keeps exact lengths. Switching the quantisation on (`InvertedIndex(lucene_norms=True)`, same index, no rebuild) closes the gap to 0.00 on SciFact and 0.01 on NFCorpus, so the 0.12-point difference there is entirely Lucene's lossy norms, not the index or the scorer.
2. The analyzer. Ours produces an identical token stream to Lucene's `EnglishAnalyzer` on 99.6% of 2,000 SciFact documents (same 33 stop words, possessive stripping, the original Porter stemmer run on every token as Lucene does). The remaining 0.4% is Lucene emitting symbol tokens such as `©`, `®` and `™`, which never match a query. This accounts for the residual 0.05 on FiQA, whose user-written text has more such edge cases.

Scripts: `results/pyserini_bm25.json` records the reference command; `uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa --reference results/pyserini_bm25.json` reproduces the table and writes `results/beir_bm25.json`.

### HNSW recall and throughput

Vectors: 100,000 arXiv CS abstracts (`title. abstract`) embedded with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, cosine), 1,000 held-out abstracts as queries. Ground truth is exact search over the same float32 vectors. Both indexes use `M = 16`, `ef_construction = 200`. QPS is the median of 5 batch runs over the 1,000 queries with all 10 cores; latency is per query on one thread. Build time and peak RSS are measured in fresh subprocesses. hnswlib 0.8 is the reference for build time and memory; it is not in the serving path.

**Caveat on this run.** The machine's 1-minute load average was 64 (10 cores) while this ran, from an unrelated benchmark in another project. Recall numbers are unaffected; QPS, latency and build time are all pessimistic and the min-max spreads show it. The table will be re-measured on a quiet machine and this note removed.

| Library | ef | recall@10 | QPS, all cores (median, min-max of 5) | p50 / p99 ms, 1 thread |
|---|---:|---:|---:|---:|
| ours | 10 | 0.8788 | 22,685 (5,417-30,356) | 0.148 / 1.187 |
| ours | 20 | 0.9507 | 26,887 (17,595-28,788) | 0.204 / 1.063 |
| ours | 40 | 0.9840 | 12,143 (9,042-19,340) | 0.334 / 3.069 |
| ours | 80 | 0.9965 | 8,777 (5,698-16,307) | 0.583 / 8.352 |
| ours | 160 | 0.9993 | 4,754 (3,512-5,904) | 0.826 / 5.642 |
| ours | 320 | 0.9995 | 2,524 (1,019-3,520) | 1.440 / 7.852 |
| hnswlib | 10 | 0.8730 | 16,886 (6,788-17,121) | 0.291 / 6.490 |
| hnswlib | 20 | 0.9441 | 6,233 (5,164-7,357) | 0.402 / 16.154 |
| hnswlib | 40 | 0.9809 | 9,822 (9,394-13,239) | 0.720 / 17.778 |
| hnswlib | 80 | 0.9954 | 2,027 (1,849-4,418) | 1.403 / 48.156 |
| hnswlib | 160 | 0.9987 | 1,182 (764-1,346) | 3.726 / 116.943 |
| hnswlib | 320 | 0.9994 | 624 (467-839) | 5.152 / 81.531 |

| Library | Build s (fresh process) | Peak RSS |
|---|---:|---:|
| ours | 73.6 | 0.34 GiB |
| hnswlib | 89.3 | 0.18 GiB |

Reading: at `ef = 40` our index reaches recall@10 of 0.984 at 12k QPS; the roadmap target (recall 0.95 at 5k QPS, p99 under 20 ms) is met at 100k vectors with a wide margin even on a loaded machine. Recall per `ef` matches hnswlib's within 0.006 at every point, which is the expected result for the same algorithm and the same neighbour-selection heuristic. The hnswlib throughput and p99 numbers in this table are not a fair picture of hnswlib: its macOS arm64 build has no NEON distance kernels and it was measured under the same load. Peak RSS for both includes the input array held by the benchmark process; ours also holds a second copy of the vectors during build, which is the 0.16 GiB difference and is the first thing to remove.

The 1M-vector run is in progress; its table goes here with the same columns.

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
