# Design: a search and ranking engine with AI answers, from the inverted index up

Status: Dec 2026 to Feb 2027 quarter. This document is the plan; `README.md` carries the measured results as they land.

## 1. Problem

Modern search quality comes from a stack of components that are usually consumed as black boxes: a lexical index (Lucene), an approximate-nearest-neighbour index (FAISS, hnswlib), a fusion step, a neural reranker, and increasingly an LLM that writes an answer over the retrieved passages. The goal of this project is to build every layer of that stack myself, measure each one against the strongest open reference on public benchmarks, and finish with a public demo over a real corpus.

Concretely, the engine must:

1. Index text into an inverted index I wrote and rank with BM25, matching Lucene's nDCG@10 on BEIR to within one point.
2. Index dense embeddings into an HNSW graph I wrote, with no FAISS or hnswlib anywhere in the serving path, at recall@10 of at least 0.95 on 1M vectors while serving 5k QPS with p99 under 20 ms on the development machine.
3. Fuse lexical and dense candidates and rerank them with a cross-encoder, for at least +5 nDCG@10 over BM25 on the BEIR subsets used.
4. Answer questions over the top passages with citations, measured by citation precision on a hand-labelled question set.
5. Serve a 2M-document demo (arXiv CS abstracts) with end-to-end p99 under 100 ms.

The resume-level claim this quarter is: "BM25 within 1 nDCG@10 point of Lucene on BEIR; hand-written HNSW at 0.95 recall@10 over 1M vectors at 5k QPS; hybrid plus rerank +5 nDCG@10 over BM25; 90% citation precision."

## 2. Architecture

```
                 ┌──────────────────────────────────────────────────────┐
  documents ───▶ │ ingest: tokenize (Rust) ─▶ inverted index  (Rust)    │
                 │         embed (PyTorch) ─▶ HNSW graph      (Rust)    │
                 └──────────────────────────────────────────────────────┘
                                   │ on disk (mmap-able, versioned)
                                   ▼
  query ──▶ tokenize ──▶ BM25 top-k ──┐
        └─▶ embed    ──▶ HNSW top-k ──┤──▶ RRF / convex fusion ──▶ cross-encoder rerank ──▶ top-n
                                      │
                                      └──▶ answer layer: LLM over top-n, every sentence cites a passage id
```

### 2.1 Language split

- Rust core (`src/*.rs`, built with maturin into `search_engine._core`): tokenizer and analyzer, inverted index, BM25 scoring with document-at-a-time traversal, HNSW build and search, on-disk formats. Rust because the HNSW build over 1M vectors and the 2M-document BM25 index are both CPU bound, and the latency targets (p99 under 20 ms for ANN, under 100 ms end to end) are not reachable from the Python interpreter. Parallelism via `rayon`.
- Python package (`src/search_engine/`): BEIR dataset loading, evaluation (nDCG, recall, latency percentiles), embedding with sentence-transformers, fusion, reranking, the answer layer, the HTTP API, and benchmark scripts. Python because every model we call lives there and because the harness needs to be easy to read and audit.

The rule: anything on the per-query hot path that touches the index is Rust; anything that calls a model is Python.

### 2.2 Inverted index and BM25

Analyzer mirrors Lucene's `EnglishAnalyzer` so the comparison is about the index and the scorer, not the tokenizer: Unicode word segmentation (UAX #29), lowercase, Lucene's 33-word English stop list, Porter stemming. Document text is `title + " " + text`, the same as Pyserini's "flat" BEIR indexes.

Index layout: one dictionary (term to term id, sorted), per-term postings as `(doc_id, term_frequency)` pairs stored as delta-encoded varints, per-document lengths as `u32`, plus an external id table. Build is a single pass over the corpus with an in-memory map, then a sort and a sequential write. Lookup at query time is a binary search in the dictionary, then a sequential decode of each posting list.

Scoring: BM25 with Lucene's current formula (`idf = ln(1 + (N - n + 0.5) / (n + 0.5))`, `tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`), `k1 = 0.9`, `b = 0.4` to match Pyserini's defaults. Document-at-a-time traversal with a bounded min-heap for top-k. One deliberate difference from Lucene: we keep exact document lengths, where Lucene compresses lengths to one byte (`SmallFloat`), so we expect to differ from Lucene by a few tenths of a point in either direction. If the gap exceeds a point on any dataset we will add Lucene's norm quantisation as an option and re-measure. Block-max WAND is scheduled for the latency work on the 2M-document demo, not for the quality numbers.

### 2.3 HNSW

Standard Malkov and Yashunin construction: layered proximity graph, level assigned by `floor(-ln(U) * mL)` with `mL = 1 / ln(M)`, greedy descent through upper layers, beam search with `ef` at layer 0, heuristic neighbour selection (Algorithm 4 with `extendCandidates = false`, `keepPrunedConnections = true`), `M` neighbours per node on upper layers and `2M` on layer 0. Build is parallel over insertions with per-node locks on adjacency lists. Vectors are `f32`, row-major, in one contiguous buffer; distance kernels are hand-unrolled 8-wide loops for inner product, cosine (vectors pre-normalised) and L2 so that the compiler emits NEON on Apple silicon and AVX2 on x86. The graph is stored as fixed-capacity adjacency arrays so that search is pointer-chasing over one allocation. Search holds a visited bitset per query, reused through a pool.

Nothing in the serving path imports FAISS or hnswlib. They appear only in `bench/` as references.

### 2.4 Hybrid fusion

Two fusions, both evaluated: reciprocal rank fusion (`k = 60`) as the parameter-free baseline, and convex combination of min-max normalised scores with the weight tuned on a held-out BEIR dataset and fixed before evaluating on the others.

### 2.5 Reranker

Cross-encoder over `(query, passage)` pairs. Start from an open checkpoint (`cross-encoder/ms-marco-MiniLM-L-6-v2`) as the zero-shot baseline, then fine-tune on MS MARCO with hard negatives mined from our own BM25 and HNSW candidates. Reranks the top 100 fused candidates. The measured claim is the delta over BM25 at the same candidate depth.

### 2.6 Answer layer

Given the top-n reranked passages, an LLM writes an answer where every sentence carries one or more passage ids as citations; sentences with no citation, or citing a passage that was not provided, are dropped by the parser. Metric is citation precision: of the cited (sentence, passage) pairs, the fraction a judge marks as supported. The 200-question set is generated over the arXiv CS demo corpus (one question per sampled abstract, provenance recorded) and checked into the repo in `eval/answers/`, with every judged pair in a file that a human can label.

The model is pluggable and the default costs nothing: a local open model through Ollama. Two things were learnt building this and are kept as rules. First, the judge is part of the measurement and has to be calibrated: every run judges a sample of sentences against the abstract that contains them (must be yes), against a random abstract (must be no) and against the abstract's nearest BM25 neighbour (a topically related hard negative), and the three rates are stored next to the precision number. An NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`) was tried as a deterministic judge and rejected: it accepted only 22% of sentences literally contained in the passage, because abstract-length premises are far from its training distribution. Second, a small model copies whatever citation example the prompt shows; a literal `[1][3]` in the instructions produced `[1][3]` on two thirds of all sentences regardless of content. The prompt describes the format without a concrete example.

### 2.7 Serving

FastAPI process holding the Rust indexes in memory (`search_engine.serve`, configured by `SE_*` environment variables). Endpoints:

- `GET /health`: loaded modes, document and vector counts, the advertised interleaving experiment.
- `GET /search?q=&mode=bm25|dense|hybrid&k=`: with `correct=true` (spelling correction first), `stats=` (global collection statistics from a coordinator) or `interleave=a,b` (team-draft merge, returns a `query_id`).
- `GET /answer?q=&mode=&k=`: cited answer over the top passages; uncited sentences dropped, abstention allowed.
- `GET /suggest?q=`, `GET /correct?q=`: autocomplete and spelling correction.
- `GET /stats?q=`: this process's collection statistics for the query terms (the coordinator's first round trip).
- `POST /index`, `POST /refresh`, `DELETE /index/{id}`: live-index updates (`SE_LIVE_INDEX`).
- `POST /click`, `GET /interleaving`: click logging and the win-rate report.

`search_engine.coordinator` serves the same `/search` over shard groups. Latency is measured in-process at the handler and externally with a load generator (`bench/load.py`); both are reported. CORS is open (`SE_CORS_ORIGINS` narrows it) because the demo frontend is a static page on another origin and the API exposes only public read-only search plus anonymous click logging.

The public demo is a static page on GitHub Pages and this API on the Mac behind a free Cloudflare quick tunnel (`scripts/demo-tunnel.sh`). Nothing is hosted or paid for; the trade-off is that the demo is up only while the laptop runs it.

## 3. Corpus plan

- Evaluation: BEIR, loaded in its native format (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`) from the public mirror into a gitignored `data/` directory. This quarter: SciFact (5.2k docs), NFCorpus (3.6k), FiQA-2018 (57k), then ArguAna (8.7k) and SCIDOCS (25k) to reach the five datasets the quarterly target names. TREC-COVID (171k) and NQ (2.68M) follow when the index is on disk.
- ANN evaluation: embeddings of arXiv CS abstracts from an open model (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, cosine), 100k then 1M vectors, 1k held-out queries, ground truth by exact brute-force search.
- Demo: 2M arXiv CS abstracts from the arXiv metadata snapshot (Kaggle, CC0), restricted to `cs.*` primary categories. The snapshot is downloaded once into `data/` and never committed.

## 4. Evaluation methodology

Every number in `README.md` follows these rules.

- Machine named: Apple M4 (10 cores), 16 GB unified memory, macOS 27, single process unless stated. CI runs the tests, not the benchmarks; benchmark numbers are produced locally and the JSON written next to the code in `results/`.
- BM25 quality: nDCG@10 computed with `pytrec_eval` from a TREC run file we write, against the official qrels, exactly as Pyserini's `trec_eval` wrapper does it. Reference is Pyserini's Lucene BM25 (`k1 = 0.9`, `b = 0.4`) on its prebuilt `beir-v1.0.0-<dataset>.flat` index, run on this machine with the same command Pyserini's reproduction docs give; the published two-click reproduction numbers are quoted alongside as a check that the local run reproduces them. The quantity reported is our nDCG@10 minus Pyserini's, per dataset.
- ANN quality: recall@10 is the mean over queries of `|returned ∩ true top-10| / 10`, with ties in true distance broken by including all tied ids. Ground truth is exact search over the same `f32` vectors. We sweep `ef` and report the full recall-versus-QPS curve, and quote the recall at the operating point that reaches the QPS target.
- Throughput and latency: QPS is measured with all cores busy (one query per task, a thread pool of size equal to the core count), over at least 10k queries after a 1k-query warm-up. Latency percentiles (p50, p99) are per-query wall time measured single-threaded, since a p99 under load is a different quantity and will be labelled as such when reported.
- Build time and memory: build wall time and peak resident set size, each measured in a fresh process, for our HNSW and for hnswlib at the same `M` and `ef_construction`.
- Noise floor: every benchmark is run 5 times; the table shows the median and the min-to-max spread. A difference smaller than the spread is reported as "no difference".
- Negative results are kept. If a component misses its target, the number and the reason go in the README.

## 5. Targets for Dec 2026 to Feb 2027

From the roadmap, in the order they will be built:

| Component             | Target                                                     | Reference                                          |
| --------------------- | ---------------------------------------------------------- | -------------------------------------------------- |
| Inverted index + BM25 | within 1.0 nDCG@10 of Lucene on 5 BEIR datasets            | Pyserini BM25, `k1 = 0.9`, `b = 0.4`               |
| HNSW                  | recall@10 of 0.95 on 1M vectors at 5k QPS, p99 under 20 ms | brute force (recall); hnswlib (build time, memory) |
| Hybrid + reranker     | +5 nDCG@10 over BM25                                       | our own BM25 on the same datasets                  |
| Answer layer          | 90% citation precision on 200 questions                    | hand judgements                                    |
| 2M-document demo      | end-to-end p99 under 100 ms                                | measured with a load generator                     |

## 6. Risks

- Tokenizer drift from Lucene. Small differences in word segmentation, stop list or stemmer produce nDCG differences that look like index bugs. Mitigation: a test that tokenizes a fixed sample of 1,000 BEIR documents with our analyzer and with Lucene's `EnglishAnalyzer` via Pyserini and asserts identical token streams on at least 99% of them.
- Memory on 1M vectors. 1M × 384 × 4 bytes is 1.5 GB for the vectors alone, plus the graph (about 1M × 32 × 4 bytes at `M = 16`). Fits in 16 GB with room for brute-force ground truth, but the 2M-document demo with both indexes will need care. Mitigation: `f32` only this quarter, memory-map the index files, quantise later.
- Embedding throughput. Encoding 1M abstracts with MiniLM on this machine is on the order of ten minutes on the GPU path; 2M is twenty. Acceptable, but it rules out larger models for the demo corpus this quarter.
- Reranker fine-tuning time. MS MARCO fine-tuning of a 6-layer cross-encoder on a laptop is hours per epoch. Mitigation: zero-shot checkpoint first, fine-tune on a subsample, report both.
- Citation-precision judging is manual. 200 questions × several citations each is a few hours of labelling. Mitigation: label once, check the judgements into the repo, never regenerate silently.
- Scale claims that outrun the machine. 10k QPS and 50M documents are next quarter's distributed targets and are explicitly not claimed here.

## 7. Out of scope this quarter

Sharding and replication, the learned-sparse retriever, query understanding (spelling, autocomplete), click logging and online learning-to-rank, incremental index updates, the 100M-vector study, product quantisation, and any public launch. Each is a later-quarter item in the roadmap.
