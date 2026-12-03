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
| scifact | 5,183 | 300 | 0.6789 | 0.6777 | -0.12 | 0.6789 | +0.00 | 0.9253 / 0.9253 | 0.25 (0.23-0.30) | 0.07 / 0.17 |
| nfcorpus | 3,633 | 323 | 0.3218 | 0.3206 | -0.12 | 0.3217 | -0.01 | 0.2456 / 0.2457 | 0.17 (0.17-0.21) | 0.01 / 0.06 |
| fiqa | 57,638 | 648 | 0.2361 | 0.2353 | -0.08 | 0.2356 | -0.05 | 0.5400 / 0.5395 | 1.33 (1.32-1.33) | 0.48 / 1.46 |
| arguana | 8,674 | 1406 | 0.3970 | 0.4032 | +0.62 | 0.3995 | +0.25 | 0.9324 / 0.9324 | 0.30 (0.30-0.30) | 1.22 / 2.96 |
| scidocs | 25,657 | 1000 | 0.1490 | 0.1498 | +0.08 | 0.1491 | +0.01 | 0.3473 / 0.3477 | 1.26 (1.26-1.33) | 0.20 / 0.67 |
| trec-covid | 171,332 | 50 | 0.5947 | 0.5946 | -0.01 | 0.5930 | -0.17 | 0.1090 / 0.1091 | 6.53 (6.26-6.83) | 1.57 / 5.50 |
| quora | 522,931 | 10000 | 0.7886 | 0.7888 | +0.02 | 0.7888 | +0.02 | 0.9733 / 0.9733 | 1.69 (1.55-1.85) | 1.99 / 8.22 |
| touche2020 | 382,545 | 49 | 0.4422 | 0.4364 | -0.58 | 0.4394 | -0.28 | 0.5915 / 0.5822 | 27.62 (21.44-37.90) | 1.84 / 6.00 |

Mean gap to Lucene over the eight datasets: -0.02 nDCG@10 points with exact document lengths, -0.03 with Lucene's norm quantisation; the largest single gaps are 0.62 (ArguAna, in our favour) and 0.58 (Touché-2020, against). **The quarter's target, within 1.0 point of Lucene on 5 BEIR datasets, is met, and holds on all 8 of the 13 BEIR datasets run so far.** These runs used one Rayon thread (load average 2-5 at start, the machine was shared); the earlier all-core run gave identical quality numbers and 1-2x lower latency. The five remaining datasets (NQ, DBpedia, HotpotQA, FEVER, Climate-FEVER) have 2.7M to 5.4M documents each; their Pyserini reference numbers are already in `results/pyserini_bm25.json` (all match the published table) and our index builds on them are queued for a quiet-machine slot.

**Where the gap comes from.** Two things differ from Lucene, both deliberate and both measured:

1. Lucene stores each document's length in one byte (`SmallFloat.intToByte4`: exact below 40 tokens, 4 significant bits above, rounded down). Our index keeps exact lengths. Switching the quantisation on (`InvertedIndex(lucene_norms=True)`, same index, no rebuild) closes the gap to 0.00 on SciFact and 0.01 on NFCorpus, so the 0.12-point difference there is entirely Lucene's lossy norms, not the index or the scorer.
2. ArguAna's queries are themselves corpus documents, so like Pyserini's `--remove-query` the harness drops a hit whose id equals the query id; without that step we score 0.30 instead of 0.40, which is the whole of the first number we saw.
3. The analyzer. Ours produces an identical token stream to Lucene's `EnglishAnalyzer` on 99.6% of 2,000 SciFact documents (same 33 stop words, possessive stripping, the original Porter stemmer run on every token as Lucene does). The remaining 0.4% is Lucene emitting symbol tokens such as `©`, `®` and `™`, which never match a query. This accounts for the residual 0.05 on FiQA, whose user-written text has more such edge cases.

Scripts: `results/pyserini_bm25.json` records the reference command; `uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa --reference results/pyserini_bm25.json` measures the datasets named and merges them into `results/beir_bm25.json` (`--table-only` re-renders the table).

### Hybrid fusion and reranking on BEIR (nDCG@10)

Dense retrieval: `BAAI/bge-small-en-v1.5` (384-d) encoded on MPS, served from our HNSW (`M = 16`, `ef_construction = 200`, `ef = 256`, k = 100). Fusion: reciprocal rank fusion, `k = 60`, over the BM25 and dense top-100. Reranker: zero-shot `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top-100 of the list named. Deltas are nDCG@10 points over our BM25. Quality numbers are deterministic given the model weights; no timing is claimed here.

| Dataset | BM25 (ours) | Dense | RRF (delta) | BM25 + rerank (delta) | RRF + rerank (delta) |
|---|---:|---:|---:|---:|---:|
| scifact | 0.6777 | 0.7005 | 0.7247 (+4.70) | 0.6870 (+0.94) | 0.6888 (+1.11) |
| nfcorpus | 0.3206 | 0.3433 | 0.3620 (+4.14) | 0.3516 (+3.10) | 0.3526 (+3.20) |
| fiqa | 0.2353 | 0.3881 | 0.3580 (+12.26) | 0.3478 (+11.24) | 0.3696 (+13.43) |

Mean over the three datasets: RRF +7.03, BM25 + rerank +5.09, RRF + rerank +5.91. The roadmap target of +5 over BM25 is met by RRF alone on the three-dataset mean, driven by FiQA; on SciFact and NFCorpus RRF gives +4.7 and +4.1.

**Negative result.** The zero-shot MS MARCO cross-encoder makes the fused list *worse* on SciFact (0.7247 to 0.6888) and NFCorpus (0.3620 to 0.3526): a 6-layer reranker trained on web passages does not transfer to scientific claims and nutrition questions as well as the bi-encoder it is reranking. It helps on FiQA (+1.2 over RRF). This is why the roadmap item is a *fine-tuned* reranker; the fine-tuning on MS MARCO with our own hard negatives is the next step, and the zero-shot numbers stay here as the baseline it has to beat.

Script: `uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus fiqa` writes `results/beir_hybrid.json`.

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

### Answer layer: citation precision (model-judged, in progress)

Corpus: the first 100,000 arXiv `cs.*` abstracts, BM25 top-5 passages per question. Questions: 200, one per sampled abstract, written by the local model from the abstract (`eval/answers/questions.jsonl`, provenance recorded); the source abstract is in the top-5 for all 200. Answer model and judge are both free local models through Ollama. The metric is citation precision: of the (sentence, cited passage) pairs, the fraction the judge marks as supported. **The roadmap metric is human-judged; every number here is model-judged** and the judged pairs are in `eval/answers/` for labelling (HANDOFF item 2). Each run also calibrates its judge: a sentence against the abstract that contains it (must be yes), against a random abstract (must be no), against the abstract's nearest BM25 neighbour (hard negative).

| Answer model | Judge | Questions | Abstained | Cited pairs | Precision | Judge calibration (contained / random / neighbour) | Note |
|---|---|---:|---:|---:|---:|---|---|
| qwen2.5 3B | qwen2.5 3B | 200 | 6 | 353 | 0.334 | not run | prompt showed a literal `[1][3]` example; the model copied it on 143 of 210 sentences, so passage 3 was cited 124 times and supported once |
| qwen2.5 3B | qwen2.5 3B | 200 | 85 | 130 | 0.238 | 0.14* / 1.00 / - | example removed; the 3B model now abstains on 42% of questions it could answer |
| qwen2.5 3B | qwen2.5 7B | 20 | 9 | 13 | 0.769 | - | same answers, larger judge |
| qwen2.5 7B | qwen2.5 7B | 20 | 2 | 25 | **0.960** | 1.00 / 1.00 / 0.95 | the configuration the full run will use |

\* The first calibration used the first sentence of an abstract against the rest of it as the positive; first sentences are background that the rest does not entail, so this measured the test set, not the judge. The 3B judge accepts 100% of contained sentences and rejects 100% of random pairs on the current set (40 pairs each, `results/`); it is strict, not broken.

Reading: the 7B model is on track for the 90% target and the 3B model is not, and the judge matters as much as the answerer (0.238 vs 0.769 for the same 3B answers). The full 200-question run with the 7B model needs about 5 GB of unified memory and an hour of GPU time, and is scheduled for a quiet slot on this shared machine; the two 20-question probes above are too small to claim more than the direction. Negative results kept: the parroted example, and an NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`) tried as a deterministic judge, which accepted only 22% of literally contained sentences.

Script: `uv run python -m search_engine.bench.answer_eval --n 200 --model qwen2.5:7b-instruct` writes `results/answer_eval.json` (partial files every 10 questions) and `eval/answers/judgements_todo.jsonl`; `--rejudge <file> --judge-model <m>` re-scores a run's pairs with another judge.

### Query understanding: spelling correction and autocomplete

Both are in the Rust core and work on surface words, not stems. The speller is SymSpell-style (symmetric deletes, Damerau-Levenshtein verification, maximum distance 2) over the vocabulary of the first 100,000 arXiv CS abstracts (110,979 words). Accuracy is measured on synthetic typos: 2,000 vocabulary words with count >= 5 and length >= 4, each given one random edit (delete, insert, substitute or adjacent transpose) and, separately, two. Autocomplete is a sorted table over the 99,802 titles with the top-10 of every one- and two-character prefix precomputed; prefixes are cut from real titles. Single thread, release build, load average 2.8 at start.

| Component | Measurement | Result | p50 / p99 latency |
|---|---|---:|---:|
| Speller | top-1 recovers the word, 1 edit | 0.809 (2,000 typos) | 0.017 / 0.44 ms |
| Speller | top-1 recovers the word, 2 edits | 0.600 (1,953 typos) | 0.015 / 0.40 ms |
| Autocomplete | k = 10, prefix length 1-2 (precomputed) | 9.9 / 8.0 results on average | 0.0006 / 0.004 ms |
| Autocomplete | k = 10, prefix length 3 (range scan) | 4.7 results on average | 0.0007 / 0.038 ms |
| Autocomplete | k = 10, prefix length 4-8 | 1.3-2.9 results | < 0.001 / < 0.02 ms |

The roadmap's autocomplete target (p99 under 10 ms) is met by three orders of magnitude at this scale; the table is 100k titles, and the scan for a three-character prefix grows with the corpus, so the number will be re-measured on the 2M-title demo. The speller's misses are mostly typos that land on, or one edit from, another real word that is more frequent (`model` with one substitution becomes `models` or `modal`); the number is what a frequency-ranked corrector does without a language model and is the baseline a context-aware corrector has to beat. Served as `/correct?q=` and `/suggest?q=&k=`, and `/search?...&correct=true` corrects before ranking. Script: `uv run python -m search_engine.bench.query_understanding` writes `results/query_understanding.json`.

### Live index: freshness and the cost of segments

The lexical index can be updated while serving (`search_engine.live.LiveIndex`, behind `SE_LIVE_INDEX` with `POST /index`, `POST /refresh`, `DELETE /index/{id}`): added documents sit in a buffer until a refresh turns them into a new immutable segment; deletes are tombstones; every segment is scored with the global collection statistics, so scores equal a single index's to 1e-5 (tested). Measured on the first 100,000 arXiv CS abstracts as the base segment plus 20 batches of 1,000, 500 title queries, k = 10, single thread, release build, load average 4.2 at start.

| Operation | Result |
|---|---:|
| Base segment, 100,000 docs: add + build | 5.8 s |
| Refresh of a 1,000-doc batch (add to visible) | p50 0.037 s, max 0.044 s |
| Search p50 / p99, 1 segment | 0.56 / 1.95 ms |
| Search p50 / p99, 11 segments | 0.77 / 2.50 ms |
| Search p50 / p99, 21 segments | 1.05 / 3.32 ms |
| Merge of 120,000 docs into one segment | 4.5 s |
| Search p50 / p99 after the merge | 0.66 / 2.30 ms |

The roadmap's "updates visible within 60 s" is met by three orders of magnitude at this scale: an update is visible as soon as its refresh returns, and a 1,000-document refresh is 40 ms. The cost of freshness is the extra segments (about +2.5% p50 per segment here, from one more dictionary lookup and heap merge per query), paid back by a merge. Not measured yet: concurrent reads during a refresh (the Python layer swaps the segment list in one assignment, there is no lock) and the 2M-document scale. Script: `uv run python -m search_engine.bench.live` writes `results/live_index.json`.

### Distributed index: shards, replicas, coordinator

`search_engine.coordinator` fronts any number of shard groups, each a plain `search_engine.serve` process over a slice of the corpus with one or more replicas (`SE_SHARDS="http://a;http://b1,http://b2"`). A query is two round trips: `GET /stats?q=` on one replica per group, summed into the collection statistics of the whole corpus (documents, total length, per-term document frequency), then `GET /search?q=&stats=` on one replica per group so every shard scores with the global statistics, as Lucene does per segment. The coordinator merges by score. Replicas rotate; one that fails is skipped for a cooldown and the next tried; a group with no reachable replica fails the query with 503 instead of returning a silently partial list.

Verified in-process (tests/test_coordinator.py): two shards over a split corpus return the same documents in the same order as one index over the whole corpus with scores equal to 1e-5; a dead replica listed first is failed over and then skipped while cooling down; a group with only dead replicas yields 503. Not measured yet: the cross-process cost of the second round trip and the QPS of a 2M-document, 4-shard layout on this machine (queued for a quiet-machine slot with the load generator). The 50M-document, 10k-QPS cluster target in the roadmap needs more than one machine and is not claimed.

### Click logging and interleaving

Online evaluation infrastructure for the learning-to-rank row: `/search?interleave=bm25,hybrid` merges two rankers' lists by team draft and tags each result with its team, `POST /click` records clicks against the returned `query_id`, and `/interleaving` reports wins per ranker with a 95% interval (`SE_CLICK_LOG` turns it on; the log is JSONL, no user identifiers). Before any real traffic exists, the harness is checked with simulated users on SciFact: ranker A is our BM25, ranker B is the same index with length normalisation off (`b = 0`), a known 1.2-point worse ranker (nDCG@10 0.6777 vs 0.6655). Users follow a cascade click model over the qrels (click a relevant result with p = 0.7, stop after a click with p = 0.5, never click a non-relevant one); impressions and clicks go through the same `ClickLog` the server writes.

| Simulated queries | Decided (not tied) | Win rate of A | 95% CI |
|---:|---:|---:|---:|
| 100 | 58 | 0.603 | 0.478-0.729 |
| 500 | 301 | 0.528 | 0.472-0.585 |
| 1,000 | 599 | 0.541 | 0.501-0.581 |
| 5,000 | 2,916 | 0.530 | 0.512-0.548 |

Reading: the harness detects the better ranker (the interval excludes 0.5 from about 1,000 queries), and a 1.2-point nDCG gap shows up as only a 53% team-draft win rate under this click model. The roadmap's 55%-wins target for the click-trained ranker therefore asks for a ranker clearly better than a one-point improvement, and a live test of it needs on the order of a thousand decided queries; the roadmap's real-user numbers (5,000 daily searches, retention) cannot be produced on this machine and are not claimed. Script: `uv run python -m search_engine.bench.interleaving_sim scifact --users 5000` writes `results/interleaving_sim.json`. The demo page runs the experiment named in `SE_INTERLEAVE` by default and does not show which ranker placed a result, so the label cannot bias the click.

## Demo

`docs/index.html` is a static page (GitHub Pages serves `docs/` from `main`) with search, autocomplete, spelling correction, cited answers and click logging, calling the API over HTTPS. The API runs on this Mac behind a free Cloudflare quick tunnel: no account, no domain, no hosting bill, up when the laptop is, and the page says so plainly when it is not. The page finds the API through `?api=https://...`, else `docs/api.json`, else `http://127.0.0.1:8000`.

```bash
uv run python -m search_engine.bench.build_demo --n 2000000 --fill-other --out data/demo   # BM25, speller, autocomplete, snippets
scripts/demo-tunnel.sh --dir data/demo            # API + tunnel; prints the public URL, writes docs/api.json
scripts/demo-tunnel.sh --dir data/demo --publish  # same, and pushes docs/api.json so the Pages site follows
```

A dense index (`dense.hnsw` + `dense_ids.json` in the same directory, from the embedding benchmark) adds the dense and hybrid modes and turns on the `bm25,hybrid` interleaving experiment. Verified locally on a 20k-document build in a browser: search with spelling correction, autocomplete, interleaved results with a click recorded and counted by `/interleaving`, the cited-answer box (with a scripted stand-in model), and the "not reachable" message. Not yet done: the 2M-document build and its embeddings (queued for a quiet-machine slot), turning on Pages, and a public tunnel run (see `HANDOFF.md`).

## How to run

```bash
uv sync                 # builds the Rust core via maturin
uv run pytest           # tests
uv run ruff check .     # lint
cargo test              # Rust unit tests
```

Benchmarks download datasets into the gitignored `data/` directory and write JSON into `results/`:

```bash
uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa --reference results/pyserini_bm25.json
uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus fiqa
uv run python -m search_engine.bench.embed --n 100000 --queries 1000
uv run python -m search_engine.bench.hnsw --vectors data/vectors/arxiv_cs_100000.npy
uv run python -m search_engine.bench.answer_eval --n 200
```

Serving (`/health`, `/search?q=&mode=bm25|dense|hybrid&k=`, `/answer?q=&k=`), configured by environment variables documented at the top of `src/search_engine/serve.py`:

```bash
SE_LEXICAL_INDEX=data/indexes/arxiv_cs_100000.idx SE_DOCS=data/arxiv/docs.jsonl uv run uvicorn search_engine.serve:app --port 8000
```

The answer layer needs a language model. The default is a free local one through [Ollama](https://ollama.com) (`brew install ollama`, `ollama pull qwen2.5:3b-instruct`); set `ANTHROPIC_API_KEY` to use Claude instead (costs are in `HANDOFF.md`). Nothing in this repository calls a paid service unless that key is set.

## Limits

- One machine. Sharding, replication and the live index are implemented and tested in-process, but every measured number comes from this Mac; multi-machine throughput is not claimed.
- The public demo is up only while this Mac runs the tunnel script, and its quick-tunnel hostname changes on every start.
- `f32` vectors only, held in RAM, at a measured 1,669 bytes per 384-dimensional vector including the graph. 100M such vectors would need 167 GB, so the 100M-vector study is scaled to this 16 GB machine: 1M arXiv vectors and the DEEP 10M benchmark against hnswlib and FAISS. The plan and the memory math are in `DESIGN.md` section 8; the 100M point is not claimed.
- Benchmarks run locally and the machine is shared. Every results JSON records the 1-minute load average at start, and tables taken under load say so.
- The reranker is zero-shot and hurts two of three datasets after fusion (see the negative result above); the fine-tuned reranker is not built yet.
- Citation precision is judged by a 3B local model, not by a human, until the judgement file in `eval/answers/` is labelled. The README names which number is which.
- The analyzer is English only and matches Lucene's `EnglishAnalyzer`, not a multilingual one.

## License

MIT.
