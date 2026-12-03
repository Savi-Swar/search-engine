# search-engine

A search and ranking engine with AI answers, built from the inverted index up. Lexical index and BM25, HNSW vector index, hybrid fusion, cross-encoder reranking and a cited-answer layer, each written here and each measured against the strongest open reference on public benchmarks.

## Problem

Search quality is usually assembled from black boxes: Lucene for text, FAISS or hnswlib for vectors, a reranker from a model hub. This project builds every layer itself, in Rust where the hot path is and Python where the models are, and reports how far each layer is from the reference it replaces. The design and evaluation rules are in [DESIGN.md](DESIGN.md).

## Targets

From the roadmap. The first block is this quarter's scope; the rest are later rows built early, and the README says for each which part is measured.

| Component | Target | Reference |
| --- | --- | --- |
| Inverted index + BM25 | within 1.0 nDCG@10 of Lucene on 5 BEIR datasets | Pyserini BM25 (`k1 = 0.9`, `b = 0.4`) |
| HNSW (no FAISS, no hnswlib in serving) | recall@10 ≥ 0.95 on 1M vectors at 5k QPS, p99 < 20 ms | brute force; hnswlib for build time and memory |
| Hybrid fusion + reranker | +5 nDCG@10 over BM25 | our BM25 |
| Answer layer with citations | 90% citation precision on 200 questions | hand judgements |
| arXiv demo, 2M documents | end-to-end p99 < 100 ms | load generator |
| Query understanding (later row) | autocomplete p99 < 10 ms | none |
| Live index (later row) | updates visible within 60 s | none |
| Interleaving (later row) | a click-trained ranker wins ≥ 55% of comparisons | the offline ranker |
| Distributed index (later row) | 50M documents, 10k QPS, p99 < 50 ms | needs a cluster; not claimed here |

## Results

Measured numbers only, all on one machine (Apple M4, 10 cores, 16 GB, macOS 27) that other projects share. Every table below is rendered from a committed file in `results/` by `python -m search_engine.readme`; every number written into the prose is listed in `tests/readme_numbers.toml` with the results value it comes from, and CI fails if either drifts. Each results file records the load average, Rayon thread count and extension build profile at the start of its run, except `hnsw_100000.json`, which predates that recording.

### BM25 on BEIR (nDCG@10)

Reference: Pyserini's Lucene BM25 (`k1 = 0.9`, `b = 0.4`, prebuilt `beir-v1.0.0-<dataset>.flat` index), run on this machine with the command recorded in `results/pyserini_bm25.json`. Our index is built from the same `title + " " + text`. Our nDCG@10 equals `trec_eval`'s on Pyserini's own SciFact run for every query, to the four decimals `trec_eval` prints (`tests/test_trec_eval_fixture.py`). Quality numbers are deterministic; build time is the median of 5 builds with the min-max spread; latency is per query on one thread, `k = 100`. The last column is the Rayon thread count and the one-minute load average when that dataset's run started.

<!-- BEGIN GENERATED: beir_bm25 -->
| Dataset | Docs | Queries | Pyserini (Lucene) BM25 | Ours, exact lengths | Delta | Ours, Lucene 1-byte norms | Delta | Ours R@100 / Pyserini R@100 | Build s (median, min-max of 5) | p50 / p99 ms | Threads / load at start |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact | 5,183 | 300 | 0.6789 | 0.6777 | -0.12 | 0.6789 | +0.00 | 0.9253 / 0.9253 | 0.23 (0.23-0.24) | 0.07 / 0.20 | 1 / 3.1 |
| nfcorpus | 3,633 | 323 | 0.3218 | 0.3206 | -0.12 | 0.3217 | -0.01 | 0.2456 / 0.2457 | 0.18 (0.18-0.18) | 0.01 / 0.07 | 1 / 2.9 |
| fiqa | 57,638 | 648 | 0.2361 | 0.2353 | -0.08 | 0.2356 | -0.05 | 0.5400 / 0.5395 | 1.35 (1.34-1.41) | 0.51 / 1.55 | 1 / 2.9 |
| arguana | 8,674 | 1,406 | 0.3970 | 0.4032 | +0.62 | 0.3995 | +0.25 | 0.9324 / 0.9324 | 0.31 (0.30-0.31) | 1.39 / 3.37 | 1 / 2.9 |
| scidocs | 25,657 | 1,000 | 0.1490 | 0.1498 | +0.08 | 0.1491 | +0.01 | 0.3473 / 0.3477 | 1.29 (1.25-1.37) | 0.20 / 0.61 | 1 / 2.7 |
| trec-covid | 171,332 | 50 | 0.5947 | 0.5946 | -0.01 | 0.5930 | -0.17 | 0.1090 / 0.1091 | 6.09 (5.99-6.20) | 1.61 / 5.96 | 1 / 2.5 |
| quora | 522,931 | 10,000 | 0.7886 | 0.7888 | +0.02 | 0.7888 | +0.02 | 0.9733 / 0.9733 | 1.49 (1.48-1.52) | 1.73 / 6.70 | 1 / 2.4 |
| touche2020 | 382,545 | 49 | 0.4422 | 0.4364 | -0.58 | 0.4394 | -0.28 | 0.5915 / 0.5822 | 21.73 (19.73-23.04) | 1.69 / 5.78 | 1 / 2.5 |
<!-- END GENERATED: beir_bm25 -->

Mean gap to Lucene over the 8 datasets: -0.02 nDCG@10 points with exact document lengths and -0.03 with Lucene's norm quantisation. The largest gaps are +0.62 on ArguAna and -0.58 on Touché-2020. **The quarter's target, within 1.0 point of Lucene on 5 BEIR datasets, is met on all 8 of the 13 BEIR datasets run so far** (`tests/test_beir_regression.py` fails if any row leaves that band). Pyserini references for the other 5 (NQ, DBpedia, HotpotQA, FEVER, Climate-FEVER) are in `results/pyserini_bm25.json`; our runs on them are queued for a quiet-machine slot.

**Where the gap comes from.** Three things differ from Lucene:

1. Lucene stores each document's length in one byte (`SmallFloat.intToByte4`: exact below 40 tokens, 4 significant bits above, rounded down); our index keeps exact lengths. With the quantisation switched on (`InvertedIndex(lucene_norms=True)`, same index) SciFact matches Lucene exactly, so the gap there is Lucene's lossy norms, not the index or the scorer.
2. ArguAna's queries are themselves corpus documents, so like Pyserini's `--remove-query` the harness drops a hit whose id equals the query id; without that step every query's top hit is itself.
3. The analyzer. Against the token streams Pyserini's Lucene analyzer produces for the first 2,000 SciFact documents, ours is identical on 1,992 of them; every difference is a symbol token Lucene keeps and we drop, which never matches a query (`tests/test_analyzer_lucene.py` checks a committed 200-document sample; `results/analyzer_agreement.json` has the full run).

<!-- BEGIN GENERATED: analyzer_agreement -->
| Documents | Identical token streams | Lucene tokens | Only in Lucene | Only in ours |
|---:|---:|---:|---|---:|
| 2,000 | 1,992 (99.6%) | 321,532 | 9 (`©` x4, `↔` x2, `®` x2, `™` x1) | 0 |
<!-- END GENERATED: analyzer_agreement -->

Scripts: `RAYON_NUM_THREADS=1 uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa --reference results/pyserini_bm25.json` measures the datasets named and merges them into `results/beir_bm25.json`; `bench/analyzer_agreement.py` takes a Lucene token file (generator in the test's docstring).

### Hybrid fusion and reranking on BEIR (nDCG@10)

Dense retrieval: `BAAI/bge-small-en-v1.5` (`384`-dimensional) encoded on MPS, served from our HNSW (`M = 16`, `ef_construction = 200`, `ef = 256`, `k = 100`). Fusion: reciprocal rank fusion, `k = 60`, over the BM25 and dense top-100. Convex fusion is implemented and unit-tested but not tuned or reported. Reranker: zero-shot `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top-100 of the list named. Deltas are nDCG@10 points over our BM25. Quality numbers are deterministic given the model weights; no timing is claimed here.

<!-- BEGIN GENERATED: beir_hybrid -->
| Dataset | BM25 (ours) | Dense | RRF (delta) | BM25 + rerank (delta) | RRF + rerank (delta) |
|---|---:|---:|---:|---:|---:|
| scifact | 0.6777 | 0.7005 | 0.7247 (+4.70) | 0.6870 (+0.94) | 0.6888 (+1.11) |
| nfcorpus | 0.3206 | 0.3433 | 0.3620 (+4.14) | 0.3516 (+3.10) | 0.3526 (+3.20) |
| fiqa | 0.2353 | 0.3881 | 0.3580 (+12.26) | 0.3478 (+11.24) | 0.3696 (+13.43) |
<!-- END GENERATED: beir_hybrid -->

Mean over the three datasets: RRF +7.03, BM25 + rerank +5.09, RRF + rerank +5.91. The +5 target is met by RRF alone on the three-dataset mean, driven by FiQA; on SciFact and NFCorpus RRF alone gives +4.70 and +4.14.

**Negative result.** The zero-shot MS MARCO cross-encoder makes the fused list *worse* on SciFact and NFCorpus: a small reranker trained on web passages transfers to scientific claims and nutrition questions less well than the bi-encoder it reranks. It helps on FiQA. This is why the roadmap item is a *fine-tuned* reranker; the zero-shot numbers stay as the baseline it has to beat.

Script: `uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus fiqa` (needs `uv sync --group bench`) writes `results/beir_hybrid.json`.

### HNSW recall and throughput

Vectors: 100,000 arXiv CS abstracts (`title. abstract`) embedded with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, cosine), 1,000 held-out abstracts as queries. Ground truth is exact search over the same float32 vectors. Both indexes use `M = 16`, `ef_construction = 200`. QPS is the median of 5 batch runs over the 1,000 queries on the full thread pool after a 200-query warm-up; latency is per query on one thread. Build time and peak RSS are measured in fresh subprocesses. hnswlib is the reference for build time and memory; it is not in the serving path.

**Caveat on this run.** `results/hnsw_100000.json` predates load-average recording, and the run overlapped a heavy benchmark from another project on the same machine. Recall is unaffected; QPS, latency and build time are pessimistic, and the min-max spreads show the interference. It is queued for a re-run on a quiet machine.

<!-- BEGIN GENERATED: hnsw_100000 -->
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
<!-- END GENERATED: hnsw_100000 -->

Reading: at `ef = 40` our index reaches recall@10 of 0.984 at 12,143 QPS; the roadmap target (recall 0.95 at 5k QPS, p99 under 20 ms) is met at 100k vectors, not yet at 1M. Recall per `ef` matches hnswlib's within 0.007 at every point, as expected for the same algorithm and neighbour-selection heuristic. The hnswlib throughput and p99 numbers are not a fair picture of hnswlib: its macOS arm64 build has no NEON distance kernels and it ran under the same interference. Peak RSS for both includes the input array held by the benchmark process; ours also holds a second copy of the vectors during build, which is most of the difference and the first thing to remove. The 1M-vector run (vectors embedded) is queued for a quiet slot.

### Answer layer: citation precision (model-judged)

Corpus: the first 100,000 arXiv `cs.*` abstracts, BM25 top-5 passages per question. Questions: 200, one per sampled abstract, written by the local model from the abstract (`eval/answers/questions.jsonl`, provenance recorded); the source abstract is in the top-5 for all of them. Answer model and judge are free local models through Ollama. The metric is citation precision: of the (sentence, cited passage) pairs, the fraction the judge marks as supported. **The roadmap metric is human-judged; every number here is model-judged.** All 507 distinct judged pairs from the runs below are in `eval/answers/judgements_todo.jsonl` for labelling (HANDOFF item 2). Each run can also calibrate its judge: a sentence against the abstract that contains it (must be yes), against a random abstract (must be no), and against the abstract's nearest BM25 neighbour (a hard negative).

<!-- BEGIN GENERATED: answer_eval -->
| Answer model | Judge | Questions | Abstained | Cited pairs | Precision | Judge calibration (contained / random / neighbour) | Note |
|---|---|---:|---:|---:|---:|---|---|
| qwen2.5 3B | qwen2.5 3B | 200 | 6 | 353 | 0.334 | not run | prompt showed a literal `[1][3]` example; 119 of 210 kept sentences cite exactly passages 1 and 3, and passage 3 was cited 123 times and judged supported 1 of them |
| qwen2.5 3B | qwen2.5 3B | 200 | 85 | 130 | 0.238 | 0.14* / 1.00 / - (n = 50) | example removed; the 3B model now abstains on 42.5% of questions although the source abstract was retrieved for all of them |
| qwen2.5 3B | qwen2.5 7B | 20 | 9 | 13 | 0.769 | not run | 3B answers, larger judge |
| qwen2.5 7B | qwen2.5 7B | 20 | 2 | 25 | 0.960 | 1.00 / 1.00 / 0.95 (n = 20) | the configuration the full run will use |
<!-- END GENERATED: answer_eval -->

\* That calibration used the first sentence of an abstract against the rest of it as the positive; first sentences are background that the rest does not entail, so it measured the test set, not the judge. The contained-sentence calibration replaced it from the next run on.

Reading: the 7B model is on track for the 90% target and the 3B model is not, and the judge matters as much as the answerer: the same 3B answers score 0.238 with the 3B judge and 0.769 with the 7B one, though the second is only 20 questions. The 20-question 7B probe took 196 s, so the 200-question 7B run is about half an hour of GPU time; it is scheduled for a quiet slot because the model's memory pushes other projects' benchmarks into swap. Negative results kept: the parroted example in the first row, and an NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`) tried as a deterministic judge, which rejected most literally contained sentences; that probe was not saved, so it is reported without a number.

Script: `uv run python -m search_engine.bench.answer_eval --n 200 --model qwen2.5:7b-instruct` writes `results/answer_eval.json` (a partial file every 10 questions) and `eval/answers/judgements_answer_eval.jsonl`; `bench/export_judgements.py` merges every committed run into the labelling file; `--rejudge <file> --judge-model <m>` re-scores a run's pairs with another judge.

### Query understanding: spelling correction and autocomplete

Both are in the Rust core and work on surface words, not stems. The speller is SymSpell-style (symmetric deletes, Damerau-Levenshtein verification, maximum distance 2) over the vocabulary of the first 100,000 arXiv CS abstracts (110,979 words). Accuracy is measured on synthetic typos: vocabulary words with count of at least 5 and length of at least 4, each given one random edit (delete, insert, substitute or adjacent transpose) and, separately, two. Autocomplete is a sorted table over the 99,802 titles with the top 10 of every one- and two-character prefix precomputed; prefixes are cut from real titles. Single thread; one-minute load average 3.4 at start.

<!-- BEGIN GENERATED: query_understanding -->
| Component | Measurement | Result | Queries | p50 / p99 latency |
|---|---|---:|---:|---:|
| Speller | top-1 recovers the word, 1 edit | 0.809 | 2,000 | 0.0174 / 0.4387 ms |
| Speller | top-1 recovers the word, 2 edits | 0.600 | 1,953 | 0.0152 / 0.4035 ms |
| Autocomplete | k = 10, prefix length 1 (precomputed) | 9.89 results on average | 1,787 | 0.0006 / 0.0042 ms |
| Autocomplete | k = 10, prefix length 2 (precomputed) | 8.00 results on average | 2,000 | 0.0007 / 0.0031 ms |
| Autocomplete | k = 10, prefix length 3 (range scan) | 4.66 results on average | 2,000 | 0.0007 / 0.0379 ms |
| Autocomplete | k = 10, prefix length 4 (range scan) | 2.92 results on average | 2,000 | 0.0005 / 0.0191 ms |
| Autocomplete | k = 10, prefix length 5 (range scan) | 2.16 results on average | 1,999 | 0.0003 / 0.0089 ms |
| Autocomplete | k = 10, prefix length 6 (range scan) | 1.88 results on average | 2,000 | 0.0004 / 0.0077 ms |
| Autocomplete | k = 10, prefix length 7 (range scan) | 1.59 results on average | 2,000 | 0.0004 / 0.0055 ms |
| Autocomplete | k = 10, prefix length 8 (range scan) | 1.31 results on average | 2,000 | 0.0003 / 0.0050 ms |
<!-- END GENERATED: query_understanding -->

The autocomplete target (p99 under 10 ms) is met with a margin of 2,376x for precomputed prefixes and 264x for the three-character range scan, the slowest case. The titles come from 100k abstracts and the scan grows with the corpus, so it will be re-measured on the demo corpus. The speller's misses are mostly typos that land on, or one edit from, a more frequent real word (`model` with one substitution becomes `models` or `modal`); this is what a frequency-ranked corrector does without a language model, and the baseline a context-aware corrector has to beat. Served as `/correct?q=` and `/suggest?q=&k=`; `/search?...&correct=true` corrects before ranking. Script: `uv run python -m search_engine.bench.query_understanding` writes `results/query_understanding.json`.

### Live index: freshness and the cost of segments

The lexical index can be updated while serving (`search_engine.live.LiveIndex`, behind `SE_LIVE_INDEX` with `POST /index`, `POST /refresh`, `DELETE /index/{id}`): added documents sit in a buffer until a refresh turns them into a new immutable segment; deletes are tombstones; every segment is scored with the global collection statistics, so scores equal a single index's to `1e-5` (tested). A refresh or a merge builds its segment first and publishes it with one list assignment, so a concurrent search sees the old segments or the new ones, never an empty or partial set (tested for merge). Measured on the first 100,000 arXiv CS abstracts as the base segment plus 20 batches of 1,000, 500 title queries, `k = 10`, single thread, one-minute load average 3.7 at start.

<!-- BEGIN GENERATED: live_index -->
| Operation | Result |
|---|---:|
| Base segment, 100,000 docs: add + build | 5.8 s |
| Refresh of a 1,000-doc batch (add to visible), 20 batches | p50 0.037 s, max 0.044 s |
| Search p50 / p99, 1 segment | 0.56 / 1.95 ms |
| Search p50 / p99, 6 segments | 0.68 / 2.30 ms |
| Search p50 / p99, 11 segments | 0.77 / 2.50 ms |
| Search p50 / p99, 16 segments | 0.90 / 2.77 ms |
| Search p50 / p99, 21 segments | 1.05 / 3.32 ms |
| Merge of 120,000 docs into one segment | 4.5 s |
| Search p50 / p99 after the merge | 0.66 / 2.30 ms |
<!-- END GENERATED: live_index -->

The "updates visible within 60 s" target is met with a large margin at this scale: an update is visible as soon as its refresh returns, and a 1,000-document refresh takes 37 ms at the median. The cost of freshness is the extra segments: p50 latency grows about 3.2% per added segment (compounded from 1 to 21 segments; one more dictionary lookup and heap merge per query), paid back by a merge. Not measured: concurrent read throughput during a refresh, and the 2M-document scale. Script: `uv run python -m search_engine.bench.live` writes `results/live_index.json`.

### Distributed index: shards, replicas, coordinator

`search_engine.coordinator` fronts any number of shard groups, each a plain `search_engine.serve` process over a slice of the corpus with one or more replicas (`SE_SHARDS="http://a;http://b1,http://b2"`). A query is two round trips: `GET /stats?q=` on one replica per group, summed into the collection statistics of the whole corpus (documents, total length, per-term document frequency), then `GET /search?q=&stats=` on one replica per group so every shard scores with the global statistics, as Lucene does per segment. The coordinator merges by score. Replicas rotate; one that fails is skipped for a cooldown and the next tried; a group with no reachable replica fails the query with HTTP `503` instead of returning a silently partial list.

Verified in-process only (`tests/test_coordinator.py`): two shards over a split corpus return the same documents in the same order as one index over the whole corpus, with scores equal to `1e-5`; a dead replica listed first is failed over and then skipped while cooling down; a group with only dead replicas yields `503`. Not measured: the cross-process cost of the second round trip and the QPS of a multi-shard layout on this machine (queued for a quiet slot with the load generator). The cluster-scale target needs more than one machine and is not claimed.

### Click logging and interleaving

Online evaluation infrastructure for the learning-to-rank row: `/search?interleave=bm25,hybrid` merges two rankers' lists by team draft and tags each result with its team, `POST /click` records clicks against the returned `query_id`, and `/interleaving` reports wins per ranker with a 95% confidence interval (`SE_CLICK_LOG` turns it on; the log is JSONL with no user identifiers). Before any real traffic exists, the harness is checked with simulated users on SciFact: ranker A is our BM25, ranker B is the same index with length normalisation off (`b = 0`), a known worse ranker (nDCG@10 0.6777 against 0.6655, a gap of 1.22 points). Users follow a cascade click model over the qrels: click a relevant result with probability 0.7, stop after a click with probability 0.5, never click a non-relevant one. Impressions and clicks go through the same `ClickLog` the server writes.

<!-- BEGIN GENERATED: interleaving_sim -->
| Simulated queries | Decided (not tied) | Win rate of A | 95% CI |
|---:|---:|---:|---:|
| 50 | 30 | 0.700 | 0.536-0.864 |
| 100 | 58 | 0.603 | 0.478-0.729 |
| 200 | 114 | 0.553 | 0.461-0.644 |
| 500 | 301 | 0.528 | 0.472-0.585 |
| 1,000 | 599 | 0.541 | 0.501-0.581 |
| 2,000 | 1,170 | 0.516 | 0.488-0.545 |
| 5,000 | 2,916 | 0.530 | 0.512-0.548 |
<!-- END GENERATED: interleaving_sim -->

Reading: the harness detects the better ranker, but slowly. The 95% interval excludes 0.5 at 1,000 and 5,000 queries yet not at 2,000 (and at 50 by luck), and the win rate settles at 0.530: under this click model a 1.22-point nDCG gap is only a 53% team-draft win rate. The 55% target for a click-trained ranker therefore asks for a ranker clearly better than a one-point improvement, and a live test needs on the order of a thousand decided queries. Real-user numbers (daily searches, retention) cannot be produced on this machine and are not claimed. Script: `uv run python -m search_engine.bench.interleaving_sim scifact --users 5000` writes `results/interleaving_sim.json`. The demo page runs the experiment named in `SE_INTERLEAVE` by default and does not show which ranker placed a result, so the label cannot bias the click.

## Demo

Live page: **https://saviturswarup.com/search-engine/** (GitHub Pages, built by `.github/workflows/pages.yml` from `docs/` plus the committed `results/*.json`; `scripts/build_site.py` assembles it).

`docs/index.html` is a static page with search, autocomplete, spelling correction, cited answers and click logging, calling the API over HTTPS. The API runs on this Mac behind a free Cloudflare quick tunnel: no account, no domain, no hosting bill, up only when the laptop is and the tunnel is running. The page finds the API through `?api=https://...`, else `docs/api.json` (empty on `main`). When no API is configured or the configured one does not answer its health check, the page shows a "Live demo offline" notice and searches recorded from the BM25 index over the first 100k arXiv `cs.*` abstracts (`results/demo_examples.json`, written by `uv run python -m search_engine.bench.demo_examples`), labelled as recorded. Below the search box it renders the measured-results tables at load time from the same `results/*.json` files as the README, each with a link to its file; `tests/test_site.py` fails if the page's HTML carries any number or its script any numeric literal outside a short list of UI constants.

The arXiv snapshot used here has far fewer `cs.*`-primary papers than the demo's target size, so the demo corpus puts every `cs.*`-primary paper first and fills up to the target size with the rest of arXiv (`--fill-other`); the benchmarks above use `cs.*` papers only.

```bash
uv run python -m search_engine.bench.build_demo --n 2000000 --fill-other --out data/demo   # BM25, speller, autocomplete, snippets
scripts/demo-tunnel.sh --dir data/demo            # API + tunnel; prints the public URL, writes docs/api.json
scripts/demo-tunnel.sh --dir data/demo --publish  # same, and pushes docs/api.json so the Pages site follows
```

The tunnel script runs the API in public mode (`SE_PUBLIC=1`): only health, search, autocomplete, spelling correction and click logging answer; index writes, `/answer` (it would load a language model on the laptop), `/stats`, `/interleaving` and the API docs are not found; query length and `k` are capped, each client (by Cloudflare's `CF-Connecting-IP`) is rate-limited, the click log has a size cap, and only the advertised interleaving pair runs (`tests/test_serve.py`). The page hides the answer option when `/health` reports answers off.

A dense index (`dense.hnsw` + `dense_ids.json` in the same directory) adds the dense and hybrid modes and turns on the `bm25,hybrid` interleaving experiment. Verified locally in a browser on a small build: search with spelling correction, autocomplete, interleaved results with a click recorded and counted by `/interleaving`, the cited-answer box (with a scripted stand-in model) and the "not reachable" message. The published page was checked the same way in offline mode and against a local API. Not done yet: the full demo build and its embeddings (queued for a quiet slot), the demo latency measurement, and a public tunnel run, which exposes a server on this laptop and is left to the owner (`HANDOFF.md`).

## How to run

```bash
uv sync                      # builds the Rust core via maturin, installs dev tools
uv run pytest                # Python tests
cargo test -p searchcore     # Rust unit tests (the workspace root does not link on macOS)
uv run ruff check . && uv run ruff format --check .
uv run python -m search_engine.readme --check   # README tables and numbers against results/
```

Benchmarks need the bench dependency group (`uv sync --group bench`: torch, sentence-transformers, hnswlib, pyarrow), download datasets into the gitignored `data/` directory and write JSON into `results/`:

```bash
uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa --reference results/pyserini_bm25.json
uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus fiqa
uv run python -m search_engine.bench.embed --n 100000 --queries 1000
uv run python -m search_engine.bench.hnsw --vectors data/vectors/arxiv_cs_100000.npy --efs 10 20 40 80 160 320
uv run python -m search_engine.bench.answer_eval --n 200   # also writes data/indexes/arxiv_cs_100000.idx
uv run python -m search_engine.readme                      # re-render the README tables
```

Serving: `/health`, `/search?q=&mode=bm25|dense|hybrid&k=` (with `correct=true`, `interleave=a,b`), `/answer`, `/suggest`, `/correct`, `/stats`, `POST /index`, `POST /refresh`, `DELETE /index/{id}`, `POST /click`, `/interleaving`; configured by the environment variables documented at the top of `src/search_engine/serve.py` (endpoint details in the Serving section of `DESIGN.md`):

```bash
SE_LEXICAL_INDEX=data/indexes/arxiv_cs_100000.idx uv run uvicorn search_engine.serve:app --port 8000
```

The answer layer needs a language model. The default is a free local one through [Ollama](https://ollama.com) (`brew install ollama`, `ollama pull qwen2.5:3b-instruct`); set `ANTHROPIC_API_KEY` to use Claude instead (costs are in `HANDOFF.md`). Nothing in this repository calls a paid service unless that key is set.

## Limits

- One machine. Sharding, replication and the live index are implemented and tested in-process; every measured number comes from this Mac, and multi-machine throughput is not claimed. The live index has no lock around writes: one writer at a time, readers are safe.
- The machine is shared. Each results file records its starting load average except `hnsw_100000.json`; the HNSW table was taken under interference from another project and says so.
- `f32` vectors only, held in RAM, at a measured 1,669 bytes per 384-dimensional vector including the graph. The 100M-vector study is scaled to this 16 GB machine (1M arXiv vectors, then the DEEP 10M benchmark against hnswlib and FAISS); the plan and the memory math are in `DESIGN.md` section 8, and the 100M point is not claimed.
- 5 of the 13 BEIR datasets have Pyserini references but no run of ours yet.
- The reranker is zero-shot and hurts two of three datasets after fusion; the fine-tuned reranker and the learned-sparse retriever are not built.
- Citation precision is judged by local 3B and 7B models, not by a human, until `eval/answers/judgements_todo.jsonl` is labelled; the full 200-question 7B run has not happened yet.
- Not backed by a committed artifact: the NLI-judge negative result (reported without a number) and the hnswlib NEON remark (from hnswlib's build, not measured here).
- The analyzer is English only and matches Lucene's English analysis chain, not a multilingual one.

## License

MIT.
