# search-engine

[![ci](https://github.com/Savi-Swar/search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Savi-Swar/search-engine/actions/workflows/ci.yml)

**One BM25 index over all 138,364,198 MS MARCO v2 passages, built in 64 minutes on one free 16 GB GitHub runner, at the recall@1000 of Lucene's BM25 (0.5735 against Anserini's published 0.5733).** A search engine built from the inverted index up, in Rust.

**Problem:** search stacks are usually assembled from black boxes: Lucene for text, FAISS or hnswlib for vectors, a reranker from a model hub. This engine builds every layer itself (inverted index and BM25, HNSW, hybrid fusion, reranking, cited answers), in Rust on the hot path and Python for the models. BM25 is measured against Lucene and HNSW against hnswlib and faiss ([DESIGN.md](DESIGN.md)).

## Headline results

| What | Result | Baseline |
| --- | --- | --- |
| BM25 on 13 BEIR datasets (nDCG@10) | within 0.4 points of Lucene on every dataset with Lucene's 1-byte length norms (mean gap +0.02) | Pyserini's Lucene BM25, `k1 = 0.9`, `b = 0.4` |
| BM25 query time against Lucene itself, one thread, top 10, same runner and queries (MS MARCO v1's 8.8M passages and the first 50M of v2) | slower: Lucene's mean time is 0.72 to 0.80 of ours and its p99 0.56 to 0.62; the target, 1.2 times Lucene's speed, missed. Builds on 4 threads are level on v1 (0.99) and slower on v2 (0.88) | Anserini 2.4.0 (Lucene 10.5.0), index merged to one segment, on an `AMD EPYC 9V74` |
| SPLADE (learned sparse) fine-tuned here from coCondenser on a free Kaggle T4, 13 BEIR datasets | +4.11 nDCG@10 over our BM25 on the mean (95% interval +3.33 to +4.86), the roadmap's +4 met on the mean; below BM25 on Touché-2020 (-19.04) | our BM25, same queries, paired bootstrap |
| The same SPLADE's top 100 reranked by a MiniLM cross-encoder trained here on MS MARCO, 13 BEIR datasets | +5.93 nDCG@10 over our BM25 on the mean (95% interval +5.09 to +6.75); the roadmap's +7 missed; below BM25 on ArguAna and Touché-2020 | our BM25, same queries, paired bootstrap |
| HNSW on 1,000,000 arXiv abstract vectors (the target scale), `ef = 40`, all cores of an Apple M4 | recall@10 0.9661 at 29,360 queries/s | hnswlib on the same 1M vectors: 0.9626 at 24,636 queries/s, but its macOS arm64 build has no NEON kernels, so this is not a fair speed comparison |
| HNSW against hnswlib on x86, one thread per query at equal recall (100,000 vectors, four GitHub Actions jobs, three CPU models) | ahead on `AMD EPYC 9V74` (1.130x its queries/s) and `Xeon Platinum 8573C` (1.009x), behind on `Xeon 6975P-C` (0.931x): the prediction that ours is at or above hnswlib on every model drawn missed | hnswlib `0.8.0` built from source with `-march=native`, each query timed ours, hnswlib, hnswlib, ours in one process |
| One BM25 index over 21,015,324 Wikipedia passages, built on a free 16 GB GitHub runner | built in 1,159 s at a peak of 4.58 GiB by building parts and merging them on disk; top-20 accuracy 0.6301 and top-100 0.7825 on the 3,610 NQ test questions | Lucene's BM25 as Pyserini publishes it, on the same collection: 0.6294 and 0.7825 |
| One BM25 index over all 138,364,198 MS MARCO v2 passages, built on one free 16 GB GitHub runner | built in 3,813 s at a peak of 14.46 GiB (two later builds took 3,920 s and 3,268 s); MRR@100 0.0698 and R@1000 0.5735 on the 3,903 dev queries | Lucene's BM25 as Anserini publishes it, on the same collection: 0.0719 and 0.5733. Recall matches; our MRR@100 is lower and missed the bound written before the run. A rerun found the cause, the tie order: ranked as Anserini ranks ties, MRR@100 is 0.0718, 0.0001 under Anserini's |
| Live demo | hybrid search (BM25 + dense vectors, fused), autocomplete and spelling correction over 2M arXiv documents: **https://saviturswarup.com/search-engine/**; the page's request answered at a p99 of 50.1 ms with one client, warm, against a 100 ms target, in one 30 s window on the laptop itself (not through the tunnel, torch encoder, swap activity flagged) | runs on a laptop behind a free tunnel; when it is down the page shows committed example results |

The 0.4 holds with Lucene's 1-byte norms only. With exact document lengths instead, the mean BM25 gap is -0.06 and single gaps reach ArguAna's +0.62 (in this index's favour) and Touché-2020's -0.58 (against it). Every number comes from a committed file in `results/`; CI fails if the README drifts from it.

## Quickstart

```bash
git clone https://github.com/Savi-Swar/search-engine.git && cd search-engine
uv sync                                          # builds the Rust core (needs rustup) and the Python package
cargo test -p searchcore && uv run pytest         # Rust and Python tests
uv run python -m search_engine.bench.beir_bm25 scifact --reference results/pyserini_bm25.json
```

The last command downloads SciFact and rewrites its row of `results/beir_bm25.json` with the same nDCG@10 and this machine's timings; `git checkout results/` restores the committed file, which the README check reads.

## Results

Measured numbers only. Unless a section names another machine, they come from one laptop (Apple M4, 10 cores, 16 GB, macOS 27) that other projects share; many runs are on free GitHub Actions runners (AMD EPYC and Intel Xeon CPUs, named in each section and recorded in each results file), and the GPU runs on free Kaggle T4s. Every table below is rendered from a committed file in `results/` by `python -m search_engine.readme`; every number written into the prose is listed in `tests/readme_numbers.toml` with the results value it comes from, and CI fails if either drifts. Results files record the load average at the start of their run. The newer ones also record the Rayon thread count and the extension build profile; the hybrid, interleaving, live-index, query-understanding and 3B answer runs predate that and record only the load, and the Pyserini reference run records no machine state.

### BM25 on BEIR (nDCG@10)

Reference: Pyserini's Lucene BM25 (`k1 = 0.9`, `b = 0.4`, prebuilt `beir-v1.0.0-<dataset>.flat` index), run on this machine with the command recorded in `results/pyserini_bm25.json`. Our index is built from the same `title + " " + text`. Our nDCG@10 equals `trec_eval`'s on Pyserini's own SciFact run for every query, to the four decimals `trec_eval` prints (`tests/test_trec_eval_fixture.py`). Quality numbers are deterministic; build time is the median of 5 builds with the min-max spread; latency is per query on one thread, `k = 100`, with exhaustive scoring (measured before MaxScore became the default evaluator; the speed of each evaluator is in the next section). The last column is the Rayon thread count and the one-minute load average when that dataset's run started.

<!-- BEGIN GENERATED: beir_bm25 -->
| Dataset | Docs | Queries | Pyserini (Lucene) BM25 | Ours, exact lengths | Delta | Ours, Lucene 1-byte norms | Delta | Ours R@100 / Pyserini R@100 | Build s (median, min-max of 5) | p50 / p99 ms | Threads / load at start |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact | 5,183 | 300 | 0.6789 | 0.6777 | -0.12 | 0.6789 | +0.00 | 0.9253 / 0.9253 | 0.23 (0.23-0.24) | 0.07 / 0.20 | 1 / 3.1 |
| nfcorpus | 3,633 | 323 | 0.3218 | 0.3205 | -0.13 | 0.3217 | -0.01 | 0.2456 / 0.2457 | 0.18 (0.18-0.18) | 0.01 / 0.07 | 1 / 2.9 |
| fiqa | 57,638 | 648 | 0.2361 | 0.2353 | -0.08 | 0.2361 | -0.00 | 0.5400 / 0.5395 | 1.35 (1.34-1.41) | 0.51 / 1.55 | 1 / 2.9 |
| arguana | 8,674 | 1,406 | 0.3970 | 0.4032 | +0.62 | 0.4005 | +0.35 | 0.9324 / 0.9324 | 0.31 (0.30-0.31) | 1.39 / 3.37 | 1 / 2.9 |
| scidocs | 25,657 | 1,000 | 0.1490 | 0.1498 | +0.08 | 0.1490 | +0.00 | 0.3473 / 0.3477 | 1.29 (1.25-1.37) | 0.20 / 0.61 | 1 / 2.7 |
| trec-covid | 171,332 | 50 | 0.5947 | 0.5946 | -0.01 | 0.5937 | -0.10 | 0.1090 / 0.1091 | 6.09 (5.99-6.20) | 1.61 / 5.96 | 1 / 2.5 |
| quora | 522,931 | 10,000 | 0.7886 | 0.7889 | +0.03 | 0.7889 | +0.03 | 0.9733 / 0.9733 | 1.49 (1.48-1.52) | 1.73 / 6.70 | 1 / 2.4 |
| touche2020 | 382,545 | 49 | 0.4422 | 0.4364 | -0.58 | 0.4423 | +0.01 | 0.5915 / 0.5822 | 21.73 (19.73-23.04) | 1.69 / 5.78 | 1 / 2.5 |
| nq | 2,681,468 | 3,452 | 0.3055 | 0.3064 | +0.09 | 0.3055 | +0.00 | 0.7530 / 0.7513 | 43.96 (43.81-44.49) | 6.14 / 19.25 | 1 / 5.1 |
| dbpedia-entity | 4,635,922 | 400 | 0.3180 | 0.3180 | +0.00 | 0.3182 | +0.02 | 0.4683 / 0.4682 | 54.25 (54.20-54.58) | 3.11 / 24.09 | 1 / 1.8 |
| hotpotqa | 5,233,329 | 7,405 | 0.6330 | 0.6332 | +0.02 | 0.6330 | +0.00 | 0.7961 / 0.7957 | 56.41 (56.28-56.69) | 17.43 / 57.76 | 1 / 1.6 |
| fever | 5,416,568 | 6,666 | 0.6513 | 0.6482 | -0.31 | 0.6513 | -0.00 | 0.9177 / 0.9185 | 97.47 (97.12-99.62) | 6.81 / 35.88 | 1 / 1.8 |
| climate-fever | 5,416,593 | 1,535 | 0.1651 | 0.1614 | -0.37 | 0.1651 | -0.00 | 0.4215 / 0.4249 | 105.21 (97.43-106.28) | 21.30 / 102.60 | 1 / 2.2 |
<!-- END GENERATED: beir_bm25 -->

Mean gap to Lucene over the 13 datasets: -0.06 nDCG@10 points with exact document lengths and +0.02 with Lucene's norm quantisation. The largest gaps are +0.62 on ArguAna and -0.58 on Touché-2020. **The quarter's target, within 1.0 point of Lucene on 5 BEIR datasets, is met on all 13 of the 13 BEIR datasets with Pyserini references** (`tests/test_beir_regression.py` fails if any row leaves that band). The five largest (NQ, DBpedia, HotpotQA, FEVER, Climate-FEVER) ran with other sessions allowed to build on the efficiency cores (`bg_work: true` in their results): nDCG and recall do not depend on it, but their build-time and latency columns are not headline numbers.

**Where the gap comes from.** Three things differ from Lucene:

1. Lucene stores each document's length in one byte (`SmallFloat.intToByte4`: exact up to 40 tokens; above that 24 plus the top four bits of the length minus 24, rounded down); our index keeps exact lengths. With the quantisation switched on (`InvertedIndex(lucene_norms=True)`, same index) SciFact, FiQA, SciDocs, NQ, HotpotQA, FEVER and Climate-FEVER match Lucene's nDCG@10 to the fourth decimal (`tests/test_beir_norms_only.py`), so the gap there is Lucene's lossy norms, not the index or the scorer.
2. ArguAna's queries are themselves corpus documents, so like Pyserini's `--remove-query` the harness drops a hit whose id equals the query id; without that step every query's top hit is itself.
3. The analyzer. Ours reads Lucene's `StandardTokenizer` tables, taken from Anserini 2.4.0's Lucene 10.5.0 itself (`python -m search_engine.bench.lucene_chars tables` writes `crates/searchcore/src/lucene_chars.rs`), on top of Unicode word segments: it keeps the symbols and emoji Lucene keeps, digits of every script, Thai, Lao, Myanmar and Khmer runs as one token, cuts over-long tokens where Lucene does and lowercases as Java does. Run through Lucene's own analyzer, the token streams of 11 of the 33,403,296 documents in the 13 BEIR corpora and MS MARCO differ from ours (table below, `results/analyzer_corpora.json`; FEVER and Climate-FEVER share one corpus, counted in both; 229,933 differed before 2026-12-31). The 11 come from Hebrew letters beside an apostrophe or geresh, the modifier half brackets `˹ ˺`, an emoji with a text-style selector and one over-long token cut beside a semicolon. `tests/test_analyzer_lucene.py` checks a committed 200-document SciFact sample exactly, and 3,000 random strings built from the characters that differed (`tests/fixtures/lucene_tokens_fuzz.jsonl`), of which 10 differ, all emoji sequences with a skin tone. Longer random runs of the same kind also find a joiner between a word or punctuation and an emoji, a Format character after an emoji's variation selector, and some over-long tokens cut elsewhere than Lucene cuts them; random code points find Arabic Format marks (U+0600 to U+0605, U+06DD, U+08E2) after a symbol or emoji, which Lucene keeps on the token, and U+19DA, which ours joins to a letter beside it. The list is not exhaustive.

<!-- BEGIN GENERATED: analyzer_corpora -->
| Corpus | Documents | Differ, before | Differ, after | Only in Lucene, after | Only in ours, after |
|---|---:|---:|---:|---|---|
| SciFact | 5,183 | 27 | 0 | none | none |
| NFCorpus | 3,633 | 473 | 0 | none | none |
| ArguAna | 8,674 | 1 | 0 | none | none |
| SciDocs | 25,657 | 385 | 0 | none | none |
| FiQA | 57,638 | 65 | 0 | none | none |
| TREC-COVID | 171,332 | 2,388 | 0 | none | none |
| Touché-2020 | 382,545 | 402 | 1 | `׳ה׳ה` x1 | `׳ה` x2 |
| Quora | 522,931 | 63 | 0 | none | none |
| NQ | 2,681,468 | 39,118 | 4 | `1;2;3;4;5;…` (254 chars) x1, `♎` x1, `˹due˺` x1 | `˺` x3, `1;2;3;4;5;…` (255 chars) x1, `♎︎` x1 |
| DBpedia | 4,635,922 | 14,792 | 2 | `˹la˺` x1, `hebrew:ר` x1 | `˹la` x1, `˺` x1, `hebrew:ר'` x1 |
| HotpotQA | 5,233,329 | 16,404 | 2 | `הרש"פ` x1, `hebrew:ר` x1 | `הרש"פ'‎` x1, `hebrew:ר'` x1 |
| FEVER | 5,416,568 | 12,664 | 1 | `˹la˺` x1 | `˹la` x1, `˺` x1 |
| Climate-FEVER | 5,416,593 | 12,664 | 1 | `˹la˺` x1 | `˹la` x1, `˺` x1 |
| MS MARCO passage | 8,841,823 | 130,487 | 0 | none | none |
| All | 33,403,296 | 229,933 | 11 | | |
<!-- END GENERATED: analyzer_corpora -->

Scripts: `RAYON_NUM_THREADS=1 uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa --reference results/pyserini_bm25.json` measures the datasets named and merges them into `results/beir_bm25.json`; `python -m search_engine.bench.lucene_chars corpora --jar ANSERINI_FATJAR --label after DATASET...` counts the documents whose token streams differ from Lucene's (run with an older checkout's environment, it counts that checkout's analyzer), and `beir_bm25 --quality-only` recomputes the quality columns of committed rows.

**Correction (2026-12-30): Lucene's length encoding.** Until PR 148, `lucene_norms` kept lengths up to 56 exact where Lucene keeps those up to 40 (it used 40 for the constant Lucene sets to 24), so most longer documents got the wrong one-byte length (Lucene scores a 167-token document as 152 tokens; we used 160). The Rust test now pins every decoded length as Lucene itself prints it (`SmallFloat.byte4ToInt` in Anserini 2.4.0's Lucene 10.5.0). The Lucene-norm column above, its mean gap and the headline are recomputed with the fix (before it the headline read "within 0.3 points" with a mean gap of -0.04; the old wording stays in the history) (`beir_bm25 --lucene-norms-only`: each row's `lucene_norms_run` names that run, and every other column is the original run's). Climate-FEVER and Touché-2020, the two largest gaps with the old encoding, are now within a hundredth of a point of Lucene (Climate-FEVER and FEVER match it to the fourth decimal); ArguAna's gap grew and is now the largest. Still from the old encoding: the Lucene-norm timing columns of the exact-pruning table below (its equality checks hold whatever the encoding), the MS MARCO dev row with one-byte norms and the scored claim on it (0.1838; the corrected norms give 0.1835, `results/lucene_lanes_msmarco.json`), and the two parts-build claims that the merged NQ and MS MARCO files repeat the one-build runs with Lucene's norms (both runs used the old encoding, so the equality holds but the norm figures are old). The norm arms of the MS MARCO v2 tie run were also from the old encoding and were run again on 2026-12-31 (see "The norm arms again" below).

**Correction (2026-12-31): the analyzer.** Item 3 used to say that ours matched Pyserini's analyzer on 1,992 of the first 2,000 SciFact documents and that every difference was a symbol token Lucene keeps and we drop, which never matches a query. Over whole corpora that was not all: run through Lucene's own analyzer, 229,933 of the 33,403,296 documents in the table above differed. Besides the symbols (`©`, `®`, `™` and emoji), the older analyzer dropped digits outside ASCII, split Thai and other Southeast Asian runs that Lucene keeps as one token, joined words across characters that Lucene's older Unicode tables treat as breaks (the cedilla in MS MARCO's mis-decoded text) and lowercased `İ` and a final `Σ` unlike Java. The analyzer now reads Lucene's tables. The BEIR table's quality columns are recomputed with it (`beir_bm25 --quality-only`; each row keeps the replaced values under `before_quality_run` and names its run under `quality_run`), which moved nDCG@10 by at most 0.012 points and added HotpotQA to the datasets that match Lucene to the fourth decimal with its norms; the build-time and latency columns are still the original runs', made with the older analyzer. Every other result in this README was measured with the older analyzer and is not rerun. The old wording stays in the history.

### Exact dynamic pruning: MaxScore is faster at k = 10 on 13 of 13 BEIR datasets, not at k = 100 on all

Two evaluators skip documents that cannot enter the top k. MaxScore is the default evaluator at every k (`Bm25Params::default()` and `InvertedIndex`): it wins at k = 10 on all 13 datasets and at k = 100 on most, by up to several times on the large ones, and loses at k = 100 on three small ones (ArguAna, NFCorpus, and SciFact with exact lengths only; worst 0.85x of exhaustive speed, NFCorpus with Lucene norms in the runner table below). Switching evaluator by k is not built. Block-max WAND is a flag, and switching both off (`maxscore = False`) gives exhaustive scoring, the reference the checks below compare against. Block-max WAND (`Bm25Params::block_max`) skips blocks of 128 postings whose best possible score cannot enter the top k. MaxScore (`Bm25Params::maxscore`, Turtle and Flood 1995) draws candidates only from the lists that could still lift a document into the top k and probes the other lists, largest bound first, only while the document could still make it. Both must return exactly what exhaustive document-at-a-time scoring returns. `bench/wand_equality.py --evaluator block_max|maxscore` checks that on every BEIR test query at k = 10 and k = 100, with exact lengths and with Lucene's quantised norms, comparing document ids and the bits of every score; `.github/workflows/beir-sweep.yml` runs both as one GitHub Actions job per dataset. A speed column is exhaustive batch time over the evaluator's batch time in the same job (above 1 means the evaluator is faster), one run per cell on a shared CI runner: relative, not a latency. The block-max columns use exact lengths; its Lucene-norms ratios are in the same files.

<!-- BEGIN GENERATED: wand_equality -->
| Dataset | Documents | Queries | Top-k lists compared | Mismatches | Block-max, exact lengths, k = 10 | k = 100 | MaxScore, exact lengths, k = 10 | k = 100 | MaxScore, Lucene norms, k = 10 | k = 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact | 5,183 | 300 | 2,400 | 0 | 0.83x | 0.68x | 1.90x | 0.99x | 1.89x | 1.04x |
| nfcorpus | 3,633 | 323 | 2,584 | 0 | 1.08x | 0.90x | 1.58x | 0.88x | 1.40x | 0.85x |
| arguana | 8,674 | 1,406 | 11,248 | 0 | 0.60x | 0.39x | 1.22x | 0.90x | 1.20x | 0.87x |
| scidocs | 25,657 | 1,000 | 8,000 | 0 | 1.04x | 0.77x | 2.73x | 1.44x | 2.75x | 1.40x |
| fiqa | 57,638 | 648 | 5,184 | 0 | 1.07x | 0.83x | 3.10x | 1.85x | 3.23x | 1.77x |
| trec-covid | 171,332 | 50 | 400 | 0 | 1.20x | 0.82x | 3.93x | 2.40x | 3.84x | 2.59x |
| touche2020 | 382,545 | 49 | 392 | 0 | 4.05x | 2.37x | 11.59x | 5.32x | 11.28x | 5.40x |
| quora | 522,931 | 10,000 | 80,000 | 0 | 3.94x | 2.17x | 8.53x | 4.26x | 8.42x | 4.38x |
| nq | 2,681,468 | 3,452 | 27,616 | 0 | 2.64x | 1.69x | 4.89x | 2.85x | 5.08x | 2.83x |
| dbpedia-entity | 4,635,922 | 400 | 3,200 | 0 | 2.37x | 1.55x | 3.90x | 2.81x | 4.37x | 2.50x |
| hotpotqa | 5,233,329 | 7,405 | 59,240 | 0 | 1.73x | 1.34x | 3.11x | 2.27x | 2.87x | 2.18x |
| fever | 5,416,568 | 6,666 | 53,328 | 0 | 2.08x | 1.41x | 3.87x | 2.54x | 3.62x | 2.71x |
| climate-fever | 5,416,593 | 1,535 | 12,280 | 0 | 1.24x | 1.02x | 2.63x | 1.94x | 2.56x | 1.90x |
<!-- END GENERATED: wand_equality -->

Every list matches for both evaluators. MaxScore is faster than exhaustive scoring at k = 10 on all 13 datasets, with exact lengths and with Lucene norms, and faster than block-max on every dataset at k = 10. At k = 100 it is ahead of block-max on 12 of 13; NFCorpus is too close to call (0.87x against 0.89x in this table, 0.93x against 0.71x in the profile below). Each cell is one run, so these claims rest on this table and the profile run together, which agree on every MaxScore-against-exhaustive side at k = 10. At k = 100 it is not faster on ArguAna, NFCorpus and SciFact with exact lengths. Block-max, with this version's cheaper cursor steps, is clearly ahead of exhaustive scoring only where queries are short and the corpus is large, and stays slower on ArguAna and SciFact; on FiQA, NFCorpus and SciDocs its ratio lands on different sides of 1 in this table and in the profile below, so those cells say nothing.

**Where the time goes.** `bench/wand_profile.py` (`.github/workflows/wand-profile.yml`, one job per dataset) runs up to 1,000 sampled test queries one at a time through exhaustive scoring, MaxScore and block-max at several k and block sizes, three interleaved rounds, with exact work counters per query (`EvalStats`: documents scored, cursor steps, sorts, block checks, seeks). Every top-k list again matches exhaustive. Speeds are the median over rounds; the spread column is the largest over the smallest round ratio for MaxScore at k = 10.

<!-- BEGIN GENERATED: wand_profile -->
| Dataset | Queries | Terms per query | Block-max k = 10 | k = 1000 | MaxScore k = 10 | k = 100 | k = 1000 | Round spread, MaxScore k = 10 | Documents scored, block-max / MaxScore (k = 10) | ns per step, block-max / MaxScore (k = 10) | Block-max k = 10, block size 32 to 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact | 300 | 9.3 | 0.78x | 0.61x | 1.56x | 0.96x | 0.82x | 5.3% | 6.8% / 4.7% | 201 / 99 | 0.77x to 0.79x |
| nfcorpus | 323 | 2.7 | 0.87x | 0.72x | 1.26x | 0.94x | 0.87x | 13.2% | 24.1% / 24.7% | 100 / 71 | 0.86x to 0.94x |
| arguana | 1,000 | 93.5 | 0.66x | 0.42x | 1.28x | 0.93x | 0.75x | 1.0% | 4.3% / 1.0% | 1,598 / 337 | 0.66x to 0.68x |
| scidocs | 1,000 | 7.7 | 0.86x | 0.57x | 2.47x | 1.42x | 0.93x | 1.0% | 2.9% / 1.8% | 142 / 48 | 0.86x to 0.94x |
| fiqa | 648 | 8.0 | 0.93x | 0.60x | 2.70x | 1.64x | 1.03x | 1.6% | 3.0% / 0.9% | 144 / 44 | 0.92x to 0.93x |
| trec-covid | 50 | 8.2 | 1.10x | 0.64x | 3.75x | 2.30x | 1.26x | 3.7% | 1.5% / 0.4% | 199 / 50 | 1.06x to 1.12x |
| touche2020 | 49 | 5.0 | 3.71x | 1.23x | 8.35x | 4.43x | 2.02x | 4.1% | 0.7% / 0.2% | 129 / 39 | 3.25x to 3.77x |
| quora | 1,000 | 6.7 | 3.16x | 1.17x | 7.79x | 4.10x | 1.87x | 0.8% | 0.8% / 0.7% | 111 / 35 | 3.03x to 3.25x |
| nq | 1,000 | 6.3 | 2.35x | 1.02x | 4.60x | 2.71x | 1.65x | 3.0% | 0.4% / 0.2% | 112 / 31 | 2.26x to 2.42x |
| dbpedia-entity | 400 | 4.5 | 2.29x | 1.05x | 3.48x | 2.31x | 1.49x | 11.7% | 0.5% / 0.9% | 106 / 52 | 2.19x to 2.40x |
| hotpotqa | 1,000 | 10.7 | 1.57x | 0.98x | 3.09x | 2.29x | 1.65x | 5.7% | 0.3% / 0.1% | 147 / 45 | 1.52x to 1.64x |
| fever | 1,000 | 5.8 | 1.94x | 0.91x | 3.16x | 2.22x | 1.55x | 20.4% | 0.6% / 0.4% | 104 / 52 | 1.87x to 2.02x |
| climate-fever | 1,000 | 13.7 | 1.15x | 0.73x | 2.29x | 1.77x | 1.37x | 3.3% | 0.6% / 0.1% | 194 / 59 | 1.11x to 1.19x |
<!-- END GENERATED: wand_profile -->

- Outside NFCorpus, whose short queries match a quarter of its small corpus, both evaluators score a few percent of the documents exhaustive scoring does or less, yet block-max is slower on several datasets. Its cost is per step: every step reorders the cursors and checks block bounds, and that work grows with the number of query terms. On ArguAna, whose queries are whole arguments, a block-max step costs 1,598 ns against 337 ns for MaxScore, which never reorders cursors.
- Block size is not the fix: across 32 to 512 postings per block (last column) the ratio changes far less than it does between the two evaluators.
- Larger k costs both evaluators: the k-th best score is lower, so less is skipped, and at k = 1000 MaxScore is slower than exhaustive scoring on ArguAna, NFCorpus, SciDocs and SciFact.
- No per-query choice. The profile also splits each configuration by query length (`by_query_terms` in the files). Block-max beats MaxScore in 4 of the 53 dataset-and-length buckets: NFCorpus's 15 queries with no indexed term, DBpedia-Entity and FEVER at 1 to 2 terms, and Climate-FEVER at 3 to 4 terms (18 queries). Only the Climate-FEVER margin is larger than its dataset's round spread, and a bucket's own noise is larger than its dataset's, so picking an evaluator per query is not supported by this data and is not built.

**Absolute speed on this Mac.** `bench/bm25_speed.py` timed all three evaluators on seven datasets in one benchmark-lock slot on the Apple M4 (10 cores, 16 GB, release build) on AC power, with the battery at 84% and charging, as the run recorded. Earlier slots ran on battery power; their rows are kept under `superseded` in `results/bm25_speed.json` and are not compared with these. Each timed step is one round of one dataset, every evaluator at both k back to back; it starts only after the one-minute load falls to 2.5 (at most 3 minutes, then it runs and is marked), and the top ten processes are recorded before and after it. A round counts as clean only if its start load met that gate and no other process was above 50% CPU in either capture (`util.step_clean`); the captures carry process ids, and only the benchmark's own process and its direct children are exempt. The one round that missed was FiQA's first, with a system indexing process at 137% CPU; in an earlier slot the start-load gate alone missed a GPU shader compile and a browser at 92% CPU in a TREC-COVID round. One-thread numbers run the sampled test queries (up to 1,000) one at a time; all-cores numbers are one `search_batch` over the same queries. Cells are medians of three rounds; the range is the MaxScore batch minimum and maximum over the rounds. Every evaluator's top-k lists matched exhaustive scoring before timing.

<!-- BEGIN GENERATED: bm25_speed -->
| Dataset | Documents | k | Clean rounds | One thread, q/s: exhaustive | MaxScore | block-max | MaxScore speedup per round, one thread | MaxScore p50 / p99 ms | All cores, q/s: exhaustive | MaxScore (min to max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact | 5,183 | 10 | 3 of 3 | 15,916 | 28,479 (1.79x) | 12,422 (0.78x) | 1.74x to 1.80x | 0.030 / 0.106 | 90,298 | 147,074 (145,100 to 151,774) |
| scifact | 5,183 | 100 | 3 of 3 | 12,862 | 13,320 (1.04x) | 7,600 (0.59x) | 1.03x to 1.04x | 0.067 / 0.182 | 56,776 | 59,332 (59,096 to 60,014) |
| nfcorpus | 3,633 | 10 | 3 of 3 | 111,226 | 152,224 (1.37x) | 100,338 (0.90x) | 1.35x to 1.40x | 0.005 / 0.028 | 402,054 | 513,106 (505,873 to 539,420) |
| nfcorpus | 3,633 | 100 | 3 of 3 | 63,149 | 63,352 (1.00x) | 48,685 (0.77x) | 1.00x to 1.04x | 0.013 / 0.064 | 158,996 | 162,991 (162,683 to 166,609) |
| arguana | 8,674 | 10 | 3 of 3 | 764 | 1,019 (1.33x) | 419 (0.55x) | 1.33x to 1.35x | 0.905 / 2.422 | 5,258 | 6,819 (6,511 to 6,846) |
| arguana | 8,674 | 100 | 3 of 3 | 748 | 722 (0.97x) | 305 (0.41x) | 0.96x to 0.97x | 1.309 / 3.324 | 4,997 | 4,744 (4,732 to 4,756) |
| fiqa | 57,638 | 10 | 2 of 3 | 1,668 | 4,926 (2.95x) | 1,517 (0.91x) | 2.95x to 2.97x | 0.170 / 0.655 | 11,413 | 33,593 (33,509 to 33,741) |
| fiqa | 57,638 | 100 | 2 of 3 | 1,583 | 2,768 (1.75x) | 1,108 (0.70x) | 1.74x to 1.75x | 0.331 / 0.989 | 10,373 | 17,582 (17,176 to 17,632) |
| trec-covid | 171,332 | 10 | 3 of 3 | 544 | 2,167 (3.99x) | 591 (1.09x) | 3.96x to 4.02x | 0.394 / 1.794 | 3,435 | 13,358 (11,661 to 14,294) |
| trec-covid | 171,332 | 100 | 3 of 3 | 534 | 1,280 (2.40x) | 444 (0.83x) | 2.39x to 2.43x | 0.697 / 2.645 | 3,240 | 7,537 (7,292 to 7,677) |
| quora | 522,931 | 10 | 3 of 3 | 474 | 4,271 (9.01x) | 1,480 (3.12x) | 8.96x to 9.04x | 0.150 / 1.161 | 3,116 | 27,609 (27,384 to 27,642) |
| quora | 522,931 | 100 | 3 of 3 | 466 | 2,072 (4.45x) | 911 (1.96x) | 4.43x to 4.45x | 0.374 / 1.963 | 3,045 | 12,392 (12,272 to 12,563) |
| nq | 2,681,468 | 10 | 3 of 3 | 133 | 772 (5.78x) | 305 (2.29x) | 5.64x to 5.79x | 0.941 / 5.664 | 882 | 4,828 (4,824 to 4,832) |
| nq | 2,681,468 | 100 | 3 of 3 | 133 | 431 (3.25x) | 194 (1.46x) | 3.24x to 3.25x | 1.902 / 7.630 | 878 | 2,687 (2,646 to 2,722) |
<!-- END GENERATED: bm25_speed -->

On FiQA (57,638 documents) the default evaluator answers, on one thread at k = 10, 4,926 queries per second against 1,668 for exhaustive scoring (medians of three rounds, two of them clean). NQ (2.7 million documents) measured 772 against 133, with a p99 of 5.66 ms, in three clean rounds. At k = 100 MaxScore is slightly slower than exhaustive scoring on ArguAna in every round and level with it on NFCorpus (SciFact is just above 1 here; on the runners it is just below 1 with exact lengths and above it with Lucene norms).

**A cheaper MaxScore step: a norm table and a prefetch.** A profile of one serve process on NQ (`results/query_cost_nq.json`, `results/query_cost_outcome.json`) put 86% of its CPU in the Rust evaluation, where MaxScore takes 81,152 steps per query and turns away 98.8% of the candidates it steps to. Each step reads the candidate's length from an array much larger than the cache and computes its BM25 length norm from it. Two opt-in switches make that cheaper without changing a result or the work done: `norm_table` keeps the finished norm of every document (4 bytes each, built on first use), and `prefetch` asks the CPU for the entry of the document that an essential list will offer 8 postings later. `bench/evaluator_ab.py` times four evaluators on the same sampled test queries, one thread, one query at a time, timed inside Rust, in 8 rounds that rotate which arm runs first, and compares every result with exhaustive scoring. Ratios are scored on the 70% of queries held out from tuning. One run per dataset, each on a GitHub `ubuntu-latest` runner:

<!-- BEGIN GENERATED: evaluator_ab -->
| Dataset (runner CPU) | Documents | Held-out queries | Mean query terms | k | Plain MaxScore, ms per query | Norm table + prefetch: time relative to plain MaxScore, median of the rounds (min to max) | Held-out queries it was faster on | Block-max MaxScore, relative time | Block-max WAND, relative time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nq (AMD EPYC 9V45 96-Core Processor) | 2,681,468 | 2,416 | 6.3 | 10 | 2.44 | 0.864 (0.750 to 0.994) | 2,394 | 1.53 | 1.82 |
| nq (AMD EPYC 9V45 96-Core Processor) | 2,681,468 | 2,416 | 6.3 | 100 | 3.91 | 0.902 (0.828 to 0.986) | 2,400 | 1.54 | 1.81 |
| hotpotqa (INTEL(R) XEON(R) PLATINUM 8573C) | 5,233,329 | 2,800 | 10.7 | 10 | 11.17 | 0.944 (0.936 to 0.964) | 2,795 | 1.86 | 2.33 |
| hotpotqa (INTEL(R) XEON(R) PLATINUM 8573C) | 5,233,329 | 2,800 | 10.7 | 100 | 15.39 | 0.956 (0.942 to 0.976) | 2,784 | 1.86 | 2.13 |
<!-- END GENERATED: evaluator_ab -->

All four evaluators returned the exhaustive top-k on every query in both runs, and the new arm takes the same steps as plain MaxScore. On HotpotQA it spends 5.5% less time at k = 10 and 4.4% less at k = 100, steadily: every round's ratio is between 0.936 and 0.976. On NQ the median is 13.6% less at k = 10, and 9.8% less at k = 100, but that is not a steady gain. The new arm's rounds at k = 10 took 4.9 to 5.3 s while plain MaxScore's took 5.0 to 7.0 s, and the ratio followed plain MaxScore's round time (correlation -0.98): from 25% less in its slowest round to 0.6% less in its fastest. Counting each query's fastest round instead gives 1.9% less on NQ and 5.0% less on HotpotQA. The NQ median is therefore the middle of a disturbed run, not a quiet-machine figure. Why plain MaxScore was slowed in some rounds and the new arm was not was not measured; contention for the cache from the host's other tenants would fit. The gain held with each arm running first.

Six further runs were made to size the NQ gain. Each was noted in a dated addendum to the prediction before it ran, none is scored, and no verdict changed. Two repeat the NQ run. Two, one per dataset, alternate the arms inside each query instead of per round: plain, new, new, plain back to back, with the leader swapping every query and every pass; the figure given is each arm's first run of the four. Two more NQ runs do both designs in one process. Every result that was compared again matched exhaustive scoring; the interleaved runs compare each query's four results on the first of their four passes and only time the rest. Milliseconds in this table are means over every timed run, so the two designs compare like for like; the table above gives the median round.

<!-- BEGIN GENERATED: evaluator_ab_runs -->
| Run | Runner CPU | L3 cache | Timing design | Plain MaxScore, mean ms per query over the run, k = 10 | Norm table + prefetch, the same | Time relative to plain MaxScore at k = 10 (lowest to highest part of the run) | At k = 100 | Plain MaxScore's slowest round over its fastest, k = 10 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| NQ, scored | AMD EPYC 9V45 96-Core Processor | not recorded | arms take turns per round | 2.46 | 2.11 | 0.864 (0.750 to 0.994) | 0.902 (0.828 to 0.986) | 1.40x |
| NQ, repeat 1 | Intel(R) Xeon(R) 6973P-C | 480 MiB | arms take turns per round | 2.40 | 2.25 | 0.932 (0.875 to 1.047) | 0.944 (0.906 to 0.958) | 1.12x |
| NQ, repeat 2 | AMD EPYC 9V45 96-Core Processor | 32 MiB | arms take turns per round | 2.20 | 2.04 | 0.924 (0.873 to 1.003) | 0.931 (0.873 to 0.994) | 1.17x |
| NQ, interleaved only | AMD EPYC 9V74 80-Core Processor | 32 MiB | arms alternate inside each query | 3.19 | 2.45 | 0.768 (0.758 to 0.779) | 0.884 (0.870 to 0.895) | n/a |
| NQ, both designs, run 1 | AMD EPYC 9V45 96-Core Processor | 32 MiB | arms take turns per round | 2.29 | 2.04 | 0.944 (0.779 to 0.967) | 0.906 (0.830 to 0.971) | 1.35x |
| NQ, both designs, run 1 | AMD EPYC 9V45 96-Core Processor | 32 MiB | arms alternate inside each query | 2.93 | 2.06 | 0.702 (0.681 to 0.728) | 0.797 (0.791 to 0.803) | n/a |
| NQ, both designs, run 2 | Intel(R) Xeon(R) 6973P-C | 480 MiB | arms take turns per round | 2.36 | 2.23 | 0.933 (0.905 to 1.017) | 0.955 (0.921 to 1.004) | 1.05x |
| NQ, both designs, run 2 | Intel(R) Xeon(R) 6973P-C | 480 MiB | arms alternate inside each query | 2.39 | 2.17 | 0.906 (0.901 to 0.911) | 0.941 (0.934 to 0.947) | n/a |
| HotpotQA, scored | INTEL(R) XEON(R) PLATINUM 8573C | not recorded | arms take turns per round | 11.15 | 10.55 | 0.944 (0.936 to 0.964) | 0.956 (0.942 to 0.976) | 1.07x |
| HotpotQA, interleaved only | AMD EPYC 9V74 80-Core Processor | 32 MiB | arms alternate inside each query | 13.56 | 12.35 | 0.911 (0.891 to 0.919) | 0.950 (0.935 to 0.959) | n/a |
<!-- END GENERATED: evaluator_ab_runs -->

Round by round, the four further NQ runs gave 5.6% to 7.6% less time than plain MaxScore at k = 10 and 4.4% to 9.4% less at k = 100. At k = 10 only one of them was steady, with plain MaxScore's rounds within 1.05x of each other: 6.6% less, on a Xeon with a 480 MiB L3 cache. At k = 100 two were steady, both on that Xeon model: 4.4% and 5.5% less. In three of the four, one round at k = 10 had the new arm slower than plain MaxScore, by up to 4.8%, so the scored run's "faster in every round" does not repeat.

The two designs nearly agree on that Xeon (0.906 interleaved against 0.933 at k = 10) and disagree on an EPYC with a 32 MiB L3 cache (0.702 against 0.944), in one process on one runner. The disagreement is all in plain MaxScore: interleaved with the new arm, its queries averaged 2.93 ms there against 2.29 ms in its own rounds, while the new arm's averaged 2.06 and 2.04 ms. The likely cause, inferred from these timings and not counted as cache misses, is that on a small cache the two arms evict each other's per-document arrays, which the prefetch hides for the new arm only. If so, the interleaved EPYC figures (23% and 29% less at k = 10) are plain MaxScore under cache pressure, not either evaluator running alone. The same sensitivity would explain the rounds in which plain MaxScore ran slow: at k = 10 the new arm's rounds spread 1.07x to 1.14x in all five round-by-round NQ runs, while plain MaxScore's spread 1.05x and 1.12x on the two Xeon runs and 1.17x to 1.40x on the three EPYC runs. The single-thread NQ gain is therefore not one number: 4.4% to 6.6% with a steady baseline and a large cache, and more when the length array is being evicted. On HotpotQA the interleaved run gave 0.911 at k = 10 and 0.950 at k = 100, against 0.944 and 0.956 round by round on another CPU; its queries of 17 or more terms were 1.3% and 2.2% slower with the new arm.

Within each dataset the ratio rises with query length. On HotpotQA at k = 10 it is 0.82 for queries of three or four terms, 0.90 for five to eight and 0.95 for nine to sixteen; on NQ, from its disturbed rounds, 0.80, 0.87 and 0.92. HotpotQA's queries are longer on average, but at equal length the two datasets still differ and they ran on different CPUs, so the gap between them cannot be split into query length, collection and machine here. The table is 10.7 MB on NQ and 20.9 MB on HotpotQA and took 2.2 and 3.4 ms to build. The prefetch distance was fixed beforehand on the tuning queries of dbpedia-entity (`results/evaluator_ab_diag2_dbpedia.json`), where, without the norm table, distances of 4 and 16 came within 0.005 of it at both cutoffs.

The two block-based evaluators are slower on both datasets at both cutoffs. Block-max WAND takes 53% to 70% of plain MaxScore's steps, so each of its steps costs roughly three to four times as much: block checks, seeks and a re-sort of the lists per step. Block-max MaxScore (`block_maxscore`, written for this comparison, opt-in) is a negative result. It adds a range skip on the essential lists' block bounds and a per-candidate bound from the block's shortest document; the range skip fires 44 times per query on NQ at k = 10, the steps fall by under half a percent, and the extra checks cost more than the scoring they avoid.

Of 11 claims pre-registered for these two runs (`results/evaluator_ab_prediction.json`), 9 held (`results/evaluator_ab_outcome.json`). Both misses are HotpotQA at k = 10: its ratio was predicted to be at most 0.93, and at most 0.90 on both datasets. Plain MaxScore is still the default and every speed published above is its own. The per-node A/B of the new arm in a serve process follows below, with its own prediction; a dated addendum to this prediction says the new arm becomes the default only if that also holds, and lists what would decide against it: any mismatch, a gain that does not show under served load in each run order, the table's memory per segment, and its rebuild whenever the average document length changes, which on a live or sharded index is every refresh. Limits: the scored result is one run per dataset on shared runners of two different CPU models, so the gap between the datasets mixes query length, collection and machine; the cache explanation rests on timings, with no miss counters; one thread with no server; x86-64 only.

**The same switches on a serve node.** `bench/served_ab.py` starts a fresh serve process for every block (three uvicorn workers pinned to three CPUs, the compiled generator on the fourth) with `SE_NORM_TABLE=1` and `SE_PREFETCH=8` or without them, in the order A B, B A, B A, A B, so each arm leads half the pairs. Each block confirms its arm from `/health`, then runs one closed-loop row at 1 client and one at 32 clients for 30 seconds each; server CPU per query is the server process tree's user and system time over the row. NQ at k = 10, 12 blocks per run, on two GitHub Actions runners: `results/served_ab_nq.json` is the scored run, `results/served_ab_nq_repeat1.json` a repeat announced in a dated addendum before it ran.

<!-- BEGIN GENERATED: served_ab -->
| Run | Runner CPU | L3 cache | Clients | Plain MaxScore: QPS | Plain MaxScore: server CPU ms per query | Norm table + prefetch: QPS | Norm table + prefetch: server CPU ms per query | CPU per query, new over plain: mean of the pairs (lowest to highest pair) | Pairs plain MaxScore led / pairs the new arm led | The same without the run's first pair | Plain MaxScore's most expensive block over its cheapest |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scored | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz | 48 MiB | 1 | 268 | 3.72 | 298 | 3.33 | 0.896 (0.861 to 0.911) | 0.890 / 0.903 | 0.904 / 0.903 | 1.06x |
| scored | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz | 48 MiB | 32 | 618 | 4.82 | 669 | 4.45 | 0.924 (0.904 to 0.936) | 0.923 / 0.925 | 0.932 / 0.925 | 1.03x |
| repeat, not scored | INTEL(R) XEON(R) PLATINUM 8573C | 260 MiB | 1 | 269 | 3.70 | 289 | 3.45 | 0.932 (0.916 to 0.947) | 0.930 / 0.933 | 0.931 / 0.933 | 1.02x |
| repeat, not scored | INTEL(R) XEON(R) PLATINUM 8573C | 260 MiB | 32 | 638 | 4.67 | 676 | 4.40 | 0.943 (0.937 to 0.948) | 0.942 / 0.944 | 0.942 / 0.944 | 1.02x |
<!-- END GENERATED: served_ab -->

With 32 clients the new arm used 7.6% less server CPU per query on the scored run and 5.7% less on the repeat, and served 8.2% and 6.0% more queries per second. With one client it used 10.3% and 6.8% less. It was the cheaper arm in every pair of blocks, at both client counts, on both runs (the highest ratio is 0.948), and the first 200 queries returned the same hits in all 24 blocks.

Of 8 claims pre-registered for the scored run (`results/served_ab_prediction.json`), 7 held (`results/served_ab_outcome.json`), among them the primary one: at most 0.93 of plain MaxScore's CPU per query with 32 clients in each order, measured at 0.923 and 0.925. The margin is thin. That run's first block, plain MaxScore on a just-started runner, cost 2.8% more CPU per query than the mean of plain MaxScore's other five; with the first pair set aside, the order plain MaxScore led reads 0.932. The repeat missed the line in both orders, at 0.942 and 0.944, and its first block was no outlier; of the 5 expectations set for it in the addendum, 1 held. So the served gain is 5.7% to 7.6% of server CPU depending on the runner, and "at least 7% less in each order" held on one runner of the two. The one scored miss was my claim that a cache of 64 MiB or less would give 0.90 or lower: the scored runner has 48 MiB and gave 0.924. The runner with the smaller cache did gain more, as in the single-thread runs, but that is one run on each of two machines that also differ in CPU model, and no run counted cache misses.

What the table costs: 4 bytes per document, 10.7 MB for NQ, in each worker. The three workers' resident memory after the load was 30 MiB higher with it on the scored run. Building it took 1.9 ms and 2.2 ms in the bench process, and a fresh server's first search took a median 17.1 ms with it against 11.2 ms without on the scored run. On a live or sharded index the table is rebuilt whenever the average document length changes, which is every refresh; that was not measured under load. The switches stay off unless set, and plain MaxScore remains the evaluator behind every published speed. By the rule written before the run, the scored result proposes the new arm as the default for a static index; the repeat says the bar it cleared does not carry to a second runner. The decision taken on both runs is to leave the default alone and close this lever: plain MaxScore stays the library default, and the two switches stay available for a static index (`results/served_ab_outcome.json` has the case each way). They do not reach a live index, which is what the public demo serves: the server reads them only for a static one, and a live index would rebuild the table after every refresh that changes the average document length. Limits: two runs on two shared runners; the server's three CPUs are hyperthreads of two cores, one of them shared with the generator; closed loop, BM25 only, one static index. The workers share one memory-mapped copy of the index file; each builds its own table.

### What one index costs as the collection grows: 2.7M and 8.8M passages

The index file is memory-mapped on load, so serving processes share one copy of it. What stands between one node and tens of millions of documents is the file's size (doc ids and frequencies are stored raw, 8 bytes a posting) and the builder's memory (every posting is on the heap until the file is written). `bench/index_scale.py` measures both: it streams a corpus into the builder and records seconds and resident memory per phase, the file's bytes by section, and what the postings would take delta-encoded and bit-packed in the blocks of 128 postings the pruning metadata already uses. The prediction (`results/packed_postings_prediction.json`) was pushed before either run. Each run is one free GitHub Actions runner (4 vCPU, 16 GB).

<!-- BEGIN GENERATED: index_scale -->
| Corpus | Passages | Postings (per passage) | Index file, MB | Postings' share of the file | Add + build + save, s | Peak resident memory while building, GiB (bytes per posting) | Postings packed, bits each: doc-id gaps + frequencies + widths = total | File with the postings packed, MB (share of the current file) | What is not postings, share of that file | Runner CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| NQ | 2,681,468 | 118,640,084 (44.2) | 1,071.9 | 88.6% | 99.4 | 2.32 (21.0) | 10.64 + 2.41 + 0.26 = 13.29 | 334.8 (0.313) | 36.7% | AMD EPYC 7763 64-Core Processor |
| MS MARCO passage | 8,841,823 | 266,126,090 (30.1) | 2,476.3 | 86.0% | 155.3 | 5.26 (21.3) | 10.75 + 2.40 + 0.28 = 13.42 | 830.8 (0.336) | 41.8% | AMD EPYC 9V45 96-Core Processor |
<!-- END GENERATED: index_scale -->

Packed, the postings are about a fifth of their raw size and each file about a third of what it is now. That is a count over the postings, not a file yet: the format is the next step, with its own claims in the same prediction.

The builder's memory peaked at 2.3 times the finished file on both corpora. The peak is in `build()`, which copies every posting into two flat arrays while the builder's map still holds its pages. Scaled to the 21,015,324 passages of the Wikipedia split DPR uses, at NQ's postings per passage, that is 18.4 GiB: more than the runner has. The prediction's first decision rule (an estimate above 12 GiB) therefore puts a bounded-memory builder ahead of that run. Disk does not bind: the runners started with 92 GB free.

Retrieval quality at this size, against Pyserini's published BM25 on the same dev queries (the reference and its source are in the prediction file):

<!-- BEGIN GENERATED: index_scale_quality -->
| BM25, k1 = 0.9, b = 0.4, 6,980 dev queries | MRR@10 | Recall@1000 |
|---|---:|---:|
| Pyserini, published | 0.1840 | 0.8526 |
| Ours, exact lengths | 0.1841 | 0.8526 |
| Ours, Lucene's one-byte norms | 0.1838 | 0.8524 |
<!-- END GENERATED: index_scale_quality -->

The table ranks tied scores the way `trec_eval` does; in our own tie order MRR@10 with exact lengths is 0.1844.

Of 17 claims written before the runs, 15 held (`results/packed_postings_outcome.json`):

<!-- BEGIN GENERATED: packed_postings_claims -->
| Claim, written before the runs | Probability given | Measured | Held |
|---|---:|---:|---|
| NQ has between 100M and 125M postings | 0.75 | 118.6M | yes |
| postings_share on NQ is between 0.80 and 0.90 | 0.75 | 0.886 | yes |
| bits_per_posting on NQ is between 10 and 15 | 0.70 | 13.29 | yes |
| bits_per_posting on MS MARCO is between 11 and 16 | 0.65 | 13.42 | yes |
| planned_over_current on NQ is between 0.28 and 0.42 | 0.70 | 0.312 | yes |
| other_share_of_planned on NQ is at least 0.40: once the postings are packed, the dictionary, ids and block metadata are two fifths of the file or more | 0.60 | 0.367 | **no** |
| peak on NQ is between 1.5 and 2.6 GiB | 0.70 | 2.32 GiB | yes |
| peak_per_posting is between 13 and 23 bytes on both corpora | 0.65 | 20.93 and 21.22 | yes |
| MS MARCO has between 230M and 300M postings | 0.70 | 266.1M | yes |
| MS MARCO's version-2 file is between 2.1 and 3.0 GB (10^9 bytes) | 0.70 | 2.48 GB | yes |
| peak on MS MARCO is below 8 GiB, so 8.8M passages build on a 16 GB runner with the current builder | 0.85 | 5.26 GiB | yes |
| peak on MS MARCO is between 3.5 and 6.5 GiB | 0.60 | 5.26 GiB | yes |
| build_s on NQ is between 80 and 150 s | 0.70 | 99.4 s | yes |
| build_s on MS MARCO is between 200 and 420 s | 0.65 | 155.3 s | **no** |
| mrr on MS MARCO dev with exact lengths is within 0.003 of Pyserini's 0.1840 | 0.80 | 0.1841 | yes |
| mrr on MS MARCO dev with Lucene's one-byte norms is within 0.002 of Pyserini's 0.1840 | 0.70 | 0.1838 | yes |
| recall@1000 on MS MARCO dev with exact lengths is within 0.005 of Pyserini's 0.8526 | 0.75 | 0.8526 | yes |
<!-- END GENERATED: packed_postings_claims -->

The two misses: the sections that are not postings are 36.7% of NQ's packed file where I predicted two fifths or more (41.8% on MS MARCO), and MS MARCO built in 155 s where I predicted 200 to 420.

Limits: one run per corpus, on different runner CPUs, so the seconds do not compare between rows. The peak is the whole Python process's resident memory. The corpus is BEIR's copy of MS MARCO, not the collection Pyserini indexed. The 21M estimate assumes the peak stays proportional to postings, which two sizes support and do not prove.

### Bit-packed postings: the index file at a third of its size

The count above is now a file format. Format version 3 stores each block of 128 postings as doc-id gaps and frequencies at the block's widest bit width (`save(path, packed=True)`, or `pack()` in place); the pruning metadata is unchanged, so a query still skips whole blocks by their last doc ids and decodes only the blocks it lands in. Every evaluator reads either format through one cursor trait and returns the same hits and the same work counters. `bench/packed_ab.py` builds one index, saves it raw and packed, and compares the two files on every judged query. The claims were written before the baseline's numbers existed (`results/packed_postings_prediction.json`); the commands, how each claim is read and one more claim were pushed before any run (`results/packed_v3_plan.json`).

<!-- BEGIN GENERATED: packed_format -->
| Corpus | Passages | Queries | Version-2 file, MB | Version-3 file, MB (share) | Packed postings minus the estimate, bytes | Queries with a different top 10 / different work counters | Version 3 over version 2, time per query: rounds version 2 led / rounds version 3 led | Interleaved inside each query | ms per query, version 2 / version 3 | Load, s, version 2 / version 3 | Runner CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| NQ | 2,681,468 | 3,452 | 1,071.8 | 334.7 (0.312) | 0 | 0 / 0 | 0.991 / 1.013 | 1.016 | 2.44 / 2.45 | 0.12 / 0.16 | Intel(R) Xeon(R) 6973P-C |
| MS MARCO passage | 8,841,823 | 6,980 | 2,476.2 | 830.8 (0.335) | 0 | 0 / 0 | 1.151 / 1.146 | 1.127 | 5.17 / 5.96 | 0.20 / 0.47 | AMD EPYC 7763 64-Core Processor |
| NQ, repeat with `evaluate` out of line | 2,681,468 | 3,452 | 1,071.8 | 334.7 (0.312) | 0 | 0 / 0 | 1.187 / 1.179 | 1.160 | 3.01 / 3.57 | 0.13 / 0.20 | INTEL(R) XEON(R) PLATINUM 8573C |
| MS MARCO passage, repeat with `evaluate` out of line | 8,841,823 | 6,980 | 2,476.2 | 830.8 (0.335) | 0 | 0 / 0 | 1.056 / 1.053 | 1.074 | 5.33 / 5.60 | 0.15 / 0.33 | AMD EPYC 9V45 96-Core Processor |
<!-- END GENERATED: packed_format -->

The packed file is the size the baseline counted, to the byte, and no query returned a different top 10 from it. What it costs in query time depends on the machine: nothing on one CPU (1.02 at most, against a raw path that was itself 5.6% slow in that build; 1.07 against main's raw path) and between 1.05 and 1.19 times the raw file's time on three others. Each row is one run on one runner, and the four rows are four CPUs.

Of 6 claims scored on the first two rows, 4 held (`results/packed_v3_outcome.json`):

<!-- BEGIN GENERATED: packed_v3_claims -->
| Claim, written before the runs | Probability given | Measured | Held |
|---|---:|---:|---|
| an index saved as version 3 and loaded returns the same top 10 (ids and scores, bit for bit) as the version-2 file on every NQ test query and every MS MARCO dev query | 0.97 | 0 queries differ | yes |
| the packed postings in a version-3 file take exactly packed_estimate's doc_bytes + tf_bytes + two bytes a block | 0.80 | 0 and 0 bytes apart | yes |
| plain MaxScore at k = 10 on NQ, one thread, in memory: version 3 takes between 1.00 and 1.30 times version 2's time per query in the round-by-round design, in each order | 0.60 | 0.991 and 1.013 | **no** |
| that ratio is at most 1.30 | 0.75 | 1.013 | yes |
| the demo's base index converted to version 3 offline is at most 0.40 of its 1,209,138,288 bytes | 0.65 | 0.247 | yes |
| on the same NQ version-2 file and runner, the build at the measured commit takes between 0.97 and 1.03 times the time per query of the build at main b4f611c (plain MaxScore, k = 10, every judged query, 3 rounds a process, 8 processes in the order base new new base new base base new): the median over the four pairs of processes, with the same top-k from both builds | 0.60 | 1.056 | **no** |
<!-- END GENERATED: packed_v3_claims -->

The two misses. On NQ the packed file was as fast as the raw one, where I predicted it slower: one order read 0.991. And the raw path itself was 5.6% slower than with main's build. The evaluators had become generic over the posting list, and both copies were inlined into one function. Keeping `evaluate` out of line removed that:

<!-- BEGIN GENERATED: raw_path -->
| This branch's build | Commit | Time per query over main's build: median of four pairs | Pairs main's build led / pairs this build led | The four pairs | ms per query, main's build / this build | Same top 10 | Runner CPU |
|---|---|---:|---:|---|---:|---|---|
| as first measured | `9f11e52` | 1.056 | 1.055 / 1.061 | 1.058, 1.053, 1.068, 1.052 | 2.27 / 2.42 | yes | Intel(R) Xeon(R) 6973P-C |
| with `evaluate` out of line | `fcaea40` | 0.980 | 0.980 / 0.979 | 0.980, 0.994, 0.964, 0.980 | 3.11 / 3.05 | yes | INTEL(R) XEON(R) PLATINUM 8573C |
<!-- END GENERATED: raw_path -->

That fix changed the build, so both corpora were run again, with claims written first (`results/packed_v3_repeat_plan.json`). Of those 5, 3 held:

<!-- BEGIN GENERATED: packed_v3_repeat_claims -->
| Claim, written before the repeat | Probability given | Measured | Held |
|---|---:|---:|---|
| with the change, the build at the measured commit takes between 0.97 and 1.03 times the time per query of the build at main b4f611c on the same NQ version-2 file (the same check as raw_path_unchanged: the median over the four pairs of processes, the same top-k from both builds) | 0.65 | 0.980 | yes |
| version 3 over version 2 on NQ, round by round: the larger of the two medians by leading format is at most 1.15 | 0.70 | 1.187 | **no** |
| both of those medians are between 0.98 and 1.10 | 0.50 | 1.187 and 1.179 | **no** |
| version 3 over version 2 on MS MARCO, round by round: the larger of the two medians by leading format is between 1.05 and 1.25 | 0.65 | 1.056 | yes |
| no query on either corpus returns a different top 10 or different work counters from the two files | 0.97 | 0 queries differ | yes |
<!-- END GENERATED: packed_v3_repeat_claims -->

NQ's repeat read 1.19 where its first run read 1.01, with a different build on a different CPU. A third check, planned before it ran (`results/packed_v3_fix_check_plan.json`), timed the build before the fix and the build after it on one runner. The fix made the raw path faster (0.965 of its time before) and did not make the packed path faster (1.014), so on that runner the packed file cost 11% over the raw one before the fix and 16% after it.

The decision: the packed format is opt-in. `save` writes the format the index is held in, which is raw for an index just built and packed after `pack()` or after loading a packed file; `save(path, packed=True)` asks for the packed one, and `load` reads either. The rule written in advance made the packed format the default at 1.15 times the raw path's time or less. NQ's first run is under that; MS MARCO's first run, at 1.151, and NQ's repeat are over it, and I took the stricter reading before the repeat ran. A faster block decode comes before the default changes. The demo's base index converts offline from 1,209 MB to 299 MB, and the packed file written back raw is the source byte for byte; the running demo was not touched.

Limits: one run per row, on whatever CPU the runner had, so the corpora's difference is not separated from the machines'. Everything is in memory: both files are mapped and every posting has been read before timing, so nothing here measures an index larger than memory, the case the format is for. The raw-path fix is shown to work, not explained. The block decode is scalar.

### Building in bounded memory: parts merged on disk

The builder holds every posting on the heap until the file is written, which is why the estimate for the Wikipedia passages above is more than a runner has. The index can now also be built as parts: a fixed number of documents is indexed, saved packed and dropped, and `InvertedIndex.merge_files` merges the part files into one packed file. The parts are memory-mapped, their dictionaries are merged in term order, and each term's postings are joined, re-cut into blocks and written to disk one term at a time. The heap holds the output's small sections and one posting list (`search_engine.parts`, `crates/searchcore/src/inverted_index/merge.rs`).

The merged file is the file one build of the same documents saves packed, byte for byte. That is a test, for random cut points and parts in either format, and it was checked by hash on NQ and MS MARCO. The check builds a corpus twice on one runner, in one go and in parts. Its plan, with 16 claims, was pushed before the first run, and each corpus was run twice.

<!-- BEGIN GENERATED: parts_build -->
| Corpus | Passages | Parts (passages a part) | Merged file is the one-build file | Largest peak of a part, GiB | Merge, anonymous memory, GiB | Peak resident memory, GiB: in parts / in one go (ratio) | Build, s: in parts / in one go (ratio) | Of which the merge, s | Part files over the merged file | Runner CPU |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| NQ | 2,681,468 | 6 (500,000) | yes | 0.57 | 0.30 | 0.65 / 2.31 (0.280) | 78.2 / 78.9 (0.991) | 3.6 | not recorded | AMD EPYC 9V45 96-Core Processor |
| NQ, rerun | 2,681,468 | 6 (500,000) | yes | 0.56 | 0.34 | 0.69 / 2.31 (0.299) | 76.1 / 77.4 (0.983) | 2.3 | 1.144 | Intel(R) Xeon(R) 6975P-C |
| MS MARCO passage | 8,841,823 | 9 (1,000,000) | yes | 0.78 | 0.72 | 1.57 / 5.26 (0.299) | 194.2 / 194.4 (0.999) | 9.3 | not recorded | AMD EPYC 9V74 80-Core Processor |
| MS MARCO passage, rerun | 8,841,823 | 9 (1,000,000) | yes | 0.79 | 0.72 | 1.58 / 5.26 (0.300) | 175.6 / 179.9 (0.976) | 8.6 | 1.149 | AMD EPYC 9V45 96-Core Processor |
<!-- END GENERATED: parts_build -->

Built in parts, a corpus peaks at 0.28 to 0.30 of the one-go build's resident memory and takes no more time (0.98 to 1.00 of it). A part's peak grows little as parts go by: the largest later part is at most 1.12 times the first. On NQ the peaks are level after the second part; on MS MARCO they rise over the parts, the last full part's peak 1.07 to 1.08 times the second's, and the memory still held after a part is dropped rises with them. What holds it is not known yet. The merged file equals the one-build file in every run.

<!-- BEGIN GENERATED: parts_build_claims -->
| Claim, written before the runs | Probability given | Measured | Held |
|---|---:|---:|---|
| the file merged from NQ's parts has the SHA-256 of the one-build file saved packed | 0.97 | yes | yes |
| the quality run on NQ's merged file gives exactly the committed one-build run's numbers (results/index_scale_nq.json), with exact lengths and with Lucene's norms | 0.95 | yes | yes |
| the file merged from MS MARCO's parts has the SHA-256 of the one-build file saved packed | 0.97 | yes | yes |
| the quality run on MS MARCO's merged file gives exactly the committed one-build run's numbers (results/index_scale_msmarco.json), with exact lengths and with Lucene's norms | 0.95 | yes | yes |
| part_peak on NQ, 500,000 passages a part, is at most 0.9 GiB | 0.80 | 0.572 | yes |
| part_peak on MS MARCO, 1,000,000 passages a part, is at most 1.1 GiB | 0.80 | 0.782 | yes |
| merge_anon on NQ is at most 1.0 GiB | 0.80 | 0.298 | yes |
| merge_anon on MS MARCO is at most 1.5 GiB | 0.80 | 0.720 | yes |
| peak_over_one_build on NQ is at most 0.6 | 0.75 | 0.280 | yes |
| peak_over_one_build on MS MARCO is at most 0.5 | 0.75 | 0.299 | yes |
| growth on NQ is at most 1.25: the parts' memory does not climb with the collection | 0.70 | 1.120 | yes |
| time_over_one_build on NQ is at most 1.25 | 0.75 | 0.991 | yes |
| parts_over_file on NQ is at most 1.35 | 0.75 | not recorded | not scored |
| growth on MS MARCO is at most 1.25: the parts' memory does not climb with the collection | 0.70 | 1.114 | yes |
| time_over_one_build on MS MARCO is at most 1.25 | 0.75 | 0.999 | yes |
| parts_over_file on MS MARCO is at most 1.35 | 0.75 | not recorded | not scored |
<!-- END GENERATED: parts_build_claims -->

Of the plan's claims, 14 held and none missed. The other two, the part files' size on disk, were not measured by the first runs, through a fault in my own benchmark: on Linux it wrote a memory reading over each part's recorded file size, and my tests, run on a Mac where that reading does not exist, did not see it. The fix has a test that fails without it. An addendum pushed before a rerun at the fixed commit scores that claim there, with its bound unchanged:

<!-- BEGIN GENERATED: parts_build_rerun_claims -->
| Claim, written before the rerun | Probability given | Measured | Held |
|---|---:|---:|---|
| parts_over_file on NQ is at most 1.35 | 0.75 | 1.144 | yes |
| parts_over_file on MS MARCO is at most 1.35 | 0.75 | 1.149 | yes |
<!-- END GENERATED: parts_build_rerun_claims -->

By the rule written in the plan, the run over the 21,015,324 Wikipedia passages goes ahead on a standard runner: the merge's anonymous memory scales to 2.3 GiB on the first runs, which the rule reads, and 2.7 GiB on the reruns, against the rule's limit of 8 GiB. Limits: each corpus ran twice, on whatever CPU the runner had, so times compare only within a job; the merge's anonymous memory is read every 0.1 s by a sampling thread, not from a kernel high-water mark; and nothing here is larger than MS MARCO's 8.8M passages.

### One index over 21M Wikipedia passages, built on a free runner

The 21,015,324 passages of DPR's Wikipedia split (100-word passages of the December 2018 English dump, a 4.7 GB download) were indexed on one GitHub Actions runner (4 vCPU, 16 GB): 43 parts of up to 500,000 passages (the last holds 15,324), merged into one packed file of 2.86 GB holding 1,183,143,089 postings. The build took 1,159 s and peaked at 4.58 GiB of resident memory, where the one-go builder was estimated above at 18.4 GiB. The prediction, with 12 claims, was pushed before the run (`results/wiki_scale_prediction.json`); all 12 held.

<!-- BEGIN GENERATED: wiki_scale_sizes -->
| Collection | Passages | Postings | Parts | Merged file, GB | Build, s (of which merge) | Largest peak of a part, GiB | Merge, anonymous memory, GiB | Peak resident memory of the build, GiB | Query, ms (10 results, one thread) | Runner CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| NQ | 2,681,468 | 118,640,084 | 6 | 0.33 | 79 (4) | 0.58 | 0.30 | 0.65 | 3.4 | AMD EPYC 9V45 96-Core Processor |
| MS MARCO passage | 8,841,823 | 266,126,090 | 9 | 0.83 | 195 (10) | 0.79 | 0.72 | 1.58 | 4.5 | AMD EPYC 9V74 80-Core Processor |
| Wikipedia (DPR, 100-word passages) | 21,015,324 | 1,183,143,089 | 43 | 2.86 | 1,159 (44) | 0.73 | 1.39 | 4.58 | 28.5 | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz |
<!-- END GENERATED: wiki_scale_sizes -->

The three rows are three runs on three CPU models, so the times are not a scaling curve. In the Wikipedia row the build's time includes reading and parsing the compressed file, and its peak is the merge's: 1.39 GiB of anonymous memory plus the part files it has mapped. Of that anonymous memory, 0.42 GiB was already held when the last part had been dropped; the merge itself added 0.97 GiB.

Retrieval is scored the way DPR and Pyserini score this collection: the share of the 3,610 Natural Questions test questions with an answer string in one of the first 20 and the first 100 passages. The reference is Pyserini's published BM25 at the same parameters, quoted with its source in the prediction; I did not run Pyserini here.

<!-- BEGIN GENERATED: wiki_scale_quality -->
| BM25, k1 = 0.9, b = 0.4, 3,610 NQ test questions | Top-20 accuracy | Top-100 accuracy |
|---|---:|---:|
| Pyserini, published | 0.6294 | 0.7825 |
| Ours, exact lengths | 0.6301 | 0.7825 |
<!-- END GENERATED: wiki_scale_quality -->

Top-20 accuracy is 0.0008 above the published figure and top-100 equals it to four places. Both are inside the tolerance of 0.01 set in the prediction, so by its rule the index reproduces Pyserini's published BM25 on this test.

<!-- BEGIN GENERATED: wiki_scale_claims -->
| Claim, written before the run | Probability given | Measured | Held |
|---|---:|---:|---|
| the index holds 21,015,324 passages | 0.95 | 21,015,324 | yes |
| 3,610 questions are scored | 0.97 | 3,610 | yes |
| postings is between 1.10 and 1.25 billion | 0.80 | 1,183,143,089 | yes |
| file_gb is between 2.6 and 3.3 | 0.75 | 2.86 | yes |
| part_peak_gib is at most 0.9 | 0.75 | 0.73 | yes |
| growth is at most 1.25 over the 42 full parts | 0.70 | 1.09 | yes |
| merge_anon_gib is at most 3.0 | 0.75 | 1.39 | yes |
| build_peak_gib is at most 7.0, against the 18.4 GiB estimated for one build | 0.75 | 4.58 | yes |
| build_s is at most 1,200 | 0.75 | 1,159 | yes |
| top20 is within 0.01 of Pyserini's 0.6294 | 0.70 | 0.6301 | yes |
| top100 is within 0.01 of Pyserini's 0.7825 | 0.75 | 0.7825 | yes |
| query_ms_k10 is at most 30 | 0.75 | 28.47 | yes |
<!-- END GENERATED: wiki_scale_claims -->

Two claims held narrowly, and both were far from what I expected: the build took 1,159 s against a bound of 1,200 and an expectation of 800, and a query took 28.5 ms at 10 results on one thread against a bound of 30 and an expectation of 12 (41.6 ms at 100 results). I have not measured why either is slower than the smaller collections suggested; the runner's CPU differs from theirs and is not separated from the collection's size.

The parts' peaks rose over the first third of the 42 full parts and were level after it: by thirds they average 0.680, 0.697 and 0.697 GiB. The largest later part is 1.10 times the first, and the last ten full parts average 1.03 times the ten after the first. By the rule written in the prediction, the merge's anonymous memory (71 bytes a passage) scales to 3.3 GiB at 50 million passages, under its limit of 8 GiB, so the next size is built with this merge as it is.

Limits: one run on whatever CPU the runner had. The comparison is of top-k accuracy by answer string against a published number, with exact document lengths where Lucene uses one-byte norms; it is not a comparison of rankings. Query time is one thread on the first 1,000 questions with the whole file in memory. The index file was deleted at the end of the job and is not served anywhere.

### One index over the first 50M passages of MS MARCO v2, built on a free runner

The first 50,000,000 passages of MS MARCO v2 passage (138,364,198 passages in 70 gzipped files inside one tar), taken in file and line order, were indexed on one standard GitHub Actions runner (4 vCPU, 16 GB): 100 parts of 500,000 passages each, merged into one packed file of 5.06 GB holding 1,389,085,780 postings. Each file was fetched by its own byte range of the tar: 8.33 GB, with the tar's member table and the query and judgment files, in 70 s. The build took 1,157 s and peaked at 8.29 GiB of resident memory. The same 50M build ran five more times, as the first step of later jobs on three CPU models: across all six it took 1,011 to 1,319 s and peaked at 8.28 to 8.33 GiB. The prediction, with 13 claims, reached GitHub before the run started (`results/marco_v2_scale_prediction.json`); all 13 held. MS MARCO is for non-commercial research only (Microsoft's terms, in the README of `microsoft/msmarco`): the job deleted the passages and the index, and the results hold counts, times and passage ids.

<!-- BEGIN GENERATED: marco_v2_sizes -->
| Collection | Passages | Postings | Parts | Merged file, GB | Build, s (of which merge) | Largest peak of a part, GiB | Merge, anonymous memory, GiB | Peak resident memory of the build, GiB | Query, ms (10 results, one thread) | Runner CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| NQ | 2,681,468 | 118,640,084 | 6 | 0.33 | 79 (4) | 0.58 | 0.30 | 0.65 | 3.4 | AMD EPYC 9V45 96-Core Processor |
| MS MARCO passage | 8,841,823 | 266,126,090 | 9 | 0.83 | 195 (10) | 0.79 | 0.72 | 1.58 | 4.5 | AMD EPYC 9V74 80-Core Processor |
| Wikipedia (DPR, 100-word passages) | 21,015,324 | 1,183,143,089 | 43 | 2.86 | 1,159 (44) | 0.73 | 1.39 | 4.58 | 28.5 | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz |
| MS MARCO v2 passage, first 50M | 50,000,000 | 1,389,085,780 | 100 | 5.06 | 1,157 (71) | 0.44 | 3.02 | 8.29 | 20.9 | AMD EPYC 9V74 80-Core Processor |
<!-- END GENERATED: marco_v2_sizes -->

The rows are four runs on three CPU models; the MS MARCO v2 run had the CPU model of the MS MARCO passage row. Its build's peak is the merge's: 3.02 GiB of anonymous memory, of which 0.29 GiB was held when the last part had been dropped and 2.74 GiB was added by the merge, plus the part files it maps (3.01 to 3.06 GiB across the six builds). A part's peak went from 0.385 GiB in the first part to at most 0.439 GiB (at most 0.462 GiB across the six builds); by thirds of the 100 parts the peaks average 0.402, 0.408 and 0.415 GiB, with a rank correlation of 0.37 with part order.

No published number exists for a prefix of the collection, so retrieval is scored on the dev and dev2 queries with at least one judged passage among the first 50,000,000, against the judged passages there: MRR@100, R@100 and R@1000 as trec_eval computes them. Anserini's BM25 on the whole collection, quoted with its source in the prediction, is beside them as context, not as a reference: with 2.8 times fewer passages competing, the prefix should score higher, and it does.

<!-- BEGIN GENERATED: marco_v2_quality -->
| BM25, k1 = 0.9, b = 0.4 | Queries | MRR@100 | R@100 | R@1000 |
|---|---:|---:|---:|---:|
| Anserini, published, whole collection (138,364,198 passages), dev | 3,903 | 0.0719 | 0.3397 | 0.5733 |
| Ours, first 50,000,000 passages, dev queries judged in them | 2,755 | 0.1063 | 0.4299 | 0.6566 |
| Anserini, published, whole collection (138,364,198 passages), dev2 | 4,281 | 0.0802 | 0.3459 | 0.5839 |
| Ours, first 50,000,000 passages, dev2 queries judged in them | 3,022 | 0.1123 | 0.4337 | 0.6676 |
<!-- END GENERATED: marco_v2_quality -->

<!-- BEGIN GENERATED: marco_v2_claims -->
| Claim, written before the run | Probability given | Measured | Held |
|---|---:|---:|---|
| the index holds 50,000,000 passages | 0.97 | 50,000,000 | yes |
| dev_kept is between 2,700 and 2,800 | 0.90 | 2,755 | yes |
| dev2_kept is between 2,950 and 3,050 | 0.90 | 3,022 | yes |
| postings is between 1.2 and 1.7 billion | 0.80 | 1,389,085,780 | yes |
| file_gb is between 4.2 and 6.5 | 0.75 | 5.06 | yes |
| part_peak_gib is at most 0.9 | 0.80 | 0.44 | yes |
| growth is at most 1.30 over the 100 parts | 0.70 | 1.14 | yes |
| merge_anon_gib is at most 6.0 | 0.75 | 3.02 | yes |
| build_peak_gib is at most 13.0 | 0.75 | 8.29 | yes |
| build_s is at most 3,600 | 0.75 | 1,157 | yes |
| dev_mrr100 is above the whole collection's 0.0719 and at most 0.20 | 0.80 | 0.1063 | yes |
| dev_r1000 is above the whole collection's 0.5733 and at most 0.85 | 0.80 | 0.6566 | yes |
| query_ms_k10 is at most 60 | 0.75 | 20.84 | yes |
<!-- END GENERATED: marco_v2_claims -->

By the rule written in the prediction, the merge's anonymous memory (64.8 bytes a passage) scales to 8.35 GiB at the whole collection's 138,364,198 passages, under its limit of 10 GiB, so the next run is the whole of MS MARCO v2, scored directly against Anserini's numbers. The rule reads anonymous memory alone; at that size the part files the merge maps would add about 16 GB of file pages beside it, on a runner with 15.6 GiB of memory, and the next prediction has to weigh that.

Limits: the quality figures are one run's; the build figures are the first run's, with the range over all six builds beside them, each on whatever CPU its runner had. The queries scored are those judged in the prefix, not a random sample of the dev sets. Exact document lengths here, Lucene's one-byte norms in the reference. Query time is one thread on the first 1,000 kept dev queries with the whole file in memory.

### One index over all 138M passages of MS MARCO v2, on one free runner

All 138,364,198 passages of MS MARCO v2 passage were indexed on one standard GitHub Actions runner, the class the 50M run used: 277 parts, merged into one packed file of 13.52 GB holding 3,860,731,485 postings. The build took 3,813 s, of which 299 s was the merge, and peaked at 14.46 GiB of resident memory. A second build of the same index, the tie-order rerun below (`results/marco_v2_ties.json`, on an AMD EPYC 9V74), took 3,920 s, 313 s of it the merge, and peaked at 14.50 GiB. A third, the corrected-norms rerun (`results/marco_v2_norms.json`, on the same CPU model as the second), took 3,268 s, 365 s of it the merge, and peaked at 14.41 GiB. All three were built with the same options on a 4-vCPU runner with 15.6 GiB of memory, over the same passages, and every section of the three index files has the same size. They differ in the CPU (the first had an Intel Xeon), in the runner's kernel (the third's was newer) and in the commit: the code that builds and merges is the same in all three, apart from one equivalent pattern in the stemmer and new search-time fields, set to empty or default values when an index is constructed. Which compiler each run used is unknown, and with one run of each, so is the cause of the third build's shorter time. Before the prediction, a probe on a runner (`bench/mmap_probe.py`, its readings in the prediction) held a large heap beside mapped files nearly as large as the runner's memory, to see whether the mapped part files or the heap would run out first. The prediction, with 17 claims, reached GitHub before the run started (`results/marco_v2_full_prediction.json`); 15 held, and the two MRR@100 claims missed. As before, the job deleted the passages and the index, and the results hold counts, times and passage ids.

<!-- BEGIN GENERATED: marco_v2_full_sizes -->
| Collection | Passages | Postings | Parts | Merged file, GB | Build, s (of which merge) | Largest peak of a part, GiB | Merge, anonymous memory, GiB | Peak resident memory of the build, GiB | Query, ms (10 results, one thread) | Runner CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MS MARCO v2 passage, first 50M | 50,000,000 | 1,389,085,780 | 100 | 5.06 | 1,157 (71) | 0.44 | 3.02 | 8.29 | 20.9 | AMD EPYC 9V74 80-Core Processor |
| MS MARCO v2 passage, whole | 138,364,198 | 3,860,731,485 | 277 | 13.52 | 3,813 (299) | 0.45 | 7.22 | 14.46 | 53.0 | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz |
<!-- END GENERATED: marco_v2_full_sizes -->

The merge's resident anonymous memory peaked at 7.22 GiB, but resident memory leaves out swap: during the merge the kernel moved up to 2.76 GiB of the process to swap, and the runner's swap file filled. The merge therefore held at most 9.98 GiB, against the 10 GiB limit the prediction set, while the machine's available memory never sampled below 7.64 GiB (the mapped part files' pages count as available). Free disk was lowest after the merge, at 41.51 GB. This is the edge of the design on one runner: a larger collection needs a merge that does not hold every per-document section on the heap, or an index split across runners.

The comparison with Anserini uses the same passages, queries, judgments, BM25 parameters, analyzer and metrics, with one difference in how tied scores are ranked. This run ranks equal scores as trec_eval does, highest passage id first. Anserini's code (read on its main branch, not run) ranks equal scores lowest passage id first, then rounds each score to four decimals and nudges scores that tie there apart, so that trec_eval keeps Anserini's order.

<!-- BEGIN GENERATED: marco_v2_full_quality -->
| BM25, k1 = 0.9, b = 0.4, all passages | Queries | MRR@100 | R@100 | R@1000 |
|---|---:|---:|---:|---:|
| Anserini, published, dev | 3,903 | 0.0719 | 0.3397 | 0.5733 |
| Ours, 138,364,198 passages, dev | 3,903 | 0.0698 | 0.3394 | 0.5735 |
| Anserini, published, dev2 | 4,281 | 0.0802 | 0.3459 | 0.5839 |
| Ours, 138,364,198 passages, dev2 | 4,281 | 0.0777 | 0.3444 | 0.5841 |
<!-- END GENERATED: marco_v2_full_quality -->

<!-- BEGIN GENERATED: marco_v2_full_claims -->
| Claim, written before the run | Probability given | Measured | Held |
|---|---:|---:|---|
| the index holds 138,364,198 passages: the run finishes on one runner | 0.85 | 138,364,198 | yes |
| all 3,903 dev queries are scored | 0.95 | 3,903 | yes |
| all 4,281 dev2 queries are scored | 0.95 | 4,281 | yes |
| postings is between 3.4 and 4.3 billion | 0.80 | 3,860,731,485 | yes |
| file_gb is between 12.5 and 15.5 | 0.80 | 13.52 | yes |
| part_peak_gib is at most 0.9 | 0.90 | 0.45 | yes |
| growth is at most 1.30 | 0.85 | 1.15 | yes |
| merge_anon_gib is at most 10.0 | 0.85 | 7.22 | yes |
| merge_low_available_gib is at least 2.0 | 0.75 | 7.65 | yes |
| merge_s is at most 1,200 | 0.80 | 298.45 | yes |
| build_s is at most 5,400 | 0.85 | 3,813 | yes |
| disk_free_after_merge_gb is at least 25 | 0.90 | 41.52 | yes |
| dev_mrr100 is within 0.002 of Anserini's 0.0719 | 0.85 | 0.06986 | **no** |
| dev_r1000 is within 0.003 of Anserini's 0.5733 | 0.80 | 0.5735 | yes |
| dev2_mrr100 is within 0.002 of Anserini's 0.0802 | 0.85 | 0.07773 | **no** |
| dev2_r1000 is within 0.003 of Anserini's 0.5839 | 0.80 | 0.5841 | yes |
| query_ms_k10 is at most 120 | 0.80 | 52.93 | yes |
<!-- END GENERATED: marco_v2_full_claims -->

R@1000 is 0.0002 above Anserini's on both sets, but MRR@100 is 0.0021 lower on dev and 0.0025 lower on dev2, outside the bounds written before the run. Ties matter in this collection: trec_eval's order changed the order of the hits in every query.

**The miss, found: the tie order.** A rerun (`results/marco_v2_ties_outcome.json`) rebuilt the index on a different runner CPU (the same size for the file and for each of its sections, and the same per-query metric values to the last bit; no hash of the file was kept), kept each query's top hits, and scored four arms: this run's tie order or Anserini's, with exact lengths or Lucene's one-byte length norms. Each arm was predicted before the run (`results/marco_v2_ties_prediction.json`, 18 claims; 16 held). Duplicate passages tie, so the two tie orders put a judged passage at different ranks among its copies.

<!-- BEGIN GENERATED: marco_v2_ties -->
| Tie order | Lengths | MRR@100, dev | MRR@100, dev2 | Share of the gap closed, dev / dev2 | R@1000, dev | R@1000, dev2 |
|---|---|---:|---:|---:|---:|---:|
| trec_eval's (highest id first) | exact | 0.06986 | 0.07773 | 0.0% / 0.0% | 0.5735 | 0.5841 |
| Anserini's (lowest id first) | exact | 0.07182 | 0.07986 | 95.9% / 86.2% | 0.5735 | 0.5841 |
| trec_eval's (highest id first) | Lucene's one byte | 0.06986 | 0.07785 | -0.3% / 4.6% | 0.5733 | 0.5841 |
| Anserini's (lowest id first) | Lucene's one byte | 0.07181 | 0.07997 | 95.6% / 90.8% | 0.5733 | 0.5841 |
| Anserini, published | | 0.0719 | 0.0802 | | 0.5733 | 0.5839 |
<!-- END GENERATED: marco_v2_ties -->

The first arm repeats the whole-collection run's MRR@100 to the last bit. Anserini's tie order closes 95.8% of the gap on dev and 86.1% on dev2 and leaves R@1000 unchanged, so it is the main cause of the two misses; Lucene's one-byte norms move MRR@100 by less than 0.0002. With both, MRR@100 is 0.0001 under Anserini's on dev and 0.0003 under on dev2, a remainder this rerun does not explain. Anserini's order is emulated from its code, not run, and the comparison is with its published averages, not its run query by query. The two claims that missed are the ones that the norms alone would close the gap, given 0.15 each. The results keep each query's top hits under both norms (passage ids and scores, no text), so a later question about the order is a re-sort, not a rebuild.

<!-- BEGIN GENERATED: marco_v2_ties_claims -->
| Claim, written before the rerun | Probability given | Measured | Held |
|---|---:|---:|---|
| exact_trec MRR@100 on dev is the whole-collection run's 0.0698618376580107, to the last bit | 0.95 | 0.06986 | yes |
| exact_trec MRR@100 on dev2 is the whole-collection run's 0.07773268353167283, to the last bit | 0.95 | 0.07773 | yes |
| exact_anserini MRR@100 on dev is above exact_trec's | 0.75 | 0.07182 | yes |
| exact_anserini MRR@100 on dev2 is above exact_trec's | 0.75 | 0.07986 | yes |
| exact_anserini MRR@100 on dev is within 0.0005 of Anserini's 0.0719 | 0.45 | 0.07182 | yes |
| exact_anserini MRR@100 on dev2 is within 0.0005 of Anserini's 0.0802 | 0.45 | 0.07986 | yes |
| lucene_trec MRR@100 on dev is within 0.0005 of exact_trec's: the one-byte norms alone do not close the gap | 0.75 | 0.06986 | yes |
| lucene_trec MRR@100 on dev2 is within 0.0005 of exact_trec's: the one-byte norms alone do not close the gap | 0.75 | 0.07785 | yes |
| lucene_trec MRR@100 on dev is within 0.0005 of Anserini's 0.0719 | 0.15 | 0.06986 | **no** |
| lucene_trec MRR@100 on dev2 is within 0.0005 of Anserini's 0.0802 | 0.15 | 0.07785 | **no** |
| lucene_anserini MRR@100 on dev is within 0.0005 of Anserini's 0.0719 | 0.55 | 0.07181 | yes |
| lucene_anserini MRR@100 on dev2 is within 0.0005 of Anserini's 0.0802 | 0.55 | 0.07997 | yes |
| exact_anserini R@1000 on dev is within 0.003 of Anserini's 0.5733 | 0.85 | 0.5735 | yes |
| exact_anserini R@1000 on dev2 is within 0.003 of Anserini's 0.5839 | 0.85 | 0.5841 | yes |
| lucene_trec R@1000 on dev is within 0.003 of Anserini's 0.5733 | 0.85 | 0.5733 | yes |
| lucene_trec R@1000 on dev2 is within 0.003 of Anserini's 0.5839 | 0.85 | 0.5841 | yes |
| lucene_anserini R@1000 on dev is within 0.003 of Anserini's 0.5733 | 0.85 | 0.5733 | yes |
| lucene_anserini R@1000 on dev2 is within 0.003 of Anserini's 0.5839 | 0.85 | 0.5841 | yes |
<!-- END GENERATED: marco_v2_ties_claims -->

**The norm arms again, with the corrected encoding (2026-12-31).** The rerun above used the one-byte length encoding that PR 148 corrected, so its two one-byte rows are superseded: all four arms ran once more on the whole collection with the fix (`results/marco_v2_norms_outcome.json`; the prediction, `results/marco_v2_norms_prediction.json`, was frozen first).

<!-- BEGIN GENERATED: marco_v2_norms -->
| Tie order | Lengths | MRR@100, dev | MRR@100, dev2 | Moved from the run above, dev / dev2 | R@1000, dev | R@1000, dev2 |
|---|---|---:|---:|---:|---:|---:|
| trec_eval's (highest id first) | exact | 0.06986 | 0.07773 | 0 / 0 | 0.57353 | 0.58413 |
| Anserini's (lowest id first) | exact | 0.07182 | 0.07986 | 0 / 0 | 0.57353 | 0.58413 |
| trec_eval's (highest id first) | Lucene's one byte | 0.06986 | 0.07787 | +0.000004 / +0.000026 | 0.57353 | 0.58390 |
| Anserini's (lowest id first) | Lucene's one byte | 0.07185 | 0.07998 | +0.000040 / +0.000006 | 0.57353 | 0.58390 |
| Anserini, published | | 0.0719 | 0.0802 | | 0.5733 | 0.5839 |
<!-- END GENERATED: marco_v2_norms -->

The row asked for Anserini's four published figures to their four decimals, and it is not met: two of the four are reproduced, MRR@100 on dev (barely: it is 0.00005 under, at the edge of what rounds to 0.0719) and R@1000 on dev2. MRR@100 on dev2 stays 0.0003 under, and R@1000 on dev is 0.0002 over. The old encoding was not the reason for the dev2 gap: correcting it moved that arm by less than 0.0001 on either set. What is left is still not explained; the analyzer of the time, which cut some tokens differently from Lucene, is a candidate that no claim here tests. The two arms with exact lengths repeated the earlier run to the last bit. Of the 12 claims, 9 held.

<!-- BEGIN GENERATED: marco_v2_norms_claims -->
| Claim, written before the rerun | Probability given | Measured | Held |
|---|---:|---:|---|
| exact_trec MRR@100 on dev is the tie run's 0.0698618376580107, to the last bit: the norm fix does not touch exact lengths | 0.95 | 0.06986 | yes |
| exact_trec MRR@100 on dev2 is the tie run's 0.07773268353167283, to the last bit: the norm fix does not touch exact lengths | 0.95 | 0.07773 | yes |
| exact_anserini MRR@100 on dev is the tie run's 0.07181603983949383, to the last bit: the norm fix does not touch exact lengths | 0.95 | 0.07182 | yes |
| exact_anserini MRR@100 on dev2 is the tie run's 0.07985926147606613, to the last bit: the norm fix does not touch exact lengths | 0.95 | 0.07986 | yes |
| lucene_trec MRR@100 on dev is within 0.0005 of exact_trec's: the corrected norms alone still do not close the gap | 0.85 | 0.06986 | yes |
| lucene_trec MRR@100 on dev2 is within 0.0005 of exact_trec's: the corrected norms alone still do not close the gap | 0.85 | 0.07787 | yes |
| lucene_anserini MRR@100 on dev is within 0.0001 of Anserini's 0.0719 | 0.60 | 0.07185 | yes |
| lucene_anserini MRR@100 on dev2 is within 0.0001 of Anserini's 0.0802 | 0.50 | 0.07998 | **no** |
| lucene_anserini MRR@100 on dev rounds to Anserini's 0.0719 at four decimals (strictly within 0.00005) | 0.45 | 0.07185 | yes |
| lucene_anserini MRR@100 on dev2 rounds to Anserini's 0.0802 at four decimals (strictly within 0.00005) | 0.35 | 0.07998 | **no** |
| lucene_anserini R@1000 on dev rounds to Anserini's 0.5733 at four decimals (strictly within 0.00005) | 0.60 | 0.57353 | **no** |
| lucene_anserini R@1000 on dev2 rounds to Anserini's 0.5839 at four decimals (strictly within 0.00005) | 0.30 | 0.58390 | yes |
<!-- END GENERATED: marco_v2_norms_claims -->

Limits: the figures are the first run's, on an Intel Xeon Platinum 8370C runner; the second build, on another CPU, took 2.9% longer, and the third, on the second's CPU model, 14.2% less. Query time, 53.0 ms at 10 results, is one thread on the first 1,000 dev queries with the whole file in memory. The merge's memory with swap is a bound, not a reading, because the two peaks were sampled apart.

### What one query costs at 50M passages

The roadmap's serving target is 50M documents at 10,000 queries a second with a p99 under 50 ms. `bench/marco_v2_cost.py` measured where one node stands: the first 50,000,000 MS MARCO v2 passages, rebuilt for this run with the same recorded sizes as the 50M run's index (5.06 GB packed; no hash of either file was kept), on one standard GitHub Actions runner (Intel Xeon 6975P-C, 4 vCPUs: 2 cores, 2 threads each), every dev and dev2 query (8,184) at `k = 10` with MaxScore, each query's time and work counters recorded (`results/marco_v2_cost.json`). Warm rows are the median of three passes per query; a cold pass follows `release_pages` and a drop of the page cache.

<!-- BEGIN GENERATED: marco_v2_cost -->
| Pass | Page cache | Queries/s | Mean, ms | p50, ms | p99, ms | p99.9, ms |
|---|---|---:|---:|---:|---:|---:|
| one thread | warm | 51 | 19.4 | 11.3 | 93.6 | 180.2 |
| 4 threads at once | warm | 154 | 25.2 | 14.0 | 130.2 | 256.5 |
| one thread | cold (dropped) | 50 | 19.8 | 11.5 | 95.0 | 183.1 |
| 4 threads at once | cold (dropped) | 159 | 24.6 | 13.4 | 134.4 | 256.7 |
<!-- END GENERATED: marco_v2_cost -->

One node answers 154 queries a second with all 4 vCPUs busy, 3.0 times its one-thread rate on 2 physical cores, and under that load a query's p99 is 130 ms. A cold page cache barely matters on this runner: the drop took the cache from 5.47 GB to 0.40 GB, and the cold pass read 2.76 GB from disk and took 1.03 times as long as the per-query median of the warm passes, which themselves ranged from 0.97 to 1.02 times it. Its first 100 queries took 1.53 times as long, against 0.99 to 1.26 for the warm passes (the first warm pass still read 0.33 GB from disk, since `load` left part of the file uncached), and after its first 1,000 the difference was under 1%. These cuts by query position were chosen after the run. The time sits in the tail: the slowest 10% of queries take 35% of it. Their posting lists are long: a query in the slowest 1% takes 3.9 million evaluator steps, nearly all of them candidates dropped at a block bound, to score 1,710 documents. A query's time follows the total length of its lists (Pearson r 0.61), not the documents it scores (0.05).

Projection, not measured: at 154 queries a second a node, 10,000 a second takes 65 replicas of this node, assuming each query goes to one replica and throughput adds across replicas. No number of replicas brings the loaded p99 of 131 ms under 50 ms: even one query at a time, the p99 is 93.6 ms. The slow queries need to cost 2.7 times less under load (1.9 times less on one thread), which is the next change, with its own prediction.

#### The two evaluator switches on the slow tail

The norm table with prefetch and block-max MaxScore, the two opt-in switches measured on NQ and HotpotQA, were run on the same 50M index with a prediction frozen before the run (`results/marco_v2_arms_prediction.json`); 8 of its 10 claims held (`results/marco_v2_arms_outcome.json`). This run landed on a different runner CPU (AMD EPYC 9V74, 4 vCPUs on 2 cores), so its rows compare with each other and not with the table above. Each arm ran three one-thread and three 4-thread passes in rotation; an arm's time for a query is the median of its one-thread passes, and its time against plain MaxScore is the sum of those over plain MaxScore's.

<!-- BEGIN GENERATED: marco_v2_arms -->
| Evaluator | Time vs plain, all queries | Slowest 1% | Paired inside each query | 1 thread, q/s | 4 threads, q/s | 4-thread p99, ms |
|---|---:|---:|---:|---:|---:|---:|
| MaxScore (default) | 1.00 | 1.00 | 1.00 | 43 | 115 | 150.0 |
| MaxScore, norm table + prefetch 8 | 0.62 | 0.95 | 0.62 | 69 | 180 | 145.5 |
| block-max MaxScore | 1.14 | 1.60 | 1.14 | 37 | 106 | 238.2 |
<!-- END GENERATED: marco_v2_arms -->

Every arm returned plain MaxScore's top 10 on every query in every pass. The norm table with prefetch took 0.62 of plain MaxScore's time, a larger cut than the prediction allowed (its bound of 0.75 came from the NQ and HotpotQA runs, two of them on this same CPU model, where it took 0.80 and 0.92 of plain's time paired), but the cut is in the body of the distribution: 0.76 of plain's time in the slowest tenth of the queries and 0.95 in the slowest 1%, so the loaded p99 barely moved, from 150 to 146 ms. In the slowest 1% one plain MaxScore step costs 36 ns, and 35 ns with the norm table, so what those queries cost is their 3.90 million steps each. Why the norm table barely helps there is an inference that no run measured: spread evenly, their candidates would sit about 13 documents apart, under one 64-byte cache line of 4-byte lengths, against about 115 for the other queries, so most of their length reads would land on lines already loaded. Block-max MaxScore was slower overall and slowest of all on the longest lists, 1.60 times plain's time on the slowest 1% against 1.14 overall, the opposite of the prediction. The norm table with prefetch is the baseline for the next change, which has to take steps out of the tail rather than make each one cheaper; the server default does not change.

#### The fused pivot on the slow tail

Plain MaxScore scans the essential lists twice a step: once to find the next candidate, once to score it and move the cursors on. The fused pivot (`fused_pivot`, arm modifier `+fp`) takes the next candidate in the scoring pass, so a step scans them once. On HotpotQA it took 0.870 of plain MaxScore's time on the held-out queries with the same results, so it was run on the same 50M index with a prediction frozen before the run (`results/marco_v2_fp_prediction.json`); 7 of its 10 claims held (`results/marco_v2_fp_outcome.json`). The run landed on the arms run's CPU model (AMD EPYC 9V74), and each arm ran four one-thread and four 4-thread passes in rotation, measured as above.

<!-- BEGIN GENERATED: marco_v2_fp -->
| Evaluator | Time vs plain, all queries | Slowest 1% | Paired inside each query | 1 thread, q/s | 4 threads, q/s | 4-thread p99, ms |
|---|---:|---:|---:|---:|---:|---:|
| MaxScore (default) | 1.000 | 1.000 | 1.000 | 43.6 | 116.1 | 150.5 |
| MaxScore, fused pivot | 0.976 | 0.973 | 0.976 | 44.7 | 121.1 | 145.0 |
| MaxScore, norm table + prefetch 8 | 0.617 | 0.936 | 0.618 | 70.8 | 185.6 | 143.4 |
| MaxScore, norm table + prefetch 8 + fused pivot | 0.604 | 0.920 | 0.608 | 72.4 | 190.5 | 134.7 |
<!-- END GENERATED: marco_v2_fp -->

All four arms gave plain MaxScore's top 10 on every query, and both fused arms did plain MaxScore's work, every counter equal but the pivot scan, which counted up to 143 more on a query. The gain is small: the fused pivot alone took 0.976 of plain's time, and on top of the norm table and prefetch it took 0.982 of their time on the slowest 1%, short of the 0.95 the prediction set for making it the baseline. So it stays off, and the norm table with prefetch stays the baseline for the next change. The counters say why: a 50M step scans 3.07 essential lists on average and 5.30 on the slowest 1%, against 8.4 on HotpotQA, so the scan it saves is a small part of a step. It did lower the loaded p99, from 143 to 135 ms, with all four passes of the fused arm under all four of the other; at 135 ms no evaluator switch comes near the 50 ms target, and the next change has to take steps out of the tail.

#### High tiers on HotpotQA

High tiers (`tiers`, arm modifier `+tN`, opt-in) try to take steps out. Every list of at least 4,096 postings gets a tier holding the postings whose term score reaches the score of its (df / N)-th best posting; the whole list, now bounded by that cut instead of its best score, leaves the essential set sooner, and the tier keeps the top scores exact. Every arm in both runs below returned plain MaxScore's top 10 for every query. N was chosen by a rule fixed before the runs: the lowest time on the tune part (30% of the queries), from 8, 16 and 32. The base arm is the norm table, prefetch 8 and the fused pivot.

The first runner run (raw index, Intel Xeon Platinum 8573C, `results/evaluator_ab_hotpotqa_tiers.json`) took steps out and lost time: with N = 32 the arm did 0.814 of the base's steps in 1.085 times its time on the held-out queries. Exact counters and a local profile found three costs per step. The tier was a second list type behind an enum, so every posting read paid a match; idle tiers were scanned on every step; and lists sorted by their cut bound, so a split list joined the non-essential prefix early and kept other lists essential, giving fewer but wider steps. After the fixes (a flag on the cursor, a list of the active cursors, sorting by each term's whole bound, packed tiers), the second run used the packed format on another runner (AMD EPYC 7763, `results/evaluator_ab_hotpotqa_tiers2.json`), with each group's steps counted exactly by `bench/tier_steps.py` (`results/evaluator_ab_hotpotqa_tiers2_steps.json`, counts equal to the run's own). The slowest 1% are the 40 queries slowest under the base; the paired columns time each arm against plain MaxScore inside every query and divide by the base's ratio.

<!-- BEGIN GENERATED: tiers_hotpotqa -->
| Evaluator | Tune part: time vs plain MaxScore | Held-out: vs plain | Held-out: vs base | Paired vs base, all | Slowest 1%: vs base | Slowest 1%, paired | p99, ms | Steps a query | Steps, slowest 1% | Lists scanned a step, slowest 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| norm table + prefetch 8 + fused pivot (base) | 0.928 | 0.927 | 1.000 | 1.000 | 1.000 | 1.000 | 44.7 | 226,006 | 949,017 | 14.35 |
| base + high tiers, N = 8 | 0.912 | 0.914 | 0.986 | - | 1.008 | - | 45.7 | 203,241 | 909,218 | 14.37 |
| base + high tiers, N = 16 | 0.909 | 0.908 | 0.980 | 0.978 | 1.004 | 0.999 | 45.3 | 205,261 | 910,448 | 14.37 |
| base + high tiers, N = 32 | 0.903 | 0.904 | 0.975 | 0.983 | 1.004 | 1.001 | 45.4 | 207,677 | 914,253 | 14.37 |
<!-- END GENERATED: tiers_hotpotqa -->

The rule picks N = 32. It took 0.975 of the base's time on the held-out queries and 0.980 paired, the same whichever arm ran first. The slowest 1% got no faster, at 1.004 of the base's time in rounds and 1.001 paired, and the p99 rose. The steps say why. Over all queries the tiers took out 8.1% of the steps and each remaining step cost 7% more, with more seeking: 0.258 seeks a step against 0.231. On the slowest 1% they took out only 3.6%, and steps 5% dearer cancel that. Those queries scan 14.4 essential lists a step; the likely reason, not measured, is that lowering one long list's bound seldom moves enough of the others out of the essential set. The 50M tail is bound by its step count, and tiers take the fewest steps out of the slowest queries, so they were not run at 50M: they stay opt-in, and the next change has to cut the steps of queries with many long lists.

#### Doc-id ranges at 50M: a lower p99 for one client, a cost with every core busy

Doc-id ranges (`ranges`, arm modifier `+rN`, opt-in) run one query as N MaxScore runs over consecutive doc-id ranges, each on its own thread. The runs share the k-th score through one atomic, so the top-k stays exact. The rule in `bench/ranges_rule.py` was fixed before its HotpotQA run. It chose two equal doc-id halves on every query (`maxscore+nt+pf8+r2+l0`); the base is `maxscore+nt+pf8`. Each 50M run (`bench/marco_v2_cost.py --arms`, a runner with 4 vCPUs on 2 cores) timed every dev and dev2 query at one, two and four client threads, against a prediction frozen before the run.

<!-- BEGIN GENERATED: ranges_50m -->
| Run | Arm | p99, 1 client | p99, 2 clients | p99, 4 clients (every vCPU) | q/s, 4 clients | CPU per query, 1 client |
|---|---|---:|---:|---:|---:|---:|
| first run (publish every step), Intel(R) Xeon(R) 6975P-C | base | 92.7 ms | 93.2 ms | 136.5 ms | 198.2 | 13.2 ms |
| first run (publish every step), Intel(R) Xeon(R) 6975P-C | two ranges | 68.2 ms | 73.9 ms | 133.0 ms | 183.2 | 17.5 ms |
| first run (publish every step), Intel(R) Xeon(R) 6975P-C | ranges / base | 0.735 | 0.793 | 0.975 | 0.924 | 1.33 |
| after the fix (publish on rise), AMD EPYC 7763 | base | 115.4 ms | 117.9 ms | 179.5 ms | 148.0 | 17.4 ms |
| after the fix (publish on rise), AMD EPYC 7763 | two ranges | 71.6 ms | 104.9 ms | 198.3 ms | 129.1 | 20.3 ms |
| after the fix (publish on rise), AMD EPYC 7763 | ranges / base | 0.620 | 0.890 | 1.105 | 0.872 | 1.17 |
<!-- END GENERATED: ranges_50m -->

**Which p99 it improves.** With one client the split cut the p99 to 0.620 of the base's after the fix (71.6 ms against 115.4 ms), at 1.17 times the CPU per query. With two clients it was 0.890. With every vCPU busy it costs: the p99 was 1.105 times the base's, at 0.872 of its queries a second. The likely cause, a reading the runs did not measure, is that a split query's second range takes a core another query would have used. Every top-k was exact in every pass of both runs.

**The first run had a bug.** A range published its k-th score to the shared atomic after every scored document, so on few-term queries every step wrote a cache line the other core reads. As a result, 44 queries that took over 20 ms got more than 1.2 times slower, and CPU per query was 1.33 times the base's. After the fix, a range publishes only a score that rose. In the second run no query that took over 20 ms under the base took more than 1.2 times that, and CPU per query on the base's fastest tenth was 1.41 times the base's (AMD EPYC 7763), against 4.02 times in the first run (Intel Xeon 6975P-C). The two runs ran on different CPUs: each compares its arms on one machine, and the change from one run to the other is not the fix's effect alone. The first run held 8 of its 10 claims and the second 9 of 12; the second missed the loaded p99, the loaded queries a second and CPU per query at most 1.15 times the base's. Ranges stay opt-in (`results/marco_v2_ranges_outcome.json`, `results/marco_v2_ranges2_outcome.json`).

#### Document order by graph bisection: block-max WAND's tail on HotpotQA, a loss on NQ

Recursive graph bisection (BP; `InvertedIndex.bp_order`, `permuted`) renumbers the documents so those sharing terms sit close together, which makes doc-id gaps smaller and blocks more uniform. It changes no score: every top 10 on BP order, mapped back to the original ids, had the same scores bit for bit and the same documents above the 10th score as on the original order, for every arm and against exhaustive scoring. Queries with several documents tied at the 10th score can return a different one of those tied documents, because ties follow the internal id; they are counted (`exact.*.tie_only`), not claimed. `bench/bp_ab.py` builds the index, orders it and times every arm on both orders in one process: four rounds with the leading order alternating and the arms rotating, then one pass timing each query four times back to back (original, BP, BP, original). The slowest 1% here are the queries slowest on the original order: under the arm itself in the BP / original columns, under the baseline in the columns against it. A prediction was frozen before the runs (`results/bp_ab_prediction.json`), and a second job on another runner repeated BP to check the order.

<!-- BEGIN GENERATED: bp_order -->
| Dataset | Evaluator | Time, BP / original | Slowest 1%, BP / original | Steps, BP / original | Time vs baseline on original | Slowest 1% vs baseline on original | Paired, BP / original |
|---|---|---:|---:|---:|---:|---:|---:|
| HotpotQA | MaxScore + norm table + prefetch 8 (baseline) | 0.924 | 0.959 | 1.070 | 0.924 | 0.959 | 0.924 |
| HotpotQA | block-max MaxScore + same switches | 0.971 | 0.970 | 1.053 | 1.684 | 1.980 | 0.969 |
| HotpotQA | block-max WAND | 0.506 | 0.526 | 0.553 | 0.970 | 0.846 | 0.507 |
| NQ | MaxScore + norm table + prefetch 8 (baseline) | 1.170 | 0.981 | 1.215 | 1.170 | 0.981 | 1.170 |
| NQ | block-max MaxScore + same switches | 1.197 | 0.981 | 1.209 | 1.755 | 1.552 | 1.190 |
| NQ | block-max WAND | 1.069 | 0.945 | 1.140 | 1.926 | 1.539 | 1.070 |
<!-- END GENERATED: bp_order -->

<!-- BEGIN GENERATED: bp_cost -->
| Dataset | Documents | Queries | Runner | BP wall | BP CPU | Peak resident | Gap cost, BP / original | Packed postings, BP / original | Same order on both runners |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| HotpotQA | 5,233,329 | 7,405 | AMD EPYC 9V74 (measurement) | 273 s | 847 s | 4.72 GiB | 0.630 | 0.923 | yes |
| HotpotQA | 5,233,329 | - | INTEL(R) XEON(R) PLATINUM 8573C (repeat) | 283 s | 889 s | 4.71 GiB | 0.630 | 0.923 | yes |
| NQ | 2,681,468 | 3,452 | AMD EPYC 9V74 (measurement) | 160 s | 503 s | 3.75 GiB | 0.906 | 0.946 | yes |
| NQ | 2,681,468 | - | AMD EPYC 9V45 (repeat) | 151 s | 464 s | 3.76 GiB | 0.906 | 0.946 | yes |
<!-- END GENERATED: bp_cost -->

**HotpotQA.** BP halved block-max WAND's work: 0.553 of its steps and 0.506 of its time. On the original order block-max WAND is slower than the baseline, so on BP order it ran at 0.970 of the baseline's time overall and 0.846 on the slowest 1%, the prediction's decisive claim (at most 0.85). The baseline itself took 1.07 times the steps on BP order but 0.924 of the time, a memory-locality gain; on its slowest 1% that was 0.959, just missing its bound of 0.95.

**NQ.** BP made every arm slower in total time: the baseline took 1.170 times its time and block-max WAND 1.069 times. On the slowest 1% it was faster for every arm: 0.982, 0.982 and 0.946 of the original order's time for the baseline, block-max MaxScore and block-max WAND. NQ's corpus order already keeps each Wikipedia article's passages together (2,572,875 of 2,681,467 adjacent pairs share a title; HotpotQA, one passage per article, has none), and BP's order was worse for these evaluators than that one; its gap cost fell only to 0.906 of the original's.

20 of the 27 claims held (`results/bp_ab_outcome.json`); the misses are the baseline's slowest 1% on HotpotQA and six NQ claims. BP took 284 s and 4.72 GiB at most for HotpotQA's 5.2M documents on one runner and repeated its order exactly on a runner with another CPU. The HotpotQA measurement took 6,997 s, not the 20 minutes planned from a 50-query sizing run, and the first repeat job died in the BEIR download (both in the outcome). **Passage-level BP on a grouped corpus (NQ) is a measured negative.** The prediction's rule sent the row to 50M, so the next step checked MS MARCO v2's file order first (`bench/marco_v2_order.py`, counts only, `results/marco_v2_order.json`): in its first 50M passages 91.6% of adjacent pairs come from one source document, and each of the 4,181,873 documents is a single run of passages. That is NQ's case, where passage-level BP lost, so passage-level BP is not run at 50M. Ordering whole documents instead did not rescue it. `bench/bp_doc.py` keeps every NQ title's passages together in file order and lets BP order the 108,593 titles; against a prediction frozen before the run (`results/bp_doc_outcome.json`, 7 of 11 held, every top 10 exact) the baseline took 1.150 of its file-order time and block-max WAND 1.043, level with passage-level BP. MaxScore scored 2.01 times as many documents fully on that order: the file order lets the top-10 threshold rise sooner, likely because it places high-scoring documents early (not measured). BP is closed for the 50M p99.

#### Four shards at 50M: one client's p99 at 51.4 ms, just over the target

The roadmap row's own setup, measured on one runner (`bench/shard50m.py`, Intel Xeon 6975P-C, 4 vCPUs on 2 cores, `results/shard50m.json`): the first 50M MS MARCO v2 passages cut into four contiguous ranges of 12.5M, one `se-shard` each, behind `se-coordinator` (S1), against the same coordinator over one `se-shard` holding the whole index (W). Each query went to every arm twice in a mirrored order from one client, and every answer matched the whole index's up to tied scores. Against a prediction frozen before the run (`results/shard50m_outcome.json`, 8 of 11 held), S1's one-client p99 was 51.4 ms against W's 94.9 ms, 0.542 of it: the target is missed by 1.4 ms. The prediction had estimated 54 to 67 ms, assuming four searches on two cores would lose more than they did.

<!-- BEGIN GENERATED: shard50m -->
| Arm, one client | p50 | p99 | p99.9 |
|---|---:|---:|---:|
| W: one process, whole index | 7.13 ms | 94.9 ms | 209.5 ms |
| S1: four shards | 5.69 ms | 51.4 ms | 100.0 ms |
| S2: four shards, two rounds | 6.05 ms | 65.3 ms | 136.4 ms |
<!-- END GENERATED: shard50m -->

The query set is not the base's. The prediction said the run would time the 8,184 queries behind the in-process p99s above; those time every dev and dev2 query, while this harness kept the 5,777 with a judged passage in the 50M prefix, so the p99s here are over that subset and the full set was not timed. The split pays in the tail, not the middle: the median query took 0.749 of its whole-index time. Two rounds lengthen one client's path (S2's p99 1.28 times S1's) but serve the most under load: at 4 clients S2 188 q/s with a p99 of 119 ms, W 184 q/s and 123 ms, S1 142 q/s and 137 ms, so with every vCPU busy no arm comes near 50 ms. Building the four ranges at once took 461 s against 1,087 s for the serial build's parts (different runner CPUs, and the 461 s includes each shard's fetch and merge), and the servers took no major faults while timed, so both copies of the index stayed in memory.

#### Four shard runners at 50M, one client, one run: p99 36.8 ms net, under the 50 ms target

The same row with each shard on its own GitHub runner (`bench/shard_hosts.py`, `results/shard_hosts.json`): one workflow run starts 16 runners and elects five in one region, a hub and four shard runners, joined by a WireGuard star over UDP hole punches. The hub times every dev and dev2 query (8,184) through W, S1L (the four shards on the hub, as S1 above) and S1R (the four shard runners), one client, each query twice in a mirrored order, and every answer matched the whole index's up to tied scores. Against a prediction frozen before the run, with a dated addendum that fixed which attempt scores before any was timed (`results/shard_hosts_outcome.json`, 10 of 10 held), S1R's p99 was 37.6 ms gross and 36.8 ms net of the slowest tunnel's median round trip (0.84 ms), against 53.2 ms for S1L and 94.9 ms for W.

<!-- BEGIN GENERATED: shard_hosts -->
| Arm | One client p50 | One client p99 | p99.9 | 4 clients q/s | 4 clients p99 |
|---|---:|---:|---:|---:|---:|
| W: whole index, hub | 7.59 ms | 94.9 ms | 193.8 ms | 158 | 135.8 ms |
| S1L: four shards, hub | 6.30 ms | 53.2 ms | 103.1 ms | 123 | 166.1 ms |
| S1R: four shard runners, gross | 5.07 ms | 37.6 ms | 69.7 ms | 387 | 48.6 ms |
| S1R net of the tunnel (0.84 ms) | - | 36.8 ms | - | - | 47.8 ms |
<!-- END GENERATED: shard_hosts -->

The runners' CPUs differ: the hub was an AMD EPYC 9V74 and the shard runners an EPYC 9V45, an EPYC 9V74, a Xeon 6973P-C and a Xeon Platinum 8573C, whose in-process pass over their shard took 0.75 to 1.13 times the hub's, so another draw of runners would give another p99. The result needs five Azure runners in one region (centralus here): the hosted pool also hands out AWS runners whose NAT no hole punch reaches, and three attempts stood down before the scored one because no region had five (every run and attempt is listed in the outcome, and each slot's cloud, region and CPU in `results/shard_hosts_runs.json`). Under load S1R served 387 q/s at 4 clients, 2.4 times W, since each shard search has a runner to itself; the roadmap's 10,000 q/s is not claimed.

#### 10,000 queries a second at 50M: not reachable on this account's free runners

The account runs 20 jobs at once, of which about 15 runners of 4 vCPUs are budgeted for a cluster (DESIGN.md section 9), so at 10,000 queries a second each query gets 6.0 vCPU-ms in all, against 16.3 for the whole index on one runner (whose one-client p99 of 94.9 ms misses the target anyway) and 24.4 summed over the four shard runners above. Nor can the account gather a cluster in one region: at most 3 to 6 usable runners turned up in one region per attempt (`results/shard_hosts_runs.json`). Two unscored explorations on one 12.5M shard with its own statistics, not claims, point the same way. No exact floor (a start for each query's k-th score) can do better than about 1.36 times: starting each query at its own k-th score, the most a floor can do, took 0.740 of the shard's time. Other exact levers were not measured. Dropping the query terms found in more than 3% of the documents took 0.357 of the time at 0.960 of MRR@10, and it changes results. The plan, the cost model and every lever are in DESIGN.md section 9 ("Plan: 10k QPS at 50M"); the explorations' raw files are `results/qps10k_sizes_explore.json` and `results/qps10k_prune_explore.json`.

### Against Lucene itself: slower per query, builds level at best

`bench/lucene_ab.py` runs Anserini 2.4.0 (Lucene 10.5.0) and this engine on the same passages and queries on one free GitHub runner (`AMD EPYC 9V74`, 4 vCPUs). Query time is one thread, top 10, ours pinned to one vCPU and Lucene's JVM to both hyperthreads of that core (so its own threads need not share the query's vCPU, which favours Lucene, if anything), both warmed by untimed passes, Lucene's index merged to one segment and ours with Lucene's one-byte norms. The `paired` design times Lucene, ours, ours, Lucene inside each query; `blocks` times whole passes in that order; each has three rounds. Milliseconds below are the paired design's. The prediction was frozen before the runs (`results/lucene_lanes_prediction.json`) and asked for a mean and p99 at least 1.2 times as fast as Lucene's, and on MS MARCO v1 a build at least 1.5 times as fast. All three targets missed, and of the 16 claims 8 held (`results/lucene_lanes_outcome.json`).

<!-- BEGIN GENERATED: lucene_lanes_latency -->
| Collection | Queries | Statistic | Lucene ms | Ours ms | Lucene / ours, paired | Lucene / ours, blocks |
|---|---:|---|---:|---:|---:|---:|
| MS MARCO v1, 8.8M | 6,980 | p50 | 1.47 | 1.55 | 0.954 | 0.794 |
| MS MARCO v1, 8.8M | 6,980 | mean | 2.57 | 3.22 | 0.800 | 0.724 |
| MS MARCO v1, 8.8M | 6,980 | p99 | 12.55 | 21.60 | 0.581 | 0.565 |
| MS MARCO v2, first 50M | 8,184 | p50 | 5.90 | 6.55 | 0.901 | 0.876 |
| MS MARCO v2, first 50M | 8,184 | mean | 11.12 | 14.25 | 0.781 | 0.769 |
| MS MARCO v2, first 50M | 8,184 | p99 | 58.90 | 93.96 | 0.626 | 0.617 |
<!-- END GENERATED: lucene_lanes_latency -->

Below 1, Lucene is faster. On the mean and the p99 it is faster on both collections, in both designs and in every single round. The medians are closer than the means, and the gap is widest at the p99, so ours loses most on its slowest queries. The gap may not carry over to another run: the one-round smoke of MS MARCO v1 that the prediction was written from, on an `AMD EPYC 7763`, had ours ahead on the mean, by 1.13 and 1.10 in the two designs, and the bands set around it missed low. The two runs differ in CPU, in rounds and in commit, so the cause is not separated.

<!-- BEGIN GENERATED: lucene_lanes_builds -->
| Collection | Threads | Anserini s (both builds) | Ours s (both builds) | Anserini / ours, medians |
|---|---:|---:|---:|---:|
| MS MARCO v1, 8.8M | 1 | 178.3 / 186.1 | 203.1 / 202.3 | 0.899 |
| MS MARCO v1, 8.8M | 4 | 82.2 / 83.2 | 82.3 / 83.4 | 0.999 |
| MS MARCO v2, first 50M | 4 | 435.3 / 473.4 | 534.5 / 491.4 | 0.885 |
<!-- END GENERATED: lucene_lanes_builds -->

On 4 threads the builds are level on MS MARCO v1; on one thread, and on 50M passages, Anserini is faster. Its times leave out merging its segments into one, as the prediction fixed: on v2 that took another 116 s, which would put its total above ours, whose build always ends in one file. No claim was written on that total.

Once our file carries Lucene's average document length, rankings (up to ties) and scores agree wherever the two analyzers do: 475 of the 6,980 MS MARCO v1 queries and 408 of the 8,184 v2 queries still differ from Lucene, and every one of them lists a passage or has a term that the two analyzers cut differently. The analyzer has read Lucene's tables since then (item 3 under "Where the gap comes from"); these runs are from before, and query time with the newer one is not measured.

<!-- BEGIN GENERATED: lucene_lanes_claims -->
| Claim, written before the runs | Probability given | Measured | Held |
|---|---:|---:|---|
| MS MARCO v1 (8.8M): Lucene/ours is at least 1.2 for the mean and for the p99, in both designs (the row's target is met) | 0.03 | mean 0.800 / 0.724; p99 0.581 / 0.565 | **no** |
| MS MARCO v2 first 50M: Lucene/ours is at least 1.2 for the mean and for the p99, in both designs | 0.02 | mean 0.781 / 0.769; p99 0.626 / 0.617 | **no** |
| MS MARCO v1: Anserini's 4-thread build time over ours (medians) is at least 1.5 | 0.02 | 0.999 | **no** |
| MS MARCO v1: the mean ratio is between 0.85 and 1.30 in both designs | 0.70 | 0.800 / 0.724 | **no** |
| MS MARCO v1: the p99 ratio is between 0.75 and 1.15 in both designs | 0.70 | 0.581 / 0.565 | **no** |
| v2 50M: the mean ratio is between 0.60 and 1.25 in both designs | 0.65 | 0.781 / 0.769 | yes |
| v2 50M: the p99 ratio is between 0.40 and 1.10 in both designs | 0.65 | 0.626 / 0.617 | yes |
| MS MARCO v1: the 4-thread build ratio is between 0.80 and 1.20 | 0.80 | 0.999 | yes |
| MS MARCO v1: the 1-thread build ratio is between 0.70 and 1.00 | 0.80 | 0.899 | yes |
| v2 50M: the 4-thread build ratio is between 0.90 and 1.50 | 0.60 | 0.885 | **no** |
| in both jobs, the paired and blocks mean ratios are within 0.05 of each other | 0.80 | 0.076 / 0.012 | **no** |
| MS MARCO v1: no query is flagged with Lucene's avgdl in our file and unattributed to a token stream | 0.90 | 0 | yes |
| v2 50M: the same, 0 unexplained | 0.85 | 0 | yes |
| MS MARCO v1: Lucene's avgdl clears at least 70% of the queries flagged as built | 0.80 | 0.859 | yes |
| in both jobs, the input, Lucene's maxDoc and docCount and our index hold the planned number of documents | 0.95 | yes / no | **no** |
| MS MARCO v1 dev MRR@10 (trec_eval tie order) is within 0.00005 of the smoke's: 0.18357 with Lucene's one-byte norms, 0.18420 with exact lengths | 0.95 | 0.18357 / 0.18420 | yes |
<!-- END GENERATED: lucene_lanes_claims -->

Limits: one scored run per collection, both on the same CPU model. One thread, a warm index and the top 10 only; throughput on several threads was not measured against Lucene. Ours reads the raw file on MS MARCO v1 and the packed one on v2, where the raw file would not fit the runner's memory. The `docs` claim missed by one passage: Lucene's count leaves out a passage with no indexed token.

### Hybrid fusion and reranking on BEIR (nDCG@10)

Dense retrieval: `BAAI/bge-small-en-v1.5` (`384`-dimensional) encoded on MPS, served from our HNSW (`M = 16`, `ef_construction = 200`, `ef = 256`, `k = 100`). Fusion: reciprocal rank fusion, `k = 60`, over the BM25 and dense top-100. Convex fusion is implemented and unit-tested but not tuned or reported. Reranker: zero-shot `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top-100 of the list named. Deltas are nDCG@10 points over our BM25. Quality numbers are not exactly repeatable: committed runs of the same dense model and settings differ in the fourth decimal (NFCorpus dense nDCG@10 from 0.3432 to 0.3444). No timing is claimed here.

<!-- BEGIN GENERATED: beir_hybrid -->
| Dataset | BM25 (ours) | Dense | RRF (delta) | BM25 + rerank (delta) | RRF + rerank (delta) |
|---|---:|---:|---:|---:|---:|
| scifact | 0.6777 | 0.7005 | 0.7247 (+4.70) | 0.6870 (+0.94) | 0.6888 (+1.11) |
| nfcorpus | 0.3206 | 0.3433 | 0.3620 (+4.14) | 0.3516 (+3.10) | 0.3526 (+3.20) |
| fiqa | 0.2353 | 0.3881 | 0.3580 (+12.26) | 0.3478 (+11.24) | 0.3696 (+13.43) |
<!-- END GENERATED: beir_hybrid -->

Mean over the three datasets: RRF +7.03, BM25 + rerank +5.09, RRF + rerank +5.91. The +5 target is met by RRF alone on the three-dataset mean, driven by FiQA; on SciFact and NFCorpus RRF alone gives +4.70 and +4.14.

**Negative result.** The zero-shot MS MARCO cross-encoder makes the fused list *worse* on SciFact and NFCorpus: a small reranker trained on web passages transfers to scientific claims and nutrition questions less well than the bi-encoder it reranks. It helps on FiQA. Fine-tuning it in-domain, below, removes the loss on SciFact in one run and does not on NFCorpus.

Script: `uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus fiqa` (needs `uv sync --group bench`) writes `results/beir_hybrid.json`.

**Fine-tuning the reranker in-domain: a second negative result.** The same cross-encoder was fine-tuned per dataset on the BEIR train split: a listwise softmax over one judged positive and `7` hard negatives, sampled at each step from BM25's `21` highest-ranked documents not judged relevant, at `lr = 7e-6`. (Dense-only candidates come after BM25's in the list the negatives are cut from, so with `50` BM25 candidates per query the dense retriever supplies a negative only for a query where fewer than `21` of BM25's candidates are not judged relevant.) Each run is a free Kaggle CPU session with training capped at six hours, so only the SciFact runs finished their two epochs; the steps column says how far the others got. RRF and the zero-shot rerank are recomputed inside each session, so they are close to the table above but not identical: the hardware differs, the HNSW build is not deterministic, and this script scores pairs at `256` tokens where the table above reranks at `512`. The last moves only the zero-shot column, so the zero-shot loss on SciFact quoted below is the `256`-token one and is larger than the table above shows.

<!-- BEGIN GENERATED: reranker_finetune -->
| Recipe | Dataset | Train groups | Steps (epochs done) | RRF | RRF + zero-shot rerank | RRF + fine-tuned rerank (vs RRF) |
|---|---|---:|---:|---:|---:|---:|
| all judged positives | scifact | 919 | 460 (2.00) | 0.7247 | 0.6822 | 0.7251 (+0.04) |
| all judged positives | nfcorpus | 109,907 | 2,258 (0.08) | 0.3642 | 0.3522 | 0.0885 (-27.57) |
| all judged positives | fiqa | 14,166 | 2,502 (0.71) | 0.3581 | 0.3666 | 0.0954 (-26.27) |
| in-pool positives only | scifact | 886 | 444 (2.00) | 0.7247 | 0.6822 | 0.7248 (+0.01) |
| in-pool positives only | nfcorpus | 19,594 | 2,056 (0.42) | 0.3640 | 0.3522 | 0.3358 (-2.82) |
| in-pool positives only | fiqa | 9,113 | 2,491 (1.09) | 0.3597 | 0.3665 | 0.2043 (-15.54) |
<!-- END GENERATED: reranker_finetune -->

With every judged positive as a training target, the fine-tuned model ties RRF on SciFact (0.7251 against 0.7247, where zero-shot loses 4.25 points) and collapses on the other two: 0.0885 on NFCorpus and 0.0954 on FiQA, both below BM25. The cause on NFCorpus is measured in `results/reranker_diagnosis_nfcorpus.json`, on a sample of 400 train queries. A train query there has 42.7 judged positives on average (over all its train queries, not only the sample) and BM25 returns only 25.0% of them in its top `50`, while the negatives are BM25's best-ranked unjudged documents. So 91.3% of positives score below the mean BM25 score of their own hard negatives, and the model learns that the closer lexical match is the wrong answer: on BM25's top `100` for a sample of test queries, its scores correlate negatively with BM25's (mean Spearman -0.16, against +0.37 for the zero-shot model).

Training only on positives the first stage returns (`--positives-in-pool`) undoes most of the collapse on NFCorpus, to 0.3358, but that is still 2.82 points under RRF and 1.64 under zero-shot. On FiQA it reaches 0.2043, which is 15.54 points under RRF after a full epoch. FiQA's collapse is not diagnosed, and the NFCorpus explanation does not carry over: a FiQA train query has only a few judged positives, the first stage returns most of them, and the in-pool model still ends far under RRF. On SciFact the in-pool model ties RRF too, 0.7248 against 0.7247: it recovers the 4.25 points the zero-shot model loses there but gains nothing over fusion. So no fine-tuned reranker is adopted and the hybrid results above stand. This does not show that in-domain fine-tuning cannot work; four of the six runs stopped at the time cap. Two explanations fit and neither is tested. In both recipes every negative is one of BM25's top matches, which by itself teaches that the lexical match is the wrong answer, and on FiQA the dense retriever is much the stronger first stage (table above). And BEIR judges few documents per query, so some of those negatives may be relevant. A recipe that samples negatives from deeper ranks of both retrievers and drops the ones the zero-shot model scores above the positive has not been run. Each configuration ran once, so there is no seed-to-seed spread, and neither SciFact tie is a measured gain.

Script: `uv run python -m search_engine.bench.finetune_reranker <dataset> [--positives-in-pool]` through `scripts/kaggle-answer-eval.sh`; diagnosis: `uv run python -m search_engine.bench.reranker_diagnose`.

**Adding SPLADE as a third list does not beat dense on these six datasets.** The third retriever is the learned-sparse model from the training-length ablation (the arm trained on 256-token documents), encoded locally and reading queries at 64 tokens; its scores match the Kaggle run within 0.0011 nDCG@10 on every dataset. The prediction, committed before the run in `results/hybrid_phase_a_prediction.json`, was that SPLADE would be the best single retriever and that fusing all three would beat it with an interval above zero. SPLADE is not the best single retriever; dense is, on the six-dataset mean. Three-way RRF ties dense: +0.23 points (paired bootstrap 95% interval -0.63 to +1.12), inside the predicted range but with an interval that does not exclude zero. The tie is a split: fusion helps on SciFact, NFCorpus and TREC-COVID and hurts on ArguAna, SciDocs and FiQA. The largest loss is on ArguAna, where each query is a whole argument and 1,401 of its 1,406 queries are longer than the 64-token limit (median 219 tokens). Without ArguAna the mean difference is +1.25 points (a point estimate; no interval was computed for it), so this run does not show what SPLADE adds as a third list with full-length queries.

<!-- BEGIN GENERATED: hybrid_phase_a -->
| Dataset | BM25 (ours) | SPLADE | Dense | RRF(BM25, dense) | RRF(BM25, SPLADE, dense) (vs dense) | That + rerank (vs RRF of three) |
|---|---:|---:|---:|---:|---:|---:|
| scifact | 0.6777 | 0.6412 | 0.7005 | 0.7247 | 0.7297 (+2.92) | 0.6864 (-4.32) |
| nfcorpus | 0.3206 | 0.3231 | 0.3443 | 0.3641 | 0.3611 (+1.69) | 0.3514 (-0.97) |
| arguana | 0.4032 | 0.4489 | 0.6049 | 0.5422 | 0.5560 (-4.89) | 0.4107 (-14.54) |
| scidocs | 0.1498 | 0.1520 | 0.2035 | 0.1924 | 0.1902 (-1.34) | 0.1677 (-2.25) |
| fiqa | 0.2353 | 0.2939 | 0.3896 | 0.3592 | 0.3713 (-1.83) | 0.3679 (-0.34) |
| trec-covid | 0.5946 | 0.7266 | 0.7465 | 0.7999 | 0.7948 (+4.84) | 0.7436 (-5.13) |
<!-- END GENERATED: hybrid_phase_a -->

Reranking the three-way list with the same zero-shot cross-encoder lowers it on all six datasets, clearly on four (the intervals on NFCorpus and FiQA include zero): by 4.59 points on the mean (interval -5.63 to -3.59) and by 14.54 on ArguAna. So the demo gets no reranker. Rerank latency is stored as percentiles per dataset but not claimed. The p50 missed the predicted 60 ms by 12x to 27x on every dataset, low-load ones included, so a per-query MiniLM-L6 pass over 100 pairs on MPS may simply be that slow; the p99 reached 36 s under memory pressure (swap up to 14 GB). The datasets ran in separate sessions on a shared machine, two of them on battery power, so latency needs a quiet rerun before any claim. Scoring and decision: `results/hybrid_phase_a_outcome.json`. Script: `uv run python -m search_engine.bench.beir_hybrid scifact nfcorpus arguana scidocs fiqa trec-covid --splade data/models/abl-d256 --out hybrid_phase_a`.

### Learned sparse retrieval (SPLADE): target met on the 13-dataset mean

The target is a SPLADE model fine-tuned here from coCondenser, on Kaggle's free T4, that beats our BM25 by 4 nDCG@10 points on average over 13 BEIR datasets. Evaluation goes through our own index: the model's document vectors become postings with integer weights and its query vectors are scored against them (`bench/beir_splade.py`), keeping the top 256 terms per document.

**The target is met on the mean over all 13 datasets, with an interval that reaches below it.** The model is coCondenser (`Luyu/co-condenser-marco`) fine-tuned by MarginMSE distillation for 22,100 steps at batch 32 on 256-token documents, 5.77 hours of training in one Kaggle session (`results/splade_train_v4.json`). The prediction, committed before any kernel ran (`results/splade13_prediction.json` and its addendum), chose between this run and the short 256-token run below by their mean over the six small datasets (+4.37 against +3.38) and held the seven large ones out of that choice. Over all 13 the chosen model beats our BM25 by +4.11 nDCG@10 points (paired bootstrap 95% interval +3.33 to +4.86), which meets the target by the prediction's rule, a mean of at least 4.0. The interval covers query sampling only, for one training run, and its lower end is under 4.0. The seven held-out datasets average +3.90. NQ contributes much of the mean at +20.04; without it the other twelve average +2.79. Touché-2020 loses 19.04 points, and the intervals on SciFact, NFCorpus and SciDocs include zero. The prediction expected a mean of +3.1 and missed 2 of its 17 claims: the target itself, which it expected to miss, and FEVER, at +3.32 against a predicted +4 or more (`results/splade13_outcome.json`). That count reads the v4 model's sha256 from `results/splade_v4_model.json`, added after the prediction because the training run's results name no hash; the scorer as frozen with the prediction finds no hash to compare and misses a third claim, that the large datasets were encoded by the chosen model, which gives 14 of 17. Each large-dataset session logged that same hash for the model it used, and the change was pushed before any of them ran, so the 15 stands.

<!-- BEGIN GENERATED: splade13 -->
| Dataset | Queries | BM25 (ours) | SPLADE (ours) | Delta, points (95% interval) |
|---|---:|---:|---:|---:|
| scifact | 300 | 0.6777 | 0.6562 | -2.15 (-5.41 to +1.06) |
| nfcorpus | 323 | 0.3207 | 0.3358 | +1.51 (-0.05 to +3.11) |
| arguana | 1,406 | 0.4033 | 0.4692 | +6.60 (+4.47 to +8.72) |
| scidocs | 1,000 | 0.1499 | 0.1548 | +0.50 (-0.27 to +1.28) |
| fiqa | 648 | 0.2354 | 0.3194 | +8.41 (+6.35 to +10.49) |
| trec-covid | 50 | 0.5946 | 0.7081 | +11.35 (+4.95 to +17.48) |
| quora | 10,000 | 0.7889 | 0.8401 | +5.12 (+4.57 to +5.67) |
| touche2020 | 49 | 0.4365 | 0.2460 | -19.04 (-24.61 to -13.66) |
| nq | 3,452 | 0.3065 | 0.5067 | +20.03 (+18.80 to +21.31) |
| dbpedia-entity | 400 | 0.3180 | 0.4303 | +11.23 (+8.94 to +13.49) |
| hotpotqa | 7,405 | 0.6333 | 0.6553 | +2.20 (+1.66 to +2.75) |
| fever | 6,666 | 0.6484 | 0.6815 | +3.32 (+2.43 to +4.20) |
| climate-fever | 1,535 | 0.1613 | 0.2050 | +4.37 (+3.29 to +5.44) |
| **mean of 13** | | | | **+4.11** (+3.33 to +4.86) |
<!-- END GENERATED: splade13 -->

The seven large corpora, from 382,545 to 5,416,593 documents, do not fit in a free GPU session as one index, so `bench/splade_slices.py` encodes each in slices of 200,000 documents on two T4s and keeps every slice's top 101 per query. Merged, that is one index's top 100 up to the order of equal scores; on Quora, checked against one index, 0 of 10,000 queries differ. FEVER and Climate-FEVER share all but 89 of their documents, so their union of 5,416,625 documents was encoded once and each query set scored over its own corpus only. The large datasets took three Kaggle sessions; the second stopped after HotpotQA because the scorer then refused to share an encode between corpora that differ, which led to the union. Every session, failed ones included, and the GPU hours are listed in the outcome's `runs`.

The runs that led here:

Pipeline check: naver's published `splade-cocondenser-ensembledistil`, run through this code on a CPU kernel, scores 0.7024 nDCG@10 on SciFact, 0.3482 on NFCorpus and 0.4853 on ArguAna, which is 2.48, 2.76 and 8.21 points above our BM25 (`results/beir_splade_reference.json`). ArguAna's queries are whole arguments, and the evaluation keeps only their first 64 tokens (`--q-len` changes it).

**Negative result.** Our first full run, DistilBERT trained for 50,000 steps of batch 32 by MarginMSE distillation (MS MARCO query and passage triples with a cross-encoder ensemble's score margins, from `sentence-transformers/msmarco` at a pinned commit) in 6.8 hours on the T4, beats BM25 by only 0.83 points on average over six datasets: +7.26 on FiQA and +3.52 on ArguAna, but -4.49 on SciFact, -0.82 on TREC-COVID, -0.55 on SciDocs and +0.05 on NFCorpus (`results/beir_splade_v2.json`, training log in `results/splade_train_v2.json`). It is behind the published checkpoint on every dataset both were run on. Its document vectors fill the 256-term cap on almost every document, while the reference keeps 190 terms per SciFact document without reaching it. In the last logged training batch a passage had 1,703 nonzero terms on average and a query 61, and in evaluation a SciFact query had 516 terms and an ArguAna query 1,624. Our hypothesis is that the sparsity penalty is too weak for the cap to be harmless. The v2 and v3 files were written before results recorded the commit they ran at.

**Query length.** v2 was trained on queries cut to 32 tokens and evaluated on queries cut to 64. The same checkpoint scored both ways on a CPU kernel (`results/beir_splade_v2_qlen.json`, which records the checkpoint's sha256) gives SciFact 0.6383 with 32-token queries and 0.6328 with 64-token ones, 0.56 points apart, and NFCorpus 0.3223 both ways, since its queries fit in 32 tokens. The 64-token SciFact score is the committed v2 value, while NFCorpus differs from the committed GPU half-precision run by 0.12 points, which gives a rough noise floor for the 0.56. On SciFact and NFCorpus, matching the lengths helps long queries a little and does not explain the gap; ArguAna, whose queries are longest, was not scored at 32.

**Second run, also short of the target.** v3 changed four things at once, so it cannot say which one helped: the starting checkpoint became coCondenser (`Luyu/co-condenser-marco`, BERT-base, pre-trained on MS MARCO), both sparsity weights became 0.001, training documents were cut to 128 tokens instead of 256 (the kernel falls back to the shorter length when the longer one runs out of GPU memory, as it did for the larger model; evaluation still reads 256), and it ran 43,000 steps at batch 32 instead of 50,000, a count set by a timing probe to fit the session, in 6.8 hours. It beats BM25 by 1.97 points on the same six datasets, up from 0.83: +6.97 on FiQA, +6.08 on TREC-COVID, +5.77 on ArguAna and +0.84 on NFCorpus, but -4.06 on SciFact and -3.76 on SciDocs (`results/beir_splade_v3.json`, training log in `results/splade_train_v3.json`). Documents are still dense: 1,205 nonzero terms per passage in the last logged batch, a count taken at the 128-token training length and so not comparable with v2's, and 2,361 terms per SciFact document in evaluation with the cap off. Turning the cap off does not rescue it: over the four smaller datasets the mean falls to -3.08 from -0.30 with the cap, mostly from ArguAna at -8.34, though NFCorpus and SciDocs improve (`results/beir_splade_v3_nocap.json`). Next are one-hour runs on SciFact and NFCorpus that each change one thing, with the base, the step count and a 128-token training length held fixed, starting with a much larger document sparsity weight.

**Training length matters.** Two short runs differ only in the training document length: the v3 recipe for 3,300 steps, with training documents truncated at 128 tokens in one and 256 in the other. Evaluation reads 256-token documents in both. Over the same six datasets, training at 256 wins by +1.15 points on the mean (paired bootstrap 95% interval +0.36 to +1.93), the largest gain on ArguAna (+3.05; `results/splade_abl_dlen.json`). The interval covers query sampling only: each arm is a single training run, so seed-to-seed variance is not in it. The prediction committed before the runs expected no effect, and it missed (`results/splade_abl_dlen_outcome.json`). The decision rule written with that prediction asks for an interval above zero and a mean of at least +1.0, which +1.15 only just clears; by that rule the next long run trains at 256. The short 256-token run alone beats BM25 by 3.38 points, more than v3 did after 43,000 steps on 128-token documents. That comparison changes the step count and the training length together, and the warm-up lengths scale with the steps, so it says nothing about steps on their own. Together they took 2.77 of the week's 3 search GPU-hours, by the kernel wall times in the Kaggle logs, which are not committed.

**Reading 512 tokens instead of 256 at evaluation does not help.** The same v3 checkpoint, no training, reads each document at 256 and at 512 tokens, with queries at 64 tokens, 256 terms kept per document and float32 on Kaggle CPU kernels for both. On SciFact and NFCorpus alone, 512 looked better: +1.13 points (interval +0.16 to +2.11; `results/splade_v3_evallen.json`). Over all six datasets the mean change is -0.31 points (paired bootstrap 95% interval -0.90 to +0.26; `results/splade_v3_evallen6.json`): ArguAna gains 1.06, while FiQA loses 1.43 and TREC-COVID 3.61. The prediction, committed in `798217b` (the commit whose kernels then encoded the four new datasets), expected a gain with an interval above zero, and it missed (`results/splade_v3_evallen6_outcome.json`). By its rule evaluation stays at 256 tokens, which reverses the decision taken on the first two datasets. Both lengths give the same number of postings on every dataset, which we read as a document past 256 tokens already filling the 256-term cap; the 512 read can still pick different terms. Encoding at 512 took 1.14 to 1.49 times as long on the four new datasets, whose kernels sort documents by length before batching, and about twice as long on SciFact and NFCorpus, whose older kernels do not; the ratios come from different Kaggle kernels. The collected files' top-level `commit` is the checkout that collected them, not the one that encoded them; the outcome file lists which commit encoded each dataset. At 256 tokens this float32 CPU run beats BM25 by 1.90 points (interval +0.53 to +3.20; `results/splade_v3_cpu256_vs_bm25.json`), close to the 1.97 of the float16 T4 run. BM25 indexes every document in full while SPLADE reads only its first 256 or 512 tokens, so on long documents the two do not see the same text.

### Reranking SPLADE's top 100 with our own cross-encoder: +7 not met

The target is 7 nDCG@10 points over our BM25 on the mean over 13 BEIR datasets, from the SPLADE model above plus a cross-encoder fine-tuned on MS MARCO.

**The target is missed: the mean is +5.93 points (paired bootstrap 95% interval +5.09 to +6.75).** The whole interval is under 7.0, so query sampling alone does not explain the miss; it covers one training run and says nothing about another. The reranker is MiniLM-L12 (`microsoft/MiniLM-L12-H384-uncased`) trained by MarginMSE for 25,000 steps of 32 MS MARCO triples, 1.7 hours on one free Kaggle T4. It re-sorts each query's SPLADE top 100, and its order alone is scored (`bench/rerank13.py`, `results/rerank13_outcome.json`).

<!-- BEGIN GENERATED: rerank13 -->
| Dataset | Queries | BM25 (ours) | Reranked (ours) | SPLADE's own order, points over BM25 | Reranked, points over BM25 (95% interval) |
|---|---:|---:|---:|---:|---:|
| scifact | 300 | 0.6777 | 0.6912 | -2.15 | +1.36 (-1.91 to +4.65) |
| nfcorpus | 323 | 0.3207 | 0.3450 | +1.54 | +2.43 (+0.92 to +4.03) |
| arguana | 1,406 | 0.4033 | 0.2888 | +6.64 | -11.44 (-13.90 to -8.98) |
| scidocs | 1,000 | 0.1499 | 0.1655 | +0.50 | +1.57 (+0.79 to +2.33) |
| fiqa | 648 | 0.2354 | 0.3710 | +8.39 | +13.57 (+11.48 to +15.69) |
| trec-covid | 50 | 0.5946 | 0.7329 | +11.37 | +13.83 (+6.58 to +20.46) |
| quora | 10,000 | 0.7889 | 0.8253 | +5.12 | +3.65 (+3.13 to +4.18) |
| touche2020 | 49 | 0.4365 | 0.2721 | -19.04 | -16.43 (-22.31 to -10.63) |
| nq | 3,452 | 0.3065 | 0.5729 | +20.03 | +26.65 (+25.44 to +27.85) |
| dbpedia-entity | 400 | 0.3180 | 0.4539 | +11.23 | +13.59 (+11.48 to +15.76) |
| hotpotqa | 7,405 | 0.6333 | 0.7035 | +2.20 | +7.03 (+6.44 to +7.62) |
| fever | 6,666 | 0.6484 | 0.7860 | +3.32 | +13.77 (+12.87 to +14.63) |
| climate-fever | 1,535 | 0.1613 | 0.2363 | +4.37 | +7.50 (+6.38 to +8.63) |
| **mean of 13** | | | | +4.12 | **+5.93** (+5.09 to +6.75) |
<!-- END GENERATED: rerank13 -->

Against SPLADE's own order of the same lists, the reranker adds +1.80 points on the mean and improves 11 of the 13 datasets. It lowers Quora by 1.5 points and ArguAna by 18.1. ArguAna alone takes 1.4 points off the mean, more than the 1.1 the target was missed by. Skipping the reranker on the datasets it hurts, now that the scores are known, would be tuning on the test sets. Against BM25, 11 of the 13 datasets are ahead, though SciFact's interval includes zero; ArguAna and Touché-2020 are below it.

The prediction, pushed before any scored session ran (`results/rerank13_prediction.json`), expected a mean of +6.42 and gave the target a 0.3 chance. 16 of its 17 claims held; the target is the one that missed. By its decision rule the row stays open: the next run is a larger cross-encoder on the same recipe and data, under its own prediction, and no fusion of the two lists is tuned on these test sets. SPLADE's order here repeats the SPLADE table above within 0.0005 nDCG@10 on every dataset, so a last digit can differ. Both tables use BM25 scores from before the analyzer correction of 2026-12-31, which moves BM25 by at most 0.02 points on any of these datasets.

### HNSW recall and throughput

Vectors: 100,000 arXiv CS abstracts (`title. abstract`) embedded with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, cosine), 1,000 held-out abstracts as queries. Ground truth is exact search over the same float32 vectors. Both indexes use `M = 16`, `ef_construction = 200`. QPS is the median of 5 batch runs over the 1,000 queries on the full thread pool after a 200-query warm-up; latency is per query on one thread. Build time and peak RSS are measured in fresh subprocesses. hnswlib is the reference for build time and memory; it is not in the serving path.

Both tables were taken with every other session on the machine paused (`bg_work: false`). An earlier 100k run that overlapped another project's benchmark was replaced by this one: recall moved only in the third decimal (the earlier file is in git history), and build time fell by an order of magnitude for both libraries.

**100,000 vectors**

<!-- BEGIN GENERATED: hnsw_100000 -->
| Library | ef | recall@10 | QPS, all cores (median, min-max of 5) | p50 / p99 ms, 1 thread |
|---|---:|---:|---:|---:|
| ours | 10 | 0.8783 | 72,036 (16,787-111,171) | 0.050 / 0.086 |
| ours | 20 | 0.9530 | 68,700 (65,992-71,036) | 0.076 / 0.115 |
| ours | 40 | 0.9851 | 43,960 (43,151-44,400) | 0.118 / 0.165 |
| ours | 80 | 0.9973 | 24,870 (23,271-25,900) | 0.199 / 0.276 |
| ours | 160 | 0.9993 | 15,129 (15,053-15,229) | 0.338 / 0.477 |
| ours | 320 | 0.9996 | 8,815 (7,155-8,835) | 0.588 / 0.929 |
| hnswlib | 10 | 0.8716 | 84,225 (80,859-84,690) | 0.061 / 0.098 |
| hnswlib | 20 | 0.9438 | 55,538 (53,419-55,940) | 0.092 / 0.139 |
| hnswlib | 40 | 0.9794 | 34,197 (34,086-34,468) | 0.150 / 0.208 |
| hnswlib | 80 | 0.9952 | 20,098 (20,016-20,228) | 0.255 / 0.351 |
| hnswlib | 160 | 0.9987 | 11,501 (10,548-11,770) | 0.444 / 0.664 |
| hnswlib | 320 | 0.9994 | 6,707 (6,140-6,794) | 0.743 / 1.085 |

| Library | Build s (fresh process) | Peak RSS |
|---|---:|---:|
| ours | 7.2 | 0.37 GiB |
| hnswlib | 10.1 | 0.35 GiB |
<!-- END GENERATED: hnsw_100000 -->

**1,000,000 vectors** (the first million arXiv CS abstracts, same model and parameters, 1,000 held-out queries)

<!-- BEGIN GENERATED: hnsw_1000000 -->
| Library | ef | recall@10 | QPS, all cores (median, min-max of 5) | p50 / p99 ms, 1 thread |
|---|---:|---:|---:|---:|
| ours | 10 | 0.8205 | 72,160 (69,891-73,175) | 0.068 / 0.119 |
| ours | 20 | 0.9116 | 48,456 (47,054-48,672) | 0.103 / 0.176 |
| ours | 40 | 0.9661 | 29,360 (26,771-29,779) | 0.167 / 0.248 |
| ours | 80 | 0.9870 | 17,386 (16,665-17,467) | 0.287 / 0.404 |
| ours | 160 | 0.9966 | 9,895 (9,782-9,937) | 0.509 / 0.714 |
| hnswlib | 10 | 0.8172 | 57,420 (57,275-57,869) | 0.087 / 0.149 |
| hnswlib | 20 | 0.9088 | 39,322 (39,222-39,382) | 0.122 / 0.196 |
| hnswlib | 40 | 0.9626 | 24,636 (23,641-24,779) | 0.197 / 0.302 |
| hnswlib | 80 | 0.9867 | 14,611 (13,938-14,648) | 0.330 / 0.448 |
| hnswlib | 160 | 0.9955 | 8,358 (8,160-8,398) | 0.575 / 0.787 |

| Library | Build s (fresh process) | Peak RSS |
|---|---:|---:|
| ours | 126.7 | 2.25 GiB |
| hnswlib | 147.1 | 3.17 GiB |
<!-- END GENERATED: hnsw_1000000 -->

Reading: at `ef = 40` our index reaches recall@10 of 0.985 at 43,960 QPS on 100k vectors, and 0.9661 at 29,360 QPS with a one-thread p99 of 0.248 ms on 1M vectors (on AC power, from a start load of 2.3, with the code that has the self-link fix below). **The quarter's target (recall 0.95 on 1M vectors at 5k QPS, p99 under 20 ms) is met in two separate measurements, not one:** the QPS comes from an all-cores batch run and the p99 from a one-thread run with no other load; p99 under that query rate was not measured. Recall per `ef` differs from hnswlib's by at most 0.0092 at 100k and 0.0035 at 1M, as expected for the same algorithm and neighbour-selection heuristic. At 1M ours builds in 127 s against hnswlib's 147 s, with a lower peak RSS. The hnswlib throughput and p99 numbers are not a fair picture of hnswlib: its macOS arm64 build has no NEON distance kernels. The x86 run below measures that.

**The first x86 run, with the code before the kernels below: hnswlib faster at every `ef`.** In one GitHub Actions job (`AMD EPYC 9V74`, 4 vCPUs, AVX-512), on the same 100,000 papers re-embedded on the runner's CPU (the id list is checked against the local one), hnswlib built from source with `-march=native` beats ours on queries/s at near-equal recall. At `ef = 40` ours reaches 0.76x hnswlib's queries/s when built with `-C target-cpu=native`, in a single round (16,904 against 21,960, recall@10 0.9849 against 0.9811) and 0.67-0.68x with the default build, over two rounds. faiss's `IndexHNSWFlat` runs at 0.96x to 1.14x hnswlib across the three rounds. The predictions written before the run (`results/hnsw_x86_prediction.json`) were 0.75x and 0.85x, and both measurements fall inside the predicted ranges. The faiss prediction missed: it was 0.7x hnswlib, and faiss was faster than that in every round. The likely cause is the distance kernel. Ours is a portable loop the compiler vectorises without fused multiply-adds, while hnswlib uses hand-written AVX-512 code. So the Mac lead is most likely hnswlib's missing NEON kernels rather than a faster graph, though that cause was not measured on the Mac. Runner timings are relative only (`results/hnsw_x86_100000_r1.json`, `_r2`, `_native`; workflow `.github/workflows/hnsw-x86.yml`). Peak RSS for both includes the input array held by the benchmark process; at 100k ours also holds a second copy of the vectors during build, which is the first thing to remove.

**At equal recall, one thread per query: ahead on two of three x86 CPU models, behind on the third.** The code since adds AVX2 and AVX-512 distance kernels picked at run time, a prefetch of the next candidate's links, and an option to move the vectors onto huge pages (`relocate`). Four GitHub Actions jobs at one pinned commit (`fccaa2c`, `scripts/hnsw-x86-eq-job.sh`) re-embedded the same 100,000 papers on the runner and timed `best-pf8-hp` (huge pages and a deeper prefetch) against hnswlib `0.8.0` built from source with `-march=native`: one thread per query, each query timed ours, hnswlib, hnswlib, ours in one process, the queries/s ratio taken at matched recall and averaged geometrically over `ef` 14 to 113, then the median of each CPU model's jobs. Ours ran at 1.130x hnswlib's queries/s on `AMD EPYC 9V74`, 1.009x on `Xeon Platinum 8573C` and 0.931x on `Xeon 6975P-C` (two jobs). The prediction, frozen before any scored job (`results/hnsw_x86_eq_prediction.json`), was at or above hnswlib on every model drawn, at odds of 0.21, and it missed on the `Xeon 6975P-C`: 6 of 8 claims held (`results/hnsw_x86_eq_outcome.json`). Huge pages were faster than the same code without them in every job, 1.008x in the job where they gained least and 1.060x in the job where they gained most, and recall matched within the prediction's slack in every job. The jobs ran before the kernels' hardening in PR 147 (brute force back on the portable kernel, the kernel passed explicitly to every distance call, `relocate` falling back instead of failing, and the equivalence tests); the distance kernels' arithmetic is the same, and every timed number here comes from that pinned commit.

**Reachability.** A parallel build can leave a node that no search can reach: every node that linked to it pruned it later. The build now ends with a repair pass that links each such node from its nearest reachable node, and loading an older index runs the same pass. In the 1M graph above, rebuilt with the code before the fix on a Kaggle CPU kernel, 7 of the 1,000,000 nodes were unreachable; loading it with the fixed code linked all 7 in 1.06 s, and recall@10 on the 1,000 queries was the same before and after at every `ef` from 10 (0.8257) to 160 (0.9961) (`results/hnsw_reachability_1000000.json`, `bench/hnsw_reachability.py`). A fresh build with the fixed code found and linked 20. A test builds 20 indexes in parallel and asserts that none has an unreachable node. Throughput on that shared four-core runner is not a claim: at `ef` = 20 the first round after the repair (10,182 queries per second) sits with the two rounds before it (10,435 and 10,262), and the second (7,257) is about 3,000 below all three, which one run cannot attribute to the repair or to the shared runner.

**Self-links.** A second race in the parallel insert let a node reach itself at distance 0 through another thread's back-link, select only itself as a neighbour and become a dead end that returns one result. Insert now drops the node from its own candidates, and build and load strip any self-link; a test runs 30 parallel builds and asserts no self-link and a full result list for every query. To see how often it struck at scale, a second Kaggle CPU kernel rebuilt the 1M graph with the code before this fix and loaded it with the fix: it removed 0 self-links (`results/hnsw_selflinks_1000000.json`). That is one 1M build on 4 cores, so it gives no rate, only that the race did not strike there. With nothing to remove, the graphs differ only by build-to-build variation: recall@10 at `ef` = 40 was 0.9680 for that graph and 0.9659 and 0.9645 for two fresh builds with the fix. The Mac headline above, 0.9661 from a rebuild with the fix, sits within those three; the earlier Mac build, made with the code before the fix and timed at a start load of 5.3, measured 0.9645 (`results/hnsw_1000000_2026-12-03.json`). The new Mac graph is saved with its sha256, so its self-link count can be checked; two Mac builds are still too few to give a build-to-build spread. A third Kaggle CPU kernel looked for the low-recall builds directly (`results/hnsw_lowrecall.json`, raw logs beside it). It built the same 3,000 vectors in parallel over and over, with 16 threads on 4 cores, so that only the thread interleaving varied, and counted builds in which fewer than 2,950 points found themselves at `ef` = 64. With the code before the fix, 1 of 65 L2 builds did, at 2,738 of 3,000, and the run stopped there: 259 of its 262 misses ended their descent at node 136, which linked to itself and had 2 entries in its layer-0 list, and raising `ef` to 1,024 rescued only 3 of them. With the fix, 0 of 1,500 builds per metric did; the lowest were 2,952 (L2) and 2,976 (cosine). The pre-fix side is a single event, so it shows the mechanism but bounds the rate only loosely: between 0.04% and 5.6% per L2 build (exact 95% interval for a run that stops at its first bad build), against below 0.25% with the fix. The two intervals overlap; assuming one common rate, a first bad build within 65 builds and none in 1,500 has probability at most 1.6%.

### HNSW against hnswlib and FAISS on DEEP, up to 10 million vectors

DEEP is the 96-dimensional set from the big-ann-benchmarks suite; these runs use the first 1, 2, 5 and 10 million base vectors and the 10,000 public queries. Every library builds with `M = 16` and `ef_construction = 200` and searches with all 4 threads of a free Kaggle CPU session (`Intel Xeon @ 2.20GHz`, AVX2). Ground truth is exact L2 by brute force in each kernel; at 10 million it agrees with the big-ann-benchmarks ground truth at recall@10 0.9996. The 1, 2 and 5 million rows ran in one shared session, the three libraries one after another; at 10 million each library had its own session on the same machine type, so those timings compare across sessions. The kernels ran at `70fafca`, this branch before its rebase onto main (the patch is unchanged).

<!-- BEGIN GENERATED: deep_ann -->
| Vectors | Library | Kaggle session | Build s (vs hnswlib) | Peak RSS GiB (vs hnswlib) | ef 40: recall@10, q/s | ef 160: recall@10, q/s (vs hnswlib) |
|---:|---|---|---:|---:|---:|---:|
| 1,000,000 | ours | shared | 324 (1.54x) | 1.11 (1.10x) | 0.926, 11,856 | 0.991, 3,961 (0.66x) |
| 1,000,000 | hnswlib | shared | 211 (1.00x) | 1.01 (1.00x) | 0.913, 19,019 | 0.989, 6,044 (1.00x) |
| 1,000,000 | faiss | shared | 252 (1.20x) | 0.93 (0.93x) | 0.922, 17,303 | 0.990, 5,431 (0.90x) |
| 2,000,000 | ours | shared | 802 (1.63x) | 2.18 (1.10x) | 0.909, 9,223 | 0.987, 3,051 (0.62x) |
| 2,000,000 | hnswlib | shared | 493 (1.00x) | 1.97 (1.00x) | 0.898, 15,485 | 0.984, 4,901 (1.00x) |
| 2,000,000 | faiss | shared | 599 (1.22x) | 1.79 (0.91x) | 0.904, 13,726 | 0.985, 4,580 (0.93x) |
| 5,000,000 | ours | shared | 2,614 (1.82x) | 5.38 (1.11x) | 0.889, 7,960 | 0.981, 2,709 (0.61x) |
| 5,000,000 | hnswlib | shared | 1,435 (1.00x) | 4.84 (1.00x) | 0.872, 13,821 | 0.975, 4,445 (1.00x) |
| 5,000,000 | faiss | shared | 1,734 (1.21x) | 4.40 (0.91x) | 0.879, 11,478 | 0.977, 3,921 (0.88x) |
| 10,000,000 | ours | own | 6,182 (2.02x) | 10.72 (1.11x) | 0.869, 7,008 | 0.975, 2,486 (0.57x) |
| 10,000,000 | hnswlib | own | 3,065 (1.00x) | 9.65 (1.00x) | 0.851, 13,653 | 0.968, 4,354 (1.00x) |
| 10,000,000 | faiss | own | 4,938 (1.61x) | 8.69 (0.90x) | 0.858, 7,378 | 0.969, 2,335 (0.54x) |
<!-- END GENERATED: deep_ann -->

**Memory is within 1.5x of hnswlib; build time is not.** Our peak RSS is 1.10x to 1.11x hnswlib's at every size, but our build takes 1.54x as long at 1 million vectors, 1.82x at 5 million and 2.02x at 10 million. At every `ef` swept ours returns higher recall than hnswlib at 0.38x to 0.75x of its queries/s, closest at the largest `ef`; the same direction as the x86 arXiv result above. Recall@10 reaches 0.97 at 10 million from `ef = 160` (0.974). The 100 million point is not measured: it needs about 52 GB of RAM (see `DESIGN.md`). Scripts: `scripts/kaggle-deep10m.sh` and `search_engine.bench.deep`.

### HNSW vector storage: float16 and int8

The demo's dense index over 1,999,486 documents held its vectors as float32: 3.07 GB of the 3.34 GB file. File format version 3 stores them as float16 or int8 instead, chosen at save time (`Hnsw.save(path, storage="f16")`); int8 uses one symmetric scale for the whole index (`max |x| / 127`), since the rows are unit length. The graph is the float32 graph, unchanged, and the query stays float32: each stored row is converted inside the distance kernel. Recall@10 is against exact float32 search over the index's own vectors, for the 1,000 seeded indexed-row queries of the build record (`results/hnsw_storage_demo.json`); the exact-search column searches each storage's own stored vectors without the graph, so it is the most that storage allows. The BEIR columns are the dense retriever alone (`bge-small-en-v1.5`, `ef = 256`): one float32 graph per dataset, saved in each storage, with the share of each query's top 10 that float32 also returns in brackets (`results/beir_dense_storage.json`). The prediction was committed before any of this code (`results/hnsw_quant_prediction.json`); how it scored is at the end of this section (`results/hnsw_quant_outcome.json`).

<!-- BEGIN GENERATED: hnsw_storage -->
| Storage | File GB | recall@10 at ef 64 / 128 / 256 | recall@10, exact search | scifact nDCG@10 (top-10 overlap) | nfcorpus nDCG@10 (top-10 overlap) | fiqa nDCG@10 (top-10 overlap) |
|---|---:|---:|---:|---:|---:|---:|
| f32 | 3.34 | 0.9950 / 0.9980 / 0.9993 | 1.0000 | 0.7005 (1.000) | 0.3444 (1.000) | 0.3896 (1.000) |
| f16 | 1.81 | 0.9934 / 0.9962 / 0.9975 | 0.9982 | 0.7005 (0.999) | 0.3440 (0.998) | 0.3896 (0.999) |
| i8 | 1.04 | 0.9501 / 0.9523 / 0.9530 | 0.9533 | 0.7000 (0.973) | 0.3430 (0.968) | 0.3892 (0.949) |
<!-- END GENERATED: hnsw_storage -->

**float16 cuts the file to 0.55 of float32's at almost no quality cost** (the vectors halve; the graph does not shrink). Recall@10 drops by 0.0016 to 0.0018 at each `ef` (the prediction allowed 0.002), and nDCG@10 by at most 0.04 points on the three BEIR sets.

**int8 cuts it to 0.32 of float32's and costs recall, more than predicted.** Recall@10 at `ef = 128` is 0.9523 against float32's 0.9980, below the predicted range of 0.96 to 0.995, and it stays between 0.950 and 0.953 as `ef` rises. The rounding of the stored vectors caps it, not the graph search: exact search over the int8 vectors reaches only 0.9533. On BEIR the cost is smaller, at most 0.14 points of nDCG@10, but the top-10 overlap with float32 falls to between 0.949 and 0.973, so int8 changes which documents are shown more often than it changes the score. A scale per dimension instead of one for the whole index might recover recall; it is not tried here.

**Speed: int8 is faster, float16 is slower, and in this window (one run each), with one server, every storage meets the demo's p99 target.** Measured on AC power except two windows on battery (int8 interleaved and float16 with WILLNEED, as the files record), each timed window under the bench lock, with the public demo stopped so that one server held the index. The first table is one thread on the 1,000,000 arXiv vectors, every query searched once before timing, then three rounds, each in the same order (f32, f16, i8), so a storage's position in the round is not separated from the storage; each pass takes well under a second (`bench/hnsw_storage_speed.py`, `results/hnsw_storage_speed_1m.json`). The second is the demo API on the demo's index: client p50 / p99 in ms, with the run's swap-ins in brackets (`bench/load.py`, `results/demo_quant_*.json`). The server's `/health` does not report which index it holds, so each file's `server` block records it from the run's launch record: the index file's sha256 and the storage its header names, and whether `SE_DENSE_WILLNEED` was set. The speed run started with 5.0 GB of swap in use and the demo windows with 3.2 GB. Process priority (a note added after the run, `results/run_priority_note_2026_12_13.json`): the one-thread bench, the server and the load client ran at nice 15, not at normal priority (`guarded`'s nice 10 plus zsh's 5 for background jobs), on a machine checked quiet beforehand; none ran in background QoS.

<!-- BEGIN GENERATED: hnsw_storage_speed -->
| Storage | ef 40: recall@10, QPS (min-max), vs f32 | ef 80: recall@10, QPS (min-max), vs f32 |
|---|---:|---:|
| f32 | 0.9661, 5,749 (5,358-6,007), 1.00x | 0.9870, 3,531 (3,529-3,586), 1.00x |
| f16 | 0.9656, 4,742 (4,723-4,768), 0.82x | 0.9864, 2,786 (2,759-2,788), 0.79x |
| i8 | 0.9563, 8,633 (8,384-8,713), 1.50x | 0.9753, 5,031 (5,005-5,102), 1.42x |

| Demo index | fresh server, first 60 s, hybrid c = 1 | hybrid c = 1 | hybrid c = 8 | interleaved c = 1 |
|---|---:|---:|---:|---:|
| f32 | 8.8 / 85.7 (8) | 8.5 / 18.4 (20) | 48.4 / 62.4 (0) | 10.1 / 33.8 (36) |
| f16 | 9.3 / 46.7 (0) | 8.6 / 17.2 (3) | 48.8 / 77.3 (212) | 9.9 / 24.4 (32) |
| i8 | 8.6 / 25.3 (4) | 8.4 / 16.9 (0) | 48.5 / 60.9 (0) | 10.9 / 51.0 (1,504) |
| f16 + WILLNEED | 9.7 / 47.1 (43) | not run | not run | not run |
<!-- END GENERATED: hnsw_storage_speed -->

int8 answers 1.50 times as many queries per second as float32 at `ef = 40`, for recall@10 of 0.9563 against 0.9661. float16 answers 0.82 times as many at almost the same recall: it reads half the bytes but converts every value it reads, and here the conversion costs more (not profiled). On the demo, the smaller files mostly help a fresh server. Before each start the index file and `bm25.idx` were evicted from the page cache and measured as not resident, so its first minute reads them from disk: in that minute the hybrid p99 is 85.7 ms with float32, 46.7 ms with float16 and 25.3 ms with int8. Once warm, all three are within 1.6 ms of each other at one client (16.9 to 18.4 ms). `madvise(WILLNEED)` at load did not help: 47.1 ms in the fresh server's first minute against 46.7 ms without it, but the WILLNEED window ran on battery and the other on AC power, so the two are not a clean comparison. Most windows recorded a few swap-ins; the int8 interleaved window recorded 1,504 after the quiet gate had waited out other work, so its p99 of 51.0 ms is the one to read with care.

In this window, with one server, the float32 index measured 18.4 ms against the 100 ms target. The miss in "Demo latency, an earlier run" (196.3 ms) was measured on another day with a second server resident, more memory held by other sessions and swap growing, so this comparison does not isolate the second server as its cause; it is one run per storage, at one time. The prediction was committed before any code and held 7 of 10 claims: it missed int8 recall, int8 speed (predicted 0.7 to 1.2 times float32; it is faster) and WILLNEED (predicted at least a 30% cut). The 32-client runs it planned were not made, to keep the demo's downtime short (`results/hnsw_quant_outcome.json`).

### Answer layer: citation precision (model-judged)

Corpus: the first 100,000 arXiv `cs.*` abstracts, BM25 top-5 passages per question. Questions: 200, one per sampled abstract, written by the local model from the abstract (`eval/answers/questions.jsonl`, provenance recorded); the source abstract is in the top-5 for all of them. Answer model and judge are free local models through Ollama. The metric is citation precision: of the (sentence, cited passage) pairs, the fraction the judge marks as supported. **The roadmap metric is human-judged; every number here is model-judged.** None of the labels used anywhere in this section are ours: instead of hand-labelling, the judges themselves are measured against published human labels (below). Each run can also calibrate its judge: a sentence against the abstract that contains it (must be yes), against a random abstract (must be no), and against the abstract's nearest BM25 neighbour (a hard negative).

<!-- BEGIN GENERATED: answer_eval -->
| Answer model | Judge | Questions | Abstained | Cited pairs | Precision | Judge calibration (contained / random / neighbour) | Note |
|---|---|---:|---:|---:|---:|---|---|
| qwen2.5 3B | qwen2.5 3B | 200 | 6 | 353 | 0.334 | not run | prompt showed a literal `[1][3]` example; 119 of 210 kept sentences cite exactly passages 1 and 3, and passage 3 was cited 123 times and judged supported 1 of them |
| qwen2.5 3B | qwen2.5 3B | 200 | 85 | 130 | 0.238 | 0.14* / 1.00 / - (n = 50) | example removed; the 3B model now abstains on 42.5% of questions although the source abstract was retrieved for all of them |
| qwen2.5 3B | qwen2.5 7B | 20 | 9 | 13 | 0.769 | not run | 3B answers, larger judge |
| qwen2.5 7B | qwen2.5 7B | 20 | 2 | 25 | 0.960 | 1.00 / 1.00 / 0.95 (n = 20) | 20-question probe of the full run's setup |
| qwen2.5 7B | qwen2.5 7B | 200 | 10 | 263 | 0.901 | 1.00 / 1.00 / 0.96 (n = 50) | the full run, self-judged (the answer model judges its own citations); 95% interval 0.858 to 0.938, resampling questions; on a free Kaggle T4 from frozen inputs (`machine.run_env`: GPU, commit, model digests) |
| qwen2.5 7B | llama3.1 8B | 200 | 10 | 263 | 0.942 | not run | the full run's pairs re-judged by a model from another family; same verdict as the 7B judge on 92.0% of pairs, but Cohen's kappa is 0.45: of the 26 pairs the 7B judge rejected, it also rejected 10 |
<!-- END GENERATED: answer_eval -->

\* That calibration used the first sentence of an abstract against the rest of it as the positive; first sentences are background that the rest does not entail, so it measured the test set, not the judge. The contained-sentence calibration replaced it from the next run on.

Reading: **on the full 200 questions the 7B model's answers, judged by the same 7B model, reach a model-judged citation precision of 0.901 (95% interval 0.858 to 0.938, resampling the 185 questions that have a cited pair; the Wilson interval over the 263 pairs, 0.859 to 0.931, ignores that pairs from one answer are correlated), which cannot be told apart from the 90% target at this sample size.** A judge from another model family (Llama 3.1 8B) puts the same pairs at 0.942 and gives the 7B judge's verdict on 92.0% of them, but when both judges accept most pairs, most of that agreement is chance: Cohen's kappa is 0.45. Of the 26 pairs the 7B judge rejected, Llama also rejected 10 and accepted 16, and it rejected 5 that the 7B judge accepted. Llama is the more lenient judge, not a confirmation (`results/answer_eval_7b_stats.json`, from `bench/answer_stats.py`). Neither is a human label; how well each judge agrees with human annotators is measured in the next subsection, and that measurement does not turn the 0.901 into a human-equivalent number. The 7B judge passes its calibration (1.00 on contained sentences and random abstracts, 0.96 on the BM25-neighbour hard negatives). The 3B model is far below, and the judge matters as much as the answerer: the same 3B answers score 0.238 with the 3B judge and 0.769 with the 7B one, though the second is only 20 questions.

The full run did not fit this machine: next to the other projects' work, loading the 7B model pushed swap up by more than the benchmark protocol allows. It ran instead on Kaggle's free T4 (`scripts/kaggle_answer_eval.py`, pushed by `scripts/kaggle-answer-eval.sh`), one model at a time, in 639 s for the 200 questions. The kernel clones this repository at a pinned commit, downloads the arXiv shards from a pinned Hugging Face commit and checks their sha256, freezes the questions, each question's top-5 passages and the calibration items with `answer_eval --export-inputs` (committed as `eval/answers/inputs_answer_eval.json.gz`), refuses to run if the Qwen model's digest differs from the one the local runs used (the Llama digest was recorded by this run and pinned afterwards), and records the GPU, commit and digests in each result. Negative results kept: the parroted example in the first row, and an NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`) tried as a deterministic judge, which rejected most literally contained sentences; that probe was not saved, so it is reported without a number.

Script: `uv run python -m search_engine.bench.answer_eval --n 200 --model qwen2.5:7b-instruct` writes `results/answer_eval.json` (a partial file every 10 questions) and `eval/answers/judgements_answer_eval.jsonl`; `bench/export_judgements.py` merges every committed run into the labelling file; `--rejudge <file> --judge-model <m>` re-scores a run's pairs with another judge.

#### The judges against public human labels

Neither judge's verdicts are labels of ours, and no pair was labelled by hand. Instead both judges were run on 4,769 (sentence, cited passage) items that people have already labelled in published datasets: ALCE's human citation evaluation (sentences written by LLM answer systems, each citation scored fully, partly or not supporting; "supported" here means fully, the judge's own instruction) and the permissively licensed sources of AttributionBench (claim, evidence, attributable or not). Items, licences and the selection rules are in `eval/judge_validation/` (`bench/judge_validation.py`); the run is a Kaggle T4 kernel at pinned model digests. Precision, recall and specificity are the judge's, with Wilson 95% intervals, against the human label.

<!-- BEGIN GENERATED: judge_validation -->
| Judge | Human labels | Items | Human: supported | Judge precision | Judge recall | Judge specificity | Cohen's kappa |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen2.5 7B | all sources | 4,769 | 53.0% | 0.757 (0.740 to 0.772) | 0.814 (0.798 to 0.829) | 0.705 (0.686 to 0.723) | 0.52 |
| qwen2.5 7B | ALCE | 2,525 | 53.7% | 0.762 (0.740 to 0.783) | 0.863 (0.843 to 0.880) | 0.688 (0.661 to 0.714) | 0.56 |
| qwen2.5 7B | AttributionBench (5 sources) | 2,244 | 52.2% | 0.749 (0.724 to 0.773) | 0.758 (0.732 to 0.781) | 0.723 (0.695 to 0.749) | 0.48 |
| llama3.1 8B | all sources | 4,769 | 53.0% | 0.641 (0.625 to 0.656) | 0.923 (0.912 to 0.933) | 0.417 (0.397 to 0.438) | 0.35 |
| llama3.1 8B | ALCE | 2,525 | 53.7% | 0.639 (0.618 to 0.660) | 0.932 (0.917 to 0.944) | 0.391 (0.363 to 0.419) | 0.33 |
| llama3.1 8B | AttributionBench (5 sources) | 2,244 | 52.2% | 0.643 (0.620 to 0.666) | 0.912 (0.895 to 0.927) | 0.447 (0.417 to 0.477) | 0.37 |

| Source (licence) | Items | Human: supported | qwen2.5 7B kappa | llama3.1 8B kappa |
|---|---:|---:|---:|---:|
| ALCE-asqa, MIT | 862 | 62.5% | 0.51 | 0.30 |
| ALCE-eli5, MIT | 1,663 | 49.1% | 0.57 | 0.34 |
| AttrScore-GenSearch, MIT | 162 | 50.0% | 0.62 | 0.60 |
| AttributedQA, Apache-2.0 | 221 | 49.3% | 0.71 | 0.57 |
| ExpertQA, MIT | 500 | 47.0% | 0.21 | 0.14 |
| HAGRID, Apache-2.0 | 858 | 52.8% | 0.55 | 0.45 |
| Stanford-GenSearch, MIT | 503 | 58.4% | 0.47 | 0.27 |

| Judge of our 263 pairs | Error rates from | Accepts our pairs | Accept rate its measured errors allow | Correction |
|---|---|---:|---:|---|
| qwen2.5 7B | all sources | 0.901 | 0.295 to 0.814 | not identifiable: the rates do not transfer |
| qwen2.5 7B | ALCE only | 0.901 | 0.312 to 0.863 | not identifiable: the rates do not transfer |
| qwen2.5 7B | AttributionBench only | 0.901 | 0.277 to 0.758 | not identifiable: the rates do not transfer |
| qwen2.5 7B | SciFact (closer source, 790 items) | 0.901 | 0.058 to 0.774 | not identifiable: the rates do not transfer |
| qwen2.5 7B | ExpertQA-full (closer source, 6,969 items) | 0.901 | 0.361 to 0.606 | not identifiable: the rates do not transfer |
| qwen2.5 7B | ExpertQA-science (closer source, 1,791 items) | 0.901 | 0.320 to 0.602 | not identifiable: the rates do not transfer |
| llama3.1 8B | all sources | 0.942 | 0.583 to 0.923 | not identifiable: the rates do not transfer |
| llama3.1 8B | ALCE only | 0.942 | 0.609 to 0.932 | not identifiable: the rates do not transfer |
| llama3.1 8B | AttributionBench only | 0.942 | 0.553 to 0.912 | not identifiable: the rates do not transfer |
<!-- END GENERATED: judge_validation -->

Reading: **the 7B judge agrees with human annotators moderately (Cohen's kappa 0.52), and the Llama 8B re-judge less (0.35)**: Llama accepts most of what people reject, which is why it scored our pairs higher. Agreement varies by source, lowest on ExpertQA. The last table is the reason there is no corrected citation precision. If a judge erred on our pairs as it does on the human-labelled data, its accept rate on them would have to lie between one minus its specificity and its recall. The 7B judge accepts 0.901 of our pairs, above its measured recall of 0.814, so its error rates on other systems' Wikipedia and web citations are not its error rates on our arXiv pairs (which are easier for it: short abstracts that often contain the sentence almost verbatim). The check above uses point estimates. Resampling our questions and the validation items together, the 7B judge's accept rate falls inside its allowed range in 0.01% of resamples (5% on ALCE alone), so the refutation is not sampling noise; the Llama judge's falls inside in 27% on ALCE, so there the correction is not refuted, only uninformative. The Rogan-Gladen correction would clip at 1.0 and say nothing, so it is recorded as not identifiable, with no corrected value (`results/answer_eval_7b_corrected.json`), and the roadmap's human-judged 90% stays unmeasured.

Closer validation sources do not change that. SciFact (scientific claims against abstracts, chosen as the closest public match to our arXiv pairs) and ExpertQA were judged by the same 7B judge in a separate Kaggle run (`results/judge_validation_closer_qwen7b.json`), with the rule fixed before judging. Both are filtered: SciFact drops 469 claim-abstract pairs whose abstract is longer than the judge window, which leaves shorter abstracts, as ours are; ExpertQA keeps only claims with exactly one usable evidence passage, skipping 3,531 with none or several and 1,302 more whose single passage is empty once its header is removed. The rule: correct only where the accept rate on our pairs lies inside that source's allowed range. It lies inside none of them. On SciFact the judge agrees with the human labels well (Cohen's kappa 0.73) but its recall is 0.774, below the 0.901 it accepts on our pairs, and the accept rate falls inside the range in 0.01% of resamples; on ExpertQA its recall is 0.61, and 0.60 on the science-field subset. So there is still no corrected value of the 0.901, from any source.

#### A lower bound from in-domain negatives

Human labels are not the only way to measure how often a judge accepts a citation that does not support its sentence. `bench/judge_negatives.py` builds negatives from our own pairs: each of the 263 cited sentences is paired again with three abstracts of other papers, which cannot support it by construction. They are the highest-ranked passage among the question's own retrieved five that the answer does not cite (the mistake the answer model could actually make), the cited abstract's nearest BM25 neighbour outside the question's results, and a random abstract from the 990 retrieved for any question. A negative from the same paper cannot be built, because every passage is a whole abstract. The rule and the frozen negatives (`eval/judge_negatives/items.json.gz`) were committed before any judging, and both judges ran on a Kaggle T4 at the pinned model digests, re-judging our original pairs in the same run as a reproduction check.

If a judge rejects our truly unsupported pairs at its measured rejection rate sp and accepts at most all the supported ones, its accept rate a on our pairs bounds the true fraction p from below: p ≥ (a − (1 − sp)) / sp, with no assumption about recall. The table takes the least favourable family per judge, with a bootstrap over questions (a question's pairs and their negatives move together).

<!-- BEGIN GENERATED: judge_negatives -->
| Judge | Re-judged our pairs the same | Accepts our pairs | Rejects: retrieved | neighbour | random | Attributable precision at least (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| qwen2.5 7B | 100.0% | 0.901 | 0.954 | 1.000 | 1.000 | 0.896 (0.851 to 0.935) |
| llama3.1 8B | 98.9% | 0.942 | 0.760 | 0.920 | 1.000 | 0.925 (0.877 to 0.963) |
<!-- END GENERATED: judge_negatives -->

Reading: **if the 7B judge misses real citation errors no more often than it accepts another paper's abstract, at least 0.896 of our 263 cited pairs are supported (95% interval 0.851 to 0.935).** That does not show the 90% target is met. The binding family for both judges is the question's own uncited retrieved passage: the 7B judge accepts 12 of those 263, and the Llama judge 63. The Llama judge's bound is higher only because it accepts more of our pairs; it is the more lenient judge on the retrieved and neighbour families (neither accepts a random abstract). The assumption is the weak point, and it leans optimistic: a real error usually cites the right paper for a claim it does not quite make, which is harder to reject than another paper, so the true rejection rate on our errors is probably lower and the bound too high. A retrieved negative that happens to support its sentence counts against the judge, which pushes the bound down. These are model judgments throughout, not human labels.

### Answer layer v2: under 2% unsupported claims on 1,000 questions, not met

Answer layer v2 (`answer_v2.py`) adds three steps to v1. A planner writes up to two sub-queries. A verifier, the same 7B model, checks each cited passage and keeps only the citations it accepts. When no sentence is left, the layer refuses. The roadmap target is under 2% unsupported claims. The plan, the decision rule and a prediction were committed before any question was generated (DESIGN.md, "The 1,000-question unsupported-claim evaluation", and `results/answer_v2_1000_prediction.json`). The questions are the existing 200 single-hop, 400 new single-hop, 250 multi-hop over two abstracts, and 150 whose answer is not in the corpus. All drafting and both judges ran on free Kaggle T4s at pinned model digests. A judge's flag rate becomes a bound through its rejection rate on constructed negatives: other papers' abstracts that cannot support the sentence, taken in the family where the judge rejects least. The bound holds only if the judge rejects a real unsupported sentence at least as often as such a negative.

**The target is not met** (`results/answer_v2_1000_outcome.json`, from `bench/answer_v2_bound.py`):

- **The verifier's model disagrees with itself.** The 7B judge rejects 3 of v2's 987 in-corpus final sentences. Each one rests on a citation that the same model, at the same digest and with the same prompt, had accepted as the verifier. The plan counts any such flag as a failure.
- **The deciding judge's bound is above the target.** llama3.1 8B flags 15 of 987 sentences (1.52%). Its lowest rejection rate is 0.794, on the question's own uncited retrieved passage. If the judge rejects a real unsupported sentence at least as often as such a negative, the 95% upper end of the unsupported rate is 3.79%, not under 2%. With no 7B flag, the result would read "not shown".
- **The 7B judge's bound clears, but it does not decide.** It is the verifier's own model, so it is not an independent check. It flags 3 of 987 sentences (0.31%), its lowest rejection rate is 0.960 (also on the retrieved passage), and its bound, under the same "if", is 1.25%.
- **v2 answers less.** It answers 78.8% of the in-corpus questions, against v1's 84.8%. That is within the plan's allowance, so the low rate is not reached by refusing.
- **Against v1, the judge-flagged rate fell from 7.9% to 1.6%.** It is the share of final sentences the deciding judge flagged, not a measured rate of unsupported claims, and v2 answers fewer questions (above). On the same 850 in-corpus questions, llama3.1 8B flags 95 of v1's 1,188 final sentences and 15 of v2's 987 (`results/answer_v2_1000_outcome.json`). Each layer's rate counts the sentences of the questions it answered, and v2 answered fewer.

**Planner off.** On the existing 200 questions, llama flags 17 of v1's 260 sentences, 5 of 239 for v2 with the planner off, and 1 of 229 for v2. With the planner off, v2's draft equals v1's on only 159 of 200 questions, although the prompt and passages are the same. So temperature-0 drafts are not reproducible from run to run here, and part of the v1 to planner-off difference is drafting variance, not the verifier.

**The prediction held on 6 of 12 claims.** The misses:

- The prediction expected condition 1 to fail alone, without the 7B flags.
- The 7B judge was predicted to flag no v2 sentence; it flagged 3.
- On multi-hop questions, v2 cites both sources less often than v1 (22.4% against 40.8%).
- Both layers refused all 150 out-of-corpus questions.
- v1's answered share fell just below the predicted band, which started at 85%.
- The 7B judge flags 16.3% of v1's sentences.

The first scored outcome counted abstentions by the record's flag instead of the plan's definition (refused, or no sentence left). The verifier caught it, and the fix moved one claim from held to missed. Every number here is model-judged.

### Query understanding: spelling correction and autocomplete

Both are in the Rust core and work on surface words, not stems. The speller is SymSpell-style (symmetric deletes, Damerau-Levenshtein verification, maximum distance 2) over the vocabulary of the first 100,000 arXiv CS abstracts (110,979 words). Accuracy is measured on synthetic typos: vocabulary words with count of at least 5 and length of at least 4, each given one random edit (delete, insert, substitute or adjacent transpose) and, separately, two. Autocomplete is a sorted table over the 99,802 titles with the top 10 of every one- and two-character prefix precomputed. The strings looked up here are cut at a random position of real titles, so most of them are not the start of any title and match little or nothing; the demo measurement after the table times title starts and the largest ranges. Single thread; one-minute load average 3.4 at start.

<!-- BEGIN GENERATED: query_understanding -->
| Component | Measurement | Result | Queries | p50 / p99 latency |
|---|---|---:|---:|---:|
| Speller | top-1 recovers the word, 1 edit | 0.809 | 2,000 | 0.0174 / 0.4387 ms |
| Speller | top-1 recovers the word, 2 edits | 0.600 | 1,953 | 0.0152 / 0.4035 ms |
| Autocomplete | k = 10, 1 character cut from a title (precomputed) | 9.89 results on average | 1,787 | 0.0006 / 0.0042 ms |
| Autocomplete | k = 10, 2 characters cut from a title (precomputed) | 8.00 results on average | 2,000 | 0.0007 / 0.0031 ms |
| Autocomplete | k = 10, 3 characters cut from a title (range scan) | 4.66 results on average | 2,000 | 0.0007 / 0.0379 ms |
| Autocomplete | k = 10, 4 characters cut from a title (range scan) | 2.92 results on average | 2,000 | 0.0005 / 0.0191 ms |
| Autocomplete | k = 10, 5 characters cut from a title (range scan) | 2.16 results on average | 1,999 | 0.0003 / 0.0089 ms |
| Autocomplete | k = 10, 6 characters cut from a title (range scan) | 1.88 results on average | 2,000 | 0.0004 / 0.0077 ms |
| Autocomplete | k = 10, 7 characters cut from a title (range scan) | 1.59 results on average | 2,000 | 0.0004 / 0.0055 ms |
| Autocomplete | k = 10, 8 characters cut from a title (range scan) | 1.31 results on average | 2,000 | 0.0003 / 0.0050 ms |
<!-- END GENERATED: query_understanding -->

The autocomplete target (p99 under 10 ms) is met with a margin of 2,376x for precomputed prefixes and 264x for the three-character range scan, the slowest length in that sample. The titles come from 100k abstracts, the strings are not what anyone types, and these lookups ran before the table had block maxima (below). On the demo's table of 1,989,500 entries (its titles, trimmed, lower-cased and with duplicates merged), timed on the first characters of real titles, the old plain range scan has a p99 of 1.14 ms at three characters, where "the" alone begins 130,441 entries and takes 1.10 ms at the median. The table now keeps the largest weight of every 256 entries and skips any block that cannot change the top `10`, with the same completions as the plain scan. Over title prefixes p99 is then 0.070 ms at the slowest length, three characters, a margin of 142x, and "the", the largest three-character range in the table, takes 0.067 ms at the median and at most 0.16 ms in 1,000 lookups. Each length was timed on up to 2,000 title starts from 20,000 sampled titles over 5 rounds, with a release build, on AC power and with no other heavy process running (`results/autocomplete_demo.json`, `bench/autocomplete_demo.py`). The speller's misses are mostly typos that land on, or one edit from, a more frequent real word (`model` with one substitution becomes `models` or `modal`); this is what a frequency-ranked corrector does without a language model, and the baseline a context-aware corrector has to beat. Served as `/correct?q=` and `/suggest?q=&k=`; `/search?...&correct=true` corrects before ranking. Script: `uv run python -m search_engine.bench.query_understanding` writes `results/query_understanding.json`.

#### Autocomplete served over HTTP: the target met with one client and at 1,000 q/s

The numbers above are the lookup in process. What the demo page waits for is `GET /suggest?q=...&k=8`, which it sends from the second character typed, answered by `serve` under uvicorn with one worker. `bench/suggest_served.py` times exactly that on one GitHub runner: the demo's table rebuilt from the pinned arXiv data (it hashed to the demo's own file), only the table loaded, the server on two vCPUs and the compiled load generator on a third, over loopback. The strings are every 2- to 12-character prefix of 2,000 seeded titles, plus the openings with the largest ranges ("th", "the", "the ", "on th"), and every answer was first checked against the in-process table. Each row ran twice, 30 s each, in the order forward then back; a cell gives both runs.

<!-- BEGIN GENERATED: suggest_served -->
| Load | Strings | q/s | p50 | p99 | p99.9 | Server CPU per request |
|---|---|---:|---:|---:|---:|---:|
| 1 client, closed loop | typed prefixes | 2,110 to 2,120 | 0.46 to 0.47 ms | 0.58 to 0.59 ms | 1.02 to 1.24 ms | 0.53 to 0.54 ms |
| 1 client, closed loop | largest ranges | 1,861 to 1,871 | 0.56 ms | 0.63 to 0.64 ms | 1.02 to 1.03 ms | 0.60 to 0.61 ms |
| 4 clients, closed loop | typed prefixes | 1,827 to 1,832 | 1.98 to 1.99 ms | 4.69 to 4.75 ms | 6.09 to 6.17 ms | 0.68 ms |
| 4 clients, closed loop | largest ranges | 1,635 to 1,637 | 2.21 to 2.22 ms | 5.31 to 5.32 ms | 6.85 to 7.11 ms | 0.75 ms |
| 500 q/s offered, open loop | typed prefixes | 500 | 1.84 to 1.86 ms | 3.80 ms | 5.27 to 5.57 ms | - |
| 1,000 q/s offered, open loop | typed prefixes | 1,002 | 2.19 to 2.21 ms | 5.49 to 5.53 ms | 19.13 to 23.75 ms | - |
| 2,000 q/s offered, open loop | typed prefixes | 1,988 | 5.27 to 5.29 ms | 38.54 to 39.82 ms | 49.66 to 57.28 ms | - |
<!-- END GENERATED: suggest_served -->

One client's p99 was 0.59 ms, against the 10 ms target; inside the server the lookup took 0.134 ms of it, and the rest is HTTP and the Python server. At 1,000 requests a second offered the p99 was 5.53 ms; the open-loop rows count from each request's scheduled send, so they include about 1 ms of the generator's own timer lag. One worker is the limit under load: on this runner's AMD EPYC 7763 it served 1,827 q/s at 4 clients, and at 2,000 q/s offered the p99 reached 39.8 ms. Of the 12 claims written before the run (`results/suggest_served_prediction.json`), 10 held, including the four the row is decided on (`results/suggest_served_outcome.json`); the two misses were 2,500 q/s at 4 clients and a p99 under 20 ms at 2,000 q/s, set from two explorations on faster CPUs (a Xeon 6973P-C and an EPYC 9V45, both disclosed). This is the server on a runner, not the public URL, which adds the tunnel and the visitor's network, and public mode's rate limit is off.

### Live index: freshness and the cost of segments

The lexical index can be updated while serving (`search_engine.live.LiveIndex`, behind `SE_LIVE_INDEX` with `POST /index`, `POST /refresh`, `DELETE /index/{id}`): added documents sit in a buffer until a refresh turns them into a new immutable segment; deletes are tombstones; every segment is scored with the global collection statistics, so scores equal a single index's to `1e-5` (tested). `SE_REFRESH_INTERVAL` (seconds) makes the server refresh on its own on a fixed delay, and `SE_MERGE_POLICY=tiered` merges segments of similar size in a background thread, building outside the write lock; both are off by default. A refresh or a merge builds its segment first and publishes it with one list assignment, so a concurrent search sees the old segments or the new ones, never an empty or partial set (tested for merge). Measured on the first 100,000 arXiv CS abstracts as the base segment plus 20 batches of 1,000, 500 title queries, `k = 10`, single thread, one-minute load average 3.7 at start.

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

The "updates visible within 60 s" target is met with a large margin at this scale: an update is visible as soon as its refresh returns, and a 1,000-document refresh takes 37 ms at the median. The cost of freshness is the extra segments: p50 latency grows about 3.2% per added segment (compounded from 1 to 21 segments; one more dictionary lookup and heap merge per query), paid back by a merge. Not measured: concurrent read throughput during a refresh. The 2M-document scale is in the probe below. Script: `uv run python -m search_engine.bench.live` writes `results/live_index.json`.

**A probe that searches for the new papers.** `bench/freshness.py` opens a live index over the demo's base index of 1,999,486 documents and polls the real arXiv API for the newest `cs.*` papers by last update, a page of 200, ten times 30 s apart. After each poll it searches for every added paper by its title, with the same `LiveIndex.search` the server calls, and counts a paper only if it is in the top 10. The first poll added 200 papers (199 new, one a revision) and made them searchable 0.71 s after its request started: 0.67 s for the arXiv request, 33 ms for the refresh. All 200 were in the top 10 for their own title. The other nine polls added nothing, as predicted, since arXiv announces new papers once a day; so fetch-to-visible is one sample. Replaying the same page in batches of 20 into a fresh live index on the same base, the slowest batch refreshed in 6.6 ms and every paper was again found by its title. One run, release build, on battery on the shared machine; the prediction was committed and pushed before the run and all six of its claims held (`results/freshness_prediction.json`, `results/freshness_outcome.json`). This is visibility after a fetch. The demo polls every 300 s (`SE_CRAWL_INTERVAL`), so a newly announced paper can wait up to that long for the poll that fetches it, which is outside the 60 s target; a shorter interval would meet it at the cost of more requests to arXiv. Script: `uv run python -m search_engine.bench.freshness --base data/demo/bm25.idx` writes `results/freshness.json`.

**Visible within 60 s with writes, merges and searches running.** `bench/freshness_explore.py blocks` serves a live index over the first 1,000,000 records of the arXiv 2021 snapshot plus a 200,000-document crawled segment, writes 10 new documents a second over HTTP (`POST /index`) for 120 s while 50 background title searches a second run, and times each document from when its write was due until a search first returns it. Four blocks, each a fresh server on a fresh copy of the index, run two arms in the order current, tiered, tiered, current. The current arm is the crawler's setup: the client refreshes every second and, after a refresh that leaves more than 8 segments on the base, merges them and waits for the merge before its next refresh. The tiered arm is the server's own refresh timer (`SE_REFRESH_INTERVAL=1`) with `SE_MERGE_POLICY=tiered`. The claims were frozen before the run (`results/freshness60_prediction.json`); all 7 held and the row is met (`results/freshness60_outcome.json`, scored against the reviewed commit, which the run recorded). In both tiered blocks every one of the 1,200 documents was found within 1.24 s of its due time (p99 at most 1.04 s), the background search p99 was at most 17.9 ms, and none of their 12,125 searches went unanswered. The current arm also found every document within 60 s, but its slowest took 18.7 s and its search p99 reached 1,078 ms, over the demo's 100 ms bound. Each of its merges ran 65.5 to 68.2 s on the server, two a block, and searches answered during one had a p99 of up to 1,164 ms against at most 18.6 ms outside one; the run does not separate how much of that the merge work costs and how much the shared cores. Limits: one run on one GitHub runner (4 vCPUs on 2 cores, `Xeon Platinum 8573C`; the server pinned to 3 vCPUs and the client to 1), so client and server talk over loopback on one machine; the base is 1,000,000 documents, about half the demo's 1,999,486; 10 writes a second is the crawler's scale, not a write-throughput test; the public demo still runs the current setup until it is redeployed with the two variables.

**Where the segments live.** A live index reads and writes its segments, tombstones and manifest through a small store interface (`search_engine.segment_store`). The default is the index's own directory, with the same files as before. `SEARCH_STORE=rkv://host:port,...` keeps them in an rkv cluster instead, the replicated key-value store from [storage-engine](https://github.com/Savi-Swar/storage-engine), reached with a Python client for its wire protocol (`search_engine.rkv`). There a segment is a run of fixed-size parts plus a checksummed head that is written last, the manifest is one key replaced by a single write, and every write carries a session number so a retry after a lost reply is applied once. The client's encoder and decoder are tested against storage-engine's golden frames, and the store and the live index on it against an in-process stand-in for an rkv node. CI runs the Python suite once per store; the rkv run builds rkv from a pinned storage-engine commit (bumped together with the vendored golden frames), starts a local cluster, runs storage-engine's conformance kit against this client, and then runs every test with the segments in the cluster (tests that are about file names are skipped there and say so). Not measured: latency or throughput with segments in rkv. A segment loaded from rkv is copied into anonymous memory, not memory-mapped from a file, and the prebuilt base index and the crawler's state stay files. An index's name in the cluster is a hash of its directory's path and nothing else: deleting the directory does not delete the index (a new one at the same path opens the old segments), and two machines using the same path against one cluster would share one index with nothing to stop both from writing. A delete is stored before it is applied in memory, so a delete the store refuses leaves the document searchable and can be retried. The client speaks to one unsharded cluster, as storage-engine's own client does: on a cluster that has been split, a key outside the first shard is refused, not redirected. A client must not be shared across `fork()`, since both processes would reuse its session numbers and the cluster would take the second process's writes for retries. Segment parts are kept small enough that a full Raft append batch of them stays under storage-engine's frame limit, until storage-engine caps appends by bytes.

### Incident: crawled papers lost from the demo's live index

The public demo lost 1,593 crawled arXiv papers from its live index, and every one was recovered (`results/live_incident_2026_12_10.json`). **The bug: lazy initialization without a lock spawned two engines.** The server built its engine on the first request, and `/health` runs on uvicorn's thread pool, so two requests that arrived while the 2M-document index was loading each built one, each with its own live index and its own crawler on the same directory. Each kept its own list of segments. One merged nine segments into one and deleted their files; the other still held them in memory and later wrote a manifest naming them. The server kept answering from memory, so nothing showed until a restart found the manifest pointing at missing files and failed every request. The evidence: the query encoder loaded twice in that server's log (once in a normal start), and two segments written in the same second are byte for byte the same batch; no other process had the directory open.

The demo was down for 25.6 minutes, most of it a planned stop for a timing run; the restart failure added the rest, until the manifest was repaired to the segments that still existed. The bug ran a second time: the server restarted after the repair also built two engines, so two crawlers ran on the repaired directory until the restart onto the fix. Nothing was lost in that window: when the restore opened the directory, its manifest still listed only the two segments the repair had left, and no segment file had been added since the repair. The lost papers were fetched again from the arXiv API by id, at the API's polite rate, and re-added in one refresh: 1,590 came back then, and 52 of 52 sampled titles return their paper in the top 10. The first count missed 3 papers: it took a paper as surviving when its id was in a surviving segment's file, but those 3 had been deleted there, most likely when the crawler put newer versions in a segment the incident then deleted. The store of crawled titles and snippets exposed them, with 1,785 records against 1,788 papers seen; they were re-added the same evening, so all 1,593 are back. The restart onto the fix took 0.5 minutes more, and the restart to re-add the missed papers another 0.5. Since the fix, the server builds its engine once under a lock, and every live index on a directory holds an exclusive `flock` on its `LOCK` file, so a second writer, in another process or in the same one, fails at once; a manifest naming a missing segment is refused when the index opens and when the server starts.

### Distributed index: shards, replicas, coordinator

`search_engine.coordinator` fronts any number of shard groups, each a plain `search_engine.serve` process over a slice of the corpus with one or more replicas (`SE_SHARDS="http://a;http://b1,http://b2"`). A query is two round trips: `GET /stats?q=` on one replica per group, summed into the collection statistics of the whole corpus (documents, total length, per-term document frequency), then `GET /search?q=&stats=` on one replica per group so every shard scores with the global statistics, as Lucene does per segment. The coordinator merges by score.

Most queries now take one round trip. The coordinator analyzes the query with the shards' analyzer and keeps every replica's document count, total length and per-term document frequencies, tagged with the replica's generation: a random epoch, drawn when the shard's engine or live index is created, plus a counter that a live index raises on every refresh and merge (deletes leave the statistics alone, as in Lucene). A restarted shard at the same address therefore never repeats a generation. It asks `GET /stats?terms=` only for terms it has not seen, then sends `GET /search?q=&stats=&gen=`. A shard whose generation differs after the search answers `409`, so cached statistics never score a hit: the coordinator drops that replica's cache and runs the query in the two round trips above. Any other answer than a success on the one-trip path (a connection error, a server error, a refusal from a shard of an older release) falls back the same way. `/health` counts queries by path, and `SE_COORD_ONE_TRIP=0` turns the one-trip path off. The first measurements below predate this change and used two round trips for every query; "One round trip against two" below compares the two paths.

Replicas rotate; one that fails is skipped for a cooldown and the next tried; a group with no reachable replica fails the query with HTTP `503` instead of returning a silently partial list.

Verified in-process only (`tests/test_coordinator.py`): two shards over a split corpus return the same documents in the same order as one index over the whole corpus, with scores equal to `1e-5`, on either path, and the one-trip path's scores equal the two-trip path's exactly; a live shard's refresh or merge, and a shard restarted at the same address over another index, send the next query down the two-trip path with the new statistics; a dead replica listed first is failed over and then skipped while cooling down; a group with only dead replicas yields `503`. Measured across processes below. The cluster-scale target needs more than one machine and is not claimed.

**Across processes, on one machine.** `bench/xproc_scale.py` starts real `serve` and `coordinator` processes over NQ's 2,681,468 passages (round-robin split) on a GitHub Actions `ubuntu-latest` runner with 4 vCPUs (`results/xproc_scale_nq.json`). Every number here is single machine, multi-process: the serve processes, the coordinator and the load generator share the runner's 4 vCPUs, so a shard adds a process and a round trip but no hardware. Closed-loop clients send the next query when the last one returns. The open-loop sweep sends Poisson arrivals at fractions of each layout's closed-loop peak, times every request from its scheduled send time, and counts a rate as sustained when at least 95% of the requests offered in its window are answered `200` inside it and none fails. The generator is one Python process on the same cores, so it can fall behind before the server does; a rate is marked generator-limited when the generator's send lag p99 is at least half the latency p99. This is one run (one workflow run, load 1.49 at its start), not repeated, so there is no noise floor for these rows.

<!-- BEGIN GENERATED: xproc_scale -->
| Layout (single machine, multi-process) | Server processes | Closed-loop QPS at 1 / 8 / 32 clients | Closed-loop p99 ms at 1 / 8 / 32 | Highest sustained offered QPS (share of closed-loop peak) | p50 / p99 ms there (generator send lag p99) | First offered QPS not sustained |
|---|---:|---:|---:|---:|---:|---:|
| single | 1 | 195 / 533 / 324 | 14.7 / 35.9 / 432.7 | at least 267 (0.50) | 7.8 / 26.2 (3) | 400 (generator-limited) |
| coordinator x 1 | 2 | 122 / 280 / 221 | 18.1 / 51.8 / 361.7 | at least 210 (0.75) | 67.6 / 804.7 (502), generator-limited | 252 (generator-limited) |
| coordinator x 2 | 3 | 126 / 166 / 148 | 14.5 / 85.7 / 447.0 | 125 (0.75) | 23.8 / 173.5 (3) | 150 |
| coordinator x 4 | 5 | 100 / 96 / 96 | 15.2 / 151.3 / 386.5 | 75 (0.75) | 32.1 / 212.3 (4) | 90 |
<!-- END GENERATED: xproc_scale -->

On one machine sharding costs throughput, as it should, and the sweep shows only part of it. Over two shards and over four the servers fall behind first: the highest sustained rates are 125 and 75 QPS, and at the next rate the generator still sends on time (send lag p99 5 ms and 2 ms) while the servers' own time per query reaches a p99 of 11.5 s and 21.7 s. For one serve process it is the generator that falls behind first: at 400 offered QPS its send lag p99 (12.6 s) is nearly all of the latency, while the server's own time per query stays at a p99 of at most 28 ms. For the coordinator over one shard both fall behind in the same rows: its own time per query rises from a p99 of 35 ms at 140 QPS to 487 ms at 210 QPS and 1.9 s at 252 QPS, where 7 requests were answered `503`, and at that rate the generator's send lag p99 is 48.5 s. So 267 QPS for one serve process is a lower bound set by the generator, and 210 for a coordinator over one shard is a lower bound but not a clean generator limit; the table says "at least" for both. Their order comes from the closed loop instead: 533 QPS against 280 at 8 clients. The coordinator over one shard is the price of the coordinator process and its second round trip; each further shard adds processes that compete for the same cores. The criterion counts answers, not latency: at 210 QPS the coordinator over one shard has a p99 of 805 ms, and the generator's send lag p99 there (502 ms) and the coordinator's own time p99 are about the same size. In every coordinator layout at least 197 of 200 checked queries returned one process's results in the same order, and all of them did up to the order of tied scores.

The fault test kills one serve process of the first shard (SIGKILL) 20 s into a 60 s open-loop run at 83 QPS, half the two-shard layout's closed-loop peak, and gives the restart command at 40 s.

<!-- BEGIN GENERATED: xproc_faults -->
| Layout (single machine, multi-process) | Offered QPS | Requests before / while down / after the restart command | Failed before / while down / after | Worst one-second p99 ms before / down / after | Seconds from the restart command to the first second with no failure | Top-k same as one process, ties in any order |
|---|---:|---:|---:|---:|---:|---:|
| 2 shards, two replicas each | 83 | 1,654 / 1,645 / 1,646 | 0 / 0 / 0 | 65.7 / 63.9 / 95.5 | no failure | 200 of 200 (replica down) |
| 2 shards, one replica each | 83 | 1,654 / 1,645 / 1,646 | 0 / 1,645 / 30 | 59.9 / none / 95.3 | 1 s | 200 of 200 (after recovery) |
<!-- END GENERATED: xproc_faults -->

With a second replica no request failed: the coordinator skipped the dead replica, and with that replica killed again after the timed run, all checked queries returned one process's results up to the order of ties. With one replica, every request in the outage failed with `503`, as designed, and the run was clean again within 1 s of the restart command.

**Per node, with a compiled load generator.** The 267 QPS above was the Python generator's limit. `crates/loadgen` is a compiled closed- and open-loop generator (tokio and hyper) that takes the same seeded schedule as the Python one and hands its raw samples to the same summaries in `bench/load.py`, so its rows compare directly. The rerun of one serve process over NQ (`results/xproc_node_nq.json`, one run on a GitHub `ubuntu-latest` runner, `AMD EPYC 9V74`, `--server-cpus 0-2 --client-cpus 3 --workers 1 3 3 1`) pins the server processes and the generator to separate cores and records the generator's share of its core on every row. The generator was checked before its rows were trusted: against a null server it sent 20,000 requests/s at 26% of its core, none failed and 99.98% answered inside its window; with 8 clients its QPS came within 14% of the Python generator's and the server's own time per query within 3%. With one client it reads 17% to 20% more QPS, since each request spends about 0.6 ms less in the client.

<!-- BEGIN GENERATED: xproc_node -->
| Run order | Serve worker processes (cores 0-2) | Closed-loop QPS at 1 / 8 / 32 / 64 clients | Closed-loop p99 ms at 1 / 8 / 32 / 64 | Server cores busy at the peak | Highest offered QPS sustained with p99 under 50 ms (p99 ms there) | Generator's share of its core, highest row |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 312 / 747 / 759 / 739 | 11.2 / 29.1 / 84.4 / 138.5 | 2.82 | 379 (22.5) | 5% |
| 2 | 3 | 284 / 772 / 787 / 783 | 11.1 / 35.0 / 122.6 / 238.4 | 2.98 | 590 (46.2) | 5% |
| 3 | 3 | 317 / 780 / 790 / 783 | 11.0 / 35.1 / 126.1 / 242.0 | 2.98 | 592 (45.8) | 5% |
| 4 | 1 | 319 / 756 / 759 / 756 | 11.0 / 29.0 / 84.5 / 137.6 | 2.82 | 569 (47.3) | 4% |
<!-- END GENERATED: xproc_node -->

One serve process already keeps 2.8 of its 3 cores busy at its peak, about 3.7 ms of CPU per query, because the Rust search runs on the handler threads in parallel; three worker processes add 3% to the peak and use all of their cores. The search is the limit, not the generator (at most 5% of its core in any row of the four runs) and not the process count. The highest tested rate held with a p99 under 50 ms is 592 QPS on one node; the sweep's next step for three processes, 708 to 711 QPS, missed on p99 (108 to 126 ms), so the true boundary lies between the two. One process held 569 in its second run but only 379 in its first, where the 569 row's p99 was 60.1 ms: the boundary moves by a step between repeats. If a cluster scaled linearly, which one machine cannot show and the sharded rows above argue against, the 10k QPS target would take between 15 and 17 such nodes (17 at the tested 592). Of the 11 claims written before the run (`results/xproc_node_prediction.json`), 8 held (`results/xproc_node_outcome.json`); the misses were three processes adding half again to the peak, three processes holding 800 QPS, and the parity check with one client. A first run had transport errors from the generator's stale pooled connections in every open-loop row; a dated addendum records it, and these numbers come from the rerun on the fixed generator.

**One round trip against two.** `bench/coord_ab.py` runs both paths as two arms of the same build (`SE_COORD_ONE_TRIP=1` and `=0`) over NQ split round-robin into 1, 2 and 4 shards, on one GitHub `ubuntu-latest` runner (`AMD EPYC 7763`, 4 vCPUs on 2 cores; shards and coordinator pinned to `--server-cpus 0-2`, the compiled generator to `--client-cpus 3`; `results/coord_ab_nq.json`). For each shard count the shard processes start once, and fresh coordinators run in the order one-trip, two-phase, two-phase, one-trip. Each block first sends every query once untimed, which fills the one-trip cache, and checks 200 queries against one process before its timed rows. A cell is the median of an arm's two blocks. The claims were written before the run (`results/coord_ab_nq_prediction.json`), and all 10 of 10 held (`results/coord_ab_nq_outcome.json`).

<!-- BEGIN GENERATED: coord_ab -->
| Shards (single machine) | Clients | QPS one-trip / two-phase (ratio) | p50 ms one-trip / two-phase | p99 ms one-trip / two-phase | Coordinator CPU ms per query one-trip / two-phase | Coordinator vCPUs busy one-trip / two-phase |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 167 / 134 (1.25) | 5.6 / 6.8 | 15.6 / 17.4 | 1.72 / 2.66 | 0.25 / 0.31 |
| 1 | 8 | 386 / 266 (1.45) | 19.8 / 29.0 | 45.8 / 56.2 | 1.81 / 3.11 | 0.61 / 0.71 |
| 1 | 32 | 328 / 215 (1.52) | 82.0 / 131.0 | 297.0 / 371.2 | 3.23 / 5.23 | 0.92 / 0.98 |
| 2 | 1 | 181 / 129 (1.40) | 5.2 / 7.3 | 12.3 / 14.7 | 2.66 / 4.50 | 0.42 / 0.50 |
| 2 | 8 | 245 / 148 (1.65) | 31.2 / 51.1 | 61.4 / 101.4 | 3.83 / 7.01 | 0.81 / 0.90 |
| 2 | 32 | 222 / 135 (1.65) | 128.2 / 220.3 | 362.3 / 509.7 | 4.57 / 7.95 | 0.88 / 0.93 |
| 4 | 1 | 141 / 94 (1.50) | 6.8 / 10.3 | 12.9 / 16.8 | 4.73 / 8.09 | 0.58 / 0.66 |
| 4 | 8 | 144 / 82 (1.75) | 51.7 / 92.4 | 113.5 / 172.1 | 7.52 / 13.76 | 0.94 / 0.98 |
| 4 | 32 | 124 / 77 (1.60) | 256.7 / 405.9 | 318.4 / 470.3 | 7.31 / 12.74 | 0.78 / 0.85 |
<!-- END GENERATED: coord_ab -->

One round trip is faster in every layout and load measured, with the same results. At 8 clients it serves 1.45, 1.64 and 1.75 times the two-phase QPS over 1, 2 and 4 shards; at one client its p50 is 0.66 to 0.82 of the two-phase p50. In every cell the slower one-trip block beat the faster two-phase block on QPS, p50 and p99, and every block of both arms returned one process's top 10 for all 200 checked queries, up to the order of tied scores. The gain is larger than the prediction's cost model (1.20, 1.34 and 1.49), which took the three server vCPUs as the limit as if they were three cores. They are hyperthreads on the runner's two cores, and one of those cores also runs the generator's vCPU. At 8 clients over 2 and 4 shards the coordinator alone kept 0.81 to 0.98 of a vCPU busy, and the server side stayed under its three vCPUs, though on shared cores that is less headroom than it reads as. So the coordinator, which one-trip cuts to 0.55 of the two-phase CPU per query there, is the likely limit, but the run does not separate it from the shared cores. That one Python process serves on about one vCPU is my reading, not a measurement. Coordinator CPU per query counts each row's warm-up and divides by the timed requests, so it reads high by about the same share in both arms; the ratios stand. This is the best case for one round trip: the queries repeat, so every term was cached after the first pass, and the shards were static, so no generation changed. A stream of new queries pays a statistics fetch for each unseen term, and the cost of falling back after a refresh was not measured. One round trip stays the default; the next step is the coordinator's own CPU.

**Two coordinator processes.** `bench/coord_workers.py` runs the same shards behind one coordinator process and behind two, both on the one-trip path, on another runner of the same kind (`INTEL(R) XEON(R) PLATINUM 8573C`, 4 vCPUs on 2 cores, the same pinning; `results/coord_workers_nq.json`). Blocks run one, two, two and one coordinators. Each coordinator gets its own untimed pass and its own check of 200 queries against one process, and the compiled generator keeps client i on coordinator i mod N. So in the one-client rows both arms send everything to one coordinator, and those rows are a control. The claims were written before the run (`results/coord_workers_nq_prediction.json`), and all 11 of 11 held (`results/coord_workers_nq_outcome.json`).

<!-- BEGIN GENERATED: coord_workers -->
| Shards (single machine) | Clients | QPS one / two coordinators (ratio) | p50 ms one / two | p99 ms one / two | Busiest coordinator vCPUs one / two | Server vCPUs busy one / two (of 3) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 184 / 187 (1.01) | 4.6 / 4.5 | 16.0 / 16.0 | 0.25 / 0.25 | 1.02 / 1.02 |
| 1 | 8 | 400 / 432 (1.08) | 18.9 / 16.8 | 45.2 / 45.7 | 0.59 / 0.32 | 2.61 / 2.83 |
| 1 | 32 | 359 / 413 (1.15) | 75.2 / 73.8 | 262.6 / 170.2 | 0.89 / 0.41 | 2.70 / 2.92 |
| 2 | 1 | 193 / 194 (1.01) | 4.7 / 4.6 | 12.0 / 11.9 | 0.42 / 0.42 | 1.63 / 1.64 |
| 2 | 8 | 265 / 312 (1.18) | 28.9 / 24.7 | 58.0 / 53.1 | 0.80 / 0.41 | 2.54 / 2.88 |
| 2 | 32 | 242 / 276 (1.14) | 118.0 / 106.9 | 332.9 / 264.5 | 0.87 / 0.57 | 2.45 / 2.95 |
| 4 | 1 | 151 / 152 (1.01) | 6.2 / 6.1 | 12.7 / 12.5 | 0.56 / 0.56 | 1.97 / 1.98 |
| 4 | 8 | 159 / 197 (1.23) | 47.2 / 39.9 | 97.7 / 72.6 | 0.92 / 0.52 | 2.42 / 2.87 |
| 4 | 32 | 144 / 182 (1.26) | 219.4 / 169.6 | 267.4 / 322.5 | 0.73 / 0.55 | 2.14 / 2.85 |
<!-- END GENERATED: coord_workers -->

At 8 clients two coordinators serve 1.07, 1.17 and 1.23 times one coordinator's QPS over 1, 2 and 4 shards, with the same results; with one client the arms' QPS are within 1.3% of each other. With 4 shards and 8 clients the busier of two coordinators keeps 0.52 of a vCPU busy, against 0.92 for a lone coordinator, and the server side goes from 2.42 to 2.87 of its three vCPUs. No coordinator is near one vCPU any more, so a single coordinator is no longer the limit; the shared vCPUs, which the coordinators' CPU still counts against, are likely the limit now. The gains at 2 and 4 shards are above the prediction's model, whose costs came from the first A/B's `AMD EPYC 7763`, so the two runs are not compared. One cost: at 4 shards and 32 clients the p99 rose to 1.21 of one coordinator's while QPS rose 1.26 times, and the rows do not say why. On a machine like this, run two coordinator processes per host from 2 shards up; that is a deployment setting, not a code change. The two coordinators still take 36% of the busy server vCPUs at 4 shards and 8 clients, so a compiled coordinator was the next cut, measured below. Only two coordinators were run, and the repeated queries keep every cache warm, as in the first A/B.

**A compiled coordinator.** `crates/coordinator` builds `se-coordinator`, the coordinator compiled with tokio and hyper: the same one-trip path, statistics cache, generations and failover rules as `coordinator.py`. It is tested against the Python coordinator on real shard processes (`tests/test_coord_rs.py`: the same hits, scores digit for digit, and the same answers to a bad `k`, a wrong method or an unknown path) and by its own tests against scriptable fake shards; its differences from the Python coordinator are listed at the top of `crates/coordinator/src/lib.rs`. `bench/coord_rs.py` runs one compiled coordinator on one thread against one and two Python coordinator processes over the same shards, on another runner of the same kind (`Intel(R) Xeon(R) 6975P-C`, 4 vCPUs on 2 cores, with the same pinning; `results/coord_rs_nq.json`). Blocks run one Python, two Python, compiled, compiled, two Python and one Python coordinator, each coordinator with its own untimed pass and its own check of 200 queries against a single process. The claims were written before the run (`results/coord_rs_nq_prediction.json`), and all 15 of 15 held (`results/coord_rs_nq_outcome.json`).

<!-- BEGIN GENERATED: coord_rs -->
| Shards (single machine) | Clients | QPS one Python / two Python / compiled | Compiled over two Python | p50 ms one / two / compiled | p99 ms one / two / compiled | Coordinator CPU ms per query one / two / compiled | Server vCPUs busy one / two / compiled (of 3) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 230 / 228 / 285 | 1.25 | 3.7 / 3.7 / 2.8 | 12.7 / 12.8 / 11.8 | 1.05 / 1.05 / 0.12 | 0.99 / 0.99 / 0.96 |
| 1 | 8 | 523 / 556 / 707 | 1.27 | 14.5 / 13.2 / 10.2 | 34.2 / 34.4 / 30.2 | 1.07 / 1.11 / 0.09 | 2.55 / 2.77 / 2.73 |
| 1 | 32 | 486 / 552 / 740 | 1.34 | 56.8 / 55.4 / 40.9 | 188.3 / 128.9 / 87.4 | 1.69 / 1.40 / 0.07 | 2.71 / 2.90 / 2.82 |
| 2 | 1 | 246 / 243 / 316 | 1.30 | 3.6 / 3.7 / 2.7 | 9.7 / 9.7 / 9.2 | 1.62 / 1.63 / 0.17 | 1.56 / 1.56 / 1.54 |
| 2 | 8 | 347 / 406 / 551 | 1.36 | 22.1 / 19.0 / 13.5 | 44.9 / 40.4 / 32.9 | 2.21 / 1.91 / 0.14 | 2.55 / 2.86 / 2.83 |
| 2 | 32 | 318 / 368 / 572 | 1.55 | 89.9 / 80.6 / 53.7 | 252.5 / 201.3 / 104.8 | 2.69 / 2.84 / 0.12 | 2.48 / 2.95 / 2.89 |
| 4 | 1 | 195 / 193 / 312 | 1.62 | 4.7 / 4.8 / 2.8 | 9.9 / 10.0 / 7.9 | 2.81 / 2.85 / 0.29 | 1.94 / 1.95 / 2.31 |
| 4 | 8 | 214 / 259 / 409 | 1.58 | 35.1 / 30.1 / 18.7 | 73.1 / 57.4 / 39.6 | 4.25 / 3.88 / 0.23 | 2.43 / 2.87 / 2.91 |
| 4 | 32 | 201 / 239 / 425 | 1.78 | 156.8 / 128.7 / 73.8 | 199.4 / 246.9 / 133.6 | 3.60 / 4.46 / 0.19 | 2.17 / 2.85 / 2.93 |
<!-- END GENERATED: coord_rs -->

At 8 clients one compiled coordinator serves 1.27, 1.35 and 1.57 times the QPS of two Python coordinators over 1, 2 and 4 shards, and at 4 shards 1.90 times one Python coordinator's, with the same results. In every 8- and 32-client cell the slower compiled block beat the faster block of either Python arm. At 4 shards and 8 clients the compiled coordinator keeps 0.10 of a vCPU busy, against 1.00 for two Python coordinators together, and the shards take up what it gives back: 2.82 vCPUs against 1.87. The shards now hold 97% of the busy server vCPUs, so the next cut is on the shard side. With one client the p50 falls to 0.77, 0.75 and 0.60 of one Python coordinator's, less than the prediction's model at 2 and 4 shards, which put all of the Python coordinator's CPU on a query's path. At 4 shards and 32 clients two Python coordinators again raised the p99 above one's, to 1.24 times, while the compiled coordinator's p99 there was 0.54 of theirs. On a machine like this, run `se-coordinator` in place of two Python coordinator processes; `coordinator.py` stays as the reference it is tested against. This runner's CPU differs from the earlier runs', so compare arms within a run, not QPS across runs. As before, the repeated queries keep every cache warm: statistics fetches, stale generations and failover are covered by tests, not timed here.

**A compiled shard server.** With the coordinator compiled, the shards held almost all of the busy server vCPUs, and each Python shard request pays uvicorn, FastAPI and pydantic around a search that runs in Rust. `crates/shard` builds `se-shard`: a serve process that holds only a lexical index, compiled with tokio and hyper over the same index file and the same searchcore calls. Its `/health`, `/stats` and `/search` answer as serve's do, byte for byte (`tests/test_shard_bin.py` compares the two on the same index files, through both coordinators, and on about 90 odd requests); its differences on inputs no coordinator sends are listed at the top of `crates/shard/src/lib.rs`, and it refuses to start with any setting it does not serve (snippets, the live index, dense vectors, clicks, spelling, autocomplete, the public mode). `bench/shard_rs.py` runs one `se-coordinator` on one thread in front of serve shards or `se-shard` shards (3 search threads each), blocks serve, se-shard, se-shard, serve with fresh shards and coordinator each, on another runner of the same kind (`AMD EPYC 7763`; 4 vCPUs, 2 cores; shards and coordinator pinned as before; `results/shard_rs_nq.json`). Shard CPU per query is the server side's CPU less the coordinator's, over the queries the coordinator handled. The claims were written before the run (`results/shard_rs_nq_prediction.json`), and 13 of 16 held (`results/shard_rs_nq_outcome.json`).

<!-- BEGIN GENERATED: shard_rs -->
| Shards (single machine) | Clients | QPS serve / se-shard | se-shard over serve | p50 ms serve / se-shard | p99 ms serve / se-shard | Shard CPU ms per query serve / se-shard | se-shard over serve (CPU) | Server vCPUs busy serve / se-shard (of 3) | Server vCPUs for 10,000 q/s serve / se-shard |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 235 / 274 | 1.16 | 3.6 / 3.0 | 14.0 / 13.5 | 4.11 / 3.48 | 0.85 | 1.00 / 0.98 | 42.5 / 35.9 |
| 1 | 8 | 541 / 649 | 1.20 | 13.3 / 11.5 | 40.5 / 28.6 | 5.03 / 4.38 | 0.87 | 2.79 / 2.92 | 51.6 / 45.0 |
| 1 | 32 | 557 / 653 | 1.17 | 54.6 / 48.3 | 111.3 / 70.5 | 4.98 / 4.39 | 0.88 | 2.83 / 2.95 | 50.9 / 45.2 |
| 2 | 1 | 280 / 349 | 1.25 | 3.1 / 2.3 | 10.5 / 9.8 | 5.74 / 4.78 | 0.83 | 1.66 / 1.74 | 59.5 / 49.7 |
| 2 | 8 | 425 / 544 | 1.28 | 17.3 / 13.9 | 44.2 / 34.0 | 6.52 / 5.27 | 0.81 | 2.86 / 2.96 | 67.3 / 54.4 |
| 2 | 32 | 429 / 539 | 1.26 | 72.6 / 58.2 | 133.7 / 90.1 | 6.57 / 5.31 | 0.81 | 2.90 / 2.97 | 67.7 / 55.2 |
| 4 | 1 | 251 / 328 | 1.31 | 3.6 / 2.7 | 9.7 / 8.7 | 8.90 / 6.16 | 0.69 | 2.33 / 2.13 | 92.8 / 64.8 |
| 4 | 8 | 312 / 435 | 1.39 | 24.6 / 17.3 | 51.2 / 40.0 | 8.99 / 6.53 | 0.73 | 2.91 / 2.95 | 93.2 / 67.8 |
| 4 | 32 | 307 / 430 | 1.40 | 102.8 / 72.9 | 180.4 / 115.4 | 9.22 / 6.54 | 0.71 | 2.94 / 2.96 | 95.6 / 68.8 |
<!-- END GENERATED: shard_rs -->

At 8 clients `se-shard` uses 0.87, 0.81 and 0.73 of serve's shard CPU per query over 1, 2 and 4 shards and serves 1.19, 1.27 and 1.39 times its QPS, with the same results. The saving is near constant, 0.65, 0.62 and 0.61 ms a shard request, so it grows with the shards a query fans out to. At 4 shards and 8 clients the p99 falls from 51.2 to 40.0 ms. Two claims missed by a little (0.726 against 0.70 for CPU, 1.394 against 1.40 for QPS), and the vCPUs for 10,000 queries a second came out at 67.8 against a bound of 65, because serve's shards on this CPU needed 93.2 where the prediction's basis, on another CPU, had 71.2. Searched in-process on one idle vCPU, 4 shards cost 1.39 times one shard's search, so on one host fewer shards are cheaper per query: at 1 shard `se-shard` puts 10,000 queries a second at 45.0 server vCPUs. Run `se-shard` for shard processes that serve only a lexical index; serve stays the reference and the server for every other mode. A perf profile of `se-shard` under load comes next, to split what its shards spend beyond the search (1.90 ms a query at 4 shards) between the server and a search slowed by shared hyperthreads. This is still one 4-vCPU machine and a 2.68M-document index, so the Targets row stays not claimed.

**Where a shard's CPU goes.** `bench/shard_prof.py` runs the `se-shard` side of the setup above (one `se-coordinator` on one thread, `se-shard` shards with 3 search threads, pinned as before) at 1 and 4 shards, two blocks each, and samples the shard processes with `perf record` while the load runs, with `perf stat` counting their context switches. Samples go to groups by the crate of their function (`searchcore` is the search; inlined code counts as the function it was inlined into), and a group's ms per shard request is its share of the samples times the shard CPU per request of a timed window without perf. The search's in-process cost, each shard searched on one idle vCPU with the summed statistics a loaded shard scores with, is the baseline. One runner (`AMD EPYC 9V45`: 4 vCPUs over 2 cores; `results/shard_prof_nq.json`); 14 of 15 claims written before the run held (`results/shard_prof_nq_prediction.json`, `results/shard_prof_nq_outcome.json`).

<!-- BEGIN GENERATED: shard_prof -->
| Shards (single machine) | Clients | Shard CPU ms per shard request | Search ms | Outside the search ms | Search share | Search over in-process | Kernel ms | Context switches per request |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 3.479 | 3.429 | 0.050 | 0.986 | 0.93 | 0.021 | 3.02 |
| 1 | 8 | 3.753 | 3.708 | 0.045 | 0.988 | 1.01 | 0.016 | 3.73 |
| 4 | 1 | 1.443 | 1.366 | 0.077 | 0.947 | 1.42 | 0.024 | 3.60 |
| 4 | 8 | 1.425 | 1.358 | 0.068 | 0.952 | 1.41 | 0.021 | 2.65 |
<!-- END GENERATED: shard_prof -->

The server is not where a shard's CPU goes: at 8 clients the search takes 0.988 of it at 1 shard and 0.952 at 4, and everything else, HTTP, JSON, the runtime, the allocator and the kernel together, costs 0.045 and 0.068 ms a shard request. At 4 shards the search itself costs 1.42 times its in-process cost with one client and 1.41 with eight, so it is the four shard searches running side by side on 3 vCPUs that cost more, not the load; at 1 shard the loaded search is level with its in-process cost within the windows' spread, which missed the one claim that expected 8 clients to slow it (1.007 against 1.15; the basis came from another CPU). The runner counts no cycles or cache misses, so this run does not split the 4-shard excess between the caches, the shared hyperthreads and the shards moving between CPUs (1.06 moves a shard request with one client). The next step is placement: how a host's shard processes share its cores, measured against free placement; nothing in `se-shard`'s server path is worth a change now.

**How a host's shards share its cores.** `bench/shard_place.py` runs the same layouts under four placements of the shard processes: `free` (vCPUs 0-2, 3 search threads each, as above), `t1` (the same vCPUs, 1 thread each), `core` (vCPUs 0 and 2, one hyperthread of each core) and `one` (vCPU 0 alone, so no two shard searches run at once), with the coordinator and the generator on vCPU 3 in every arm. The arms run forward then back per layout with fresh processes, every block exact and every shard on its arm's CPUs and threads; an in-process stage searches the shards by shard and by query with the summed statistics. One runner (`AMD EPYC 9V74`, `results/shard_place_nq.json`); 12 of 16 claims written before the run held (`results/shard_place_nq_prediction.json`, `results/shard_place_nq_outcome.json`).

<!-- BEGIN GENERATED: shard_place -->
| Shards (single machine) | Clients | Arm | Shard vCPUs | Search threads per shard | Shard CPU ms per query | Over free | q/s | Over free | p99 ms |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | free | 0-2 | 3 | 4.92 | 1.00 | 198 | 1.00 | 18.7 |
| 1 | 1 | t1 | 0-2 | 1 | 5.23 | 1.06 | 188 | 0.95 | 19.8 |
| 1 | 1 | core | 0,2 | 3 | 6.13 | 1.25 | 158 | 0.80 | 22.5 |
| 1 | 1 | one | 0 | 3 | 5.59 | 1.14 | 172 | 0.87 | 21.6 |
| 1 | 8 | free | 0-2 | 3 | 5.62 | 1.00 | 523 | 1.00 | 33.3 |
| 1 | 8 | t1 | 0-2 | 1 | 5.17 | 0.92 | 198 | 0.38 | 75.4 |
| 1 | 8 | core | 0,2 | 3 | 5.81 | 1.03 | 343 | 0.66 | 52.6 |
| 1 | 8 | one | 0 | 3 | 5.83 | 1.04 | 171 | 0.33 | 103.5 |
| 4 | 1 | free | 0-2 | 3 | 9.00 | 1.00 | 235 | 1.00 | 11.5 |
| 4 | 1 | t1 | 0-2 | 1 | 8.94 | 0.99 | 238 | 1.01 | 11.5 |
| 4 | 1 | core | 0,2 | 3 | 7.60 | 0.85 | 228 | 0.97 | 12.5 |
| 4 | 1 | one | 0 | 3 | 7.77 | 0.86 | 125 | 0.53 | 23.2 |
| 4 | 8 | free | 0-2 | 3 | 9.08 | 1.00 | 329 | 1.00 | 51.4 |
| 4 | 8 | t1 | 0-2 | 1 | 8.78 | 0.97 | 326 | 0.99 | 47.1 |
| 4 | 8 | core | 0,2 | 3 | 7.67 | 0.85 | 264 | 0.80 | 61.4 |
| 4 | 8 | one | 0 | 3 | 7.96 | 0.88 | 126 | 0.38 | 128.8 |
<!-- END GENERATED: shard_place -->

The split is real work: with the four shard searches never running at once (`one`), the 4-shard layout still cost 1.40 times the 1-shard layout's CPU per query with one client, close to the 1.31 times the MaxScore steps it takes, an exact count (each quarter's k-th score rises more slowly); with `free` placement it cost 1.83 times. Placement moved the cost by about the size of this runner's drift: the same arm's two blocks differed by more than a quarter in one cell, so `core`'s 0.845 of `free`'s CPU per query, on two vCPUs and at 0.80 of its q/s, is not resolved, and no placement change is recommended from this run. One search thread per shard serves 4 shards as well as three (0.99 of the q/s) and caps 1 shard at 0.38. The next lever is in the search across shards: each shard's top-k bound starting from what the other shards have already reached.

**Cross-shard pruning: each shard's threshold from a floor.** `bench/shard_floor.py` searches the same NQ layouts in process (one thread, the summed statistics) with each shard's MaxScore threshold starting at a floor, a lower bound on the collection's k-th score (`Bm25Params::floor`), under four arms: none (`indep`), the term floor (`term`: each query term's k-th best one-term score pooled over the shards, the highest over the terms, which a coordinator could cache per term), sequential shards (`seq`: each from the k-th score the shards before it returned) and the layout's own k-th score (`oracle`, the ceiling). Steps are exact counts; CPU is timed with every arm run twice per query in a rotated order, plus an A/A arm. One runner (`AMD EPYC 7763`, `results/shard_floor_nq.json`); 12 of 14 claims written before the run held (`results/shard_floor_nq_prediction.json`, `results/shard_floor_nq_outcome.json`).

<!-- BEGIN GENERATED: shard_floor -->
| Shards (in process, summed statistics) | Floor | Steps per query (exact) | Over no floor | Over 1 shard, no floor | Share of the split's excess removed | CPU over no floor |
|---:|---|---:|---:|---:|---:|---:|
| 1 | indep | 81,152 | 1.000 | 1.000 |  | 1.000 |
| 1 | term | 80,513 | 0.992 | 0.992 |  | 0.990 |
| 1 | oracle | 71,440 | 0.880 | 0.880 |  | 0.866 |
| 4 | indep | 106,305 | 1.000 | 1.310 |  | 1.000 |
| 4 | term | 103,761 | 0.976 | 1.279 | 0.10 | 0.974 |
| 4 | seq | 87,381 | 0.822 | 1.077 | 0.75 | 0.811 |
| 4 | oracle | 70,513 | 0.663 | 0.869 | 1.42 | 0.648 |
| 8 | indep | 121,959 | 1.000 | 1.503 |  | not timed |
| 8 | term | 116,873 | 0.958 | 1.440 | 0.12 | not timed |
| 8 | seq | 86,936 | 0.713 | 1.071 | 0.86 | not timed |
| 8 | oracle | 69,849 | 0.573 | 0.861 | 1.28 | not timed |
<!-- END GENERATED: shard_floor -->

Every floored top k was the same as without a floor. With the oracle floor, 4 shards took 0.869 of one unfloored index's steps and 0.648 of the unfloored 4-shard CPU per query, so the split's excess is the threshold's warm-up, paid once per shard. The deployable term floor removed 0.10 of the excess at 0.974 of the CPU, under the quarter predicted: it halved the documents scored in full, but MaxScore's steps fall only when a list leaves the essential set, and a one-term floor rarely gets there. Sequential shards removed 0.75 of the excess at 0.811 of the CPU, at the price of a second round. The term floor is not served; the next step is a two-round protocol (one shard first, its k-th score the others' floor), measured served before it is recommended.

**Two rounds: one shard first.** `bench/shard_lead.py` runs that protocol in the same harness: shard 0 searches with no floor, then every other shard from shard 0's k-th score (`lead`), beside no floor, sequential shards and the oracle. Rounds cost latency, which one thread cannot time, so each run also records the CPU on its critical path: the slowest shard's per round, summed over rounds. Same runner type, a different CPU (`Intel Xeon 6975P-C`, `results/shard_lead_nq.json`); 11 of 11 claims written before the run held (`results/shard_lead_nq_prediction.json`, `results/shard_lead_nq_outcome.json`).

<!-- BEGIN GENERATED: shard_lead -->
| Shards (in process, summed statistics) | Arm | Rounds | Steps per query (exact) | Share of the split's excess removed | CPU over no floor | Critical-path CPU over no floor |
|---:|---|---:|---:|---:|---:|---:|
| 4 | indep | 1 | 106,305 |  | 1.000 | 1.00 |
| 4 | lead | 2 | 93,762 | 0.50 | 0.855 | 1.72 |
| 4 | seq | S | 87,381 | 0.75 | 0.793 | 2.99 |
| 4 | oracle | 1 (not deployable) | 70,513 | 1.42 | 0.623 | 0.61 |
| 8 | indep | 1 | 121,959 |  | 1.000 | 1.00 |
| 8 | lead | 2 | 104,334 | 0.43 | 0.824 | 1.70 |
| 8 | seq | S | 86,936 | 0.86 | 0.681 | 5.02 |
| 8 | oracle | 1 (not deployable) | 69,849 | 1.28 | 0.535 | 0.53 |
<!-- END GENERATED: shard_lead -->

Two rounds removed about half of the 4-shard excess (0.49) at 0.855 of the CPU per query, and 0.43 at 8 shards at 0.824, with every top k unchanged; the price is a critical path 1.72 times the unfloored one at 4 shards, before the second round's network trip. A loaded server could spend the saved CPU on other queries, and a lone query waits longer, so the next step is the two rounds in `se-shard` and `se-coordinator` behind a flag, measured served: loaded q/s against one-client p50 and p99.

**Two rounds served.** `se-shard` takes `floor=` on `/search`, and `se-coordinator` with `SE_COORD_LEAD=1` asks shard 0 first and gives the other shards its k-th score as their floor. `bench/lead_served.py` runs one round against two over the same `se-shard` shards, blocks alternating, and checks each block's answers against one process and against the other arm's coordinator, digit for digit. Run on an Intel Xeon 6975P-C runner as above (`results/lead_served_nq.json`); 14 of 14 claims written before the run held (`results/lead_served_nq_prediction.json`, `results/lead_served_nq_outcome.json`).

<!-- BEGIN GENERATED: lead_served -->
| Shards (se-shard, one host) | Clients | Arm | q/s | p50 ms | p99 ms | Shard CPU ms per query | Coordinator CPU ms per query | Server vCPUs busy |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 1 | one round | 416 | 2.07 | 7.03 | 4.78 | 0.232 | 2.09 |
| 4 | 1 | two rounds | 372 | 2.27 | 8.55 | 3.99 | 0.237 | 1.57 |
| 4 | 1 | two over one | 0.893 | 1.096 | 1.216 | 0.833 | 1.022 |  |
| 4 | 8 | one round | 585 | 12.67 | 30.08 | 4.87 | 0.187 | 2.96 |
| 4 | 8 | two rounds | 661 | 10.81 | 31.57 | 4.21 | 0.212 | 2.92 |
| 4 | 8 | two over one | 1.129 | 0.854 | 1.050 | 0.864 | 1.136 |  |
| 8 | 1 | one round | 349 | 2.55 | 7.82 | 6.22 | 0.380 | 2.30 |
| 8 | 1 | two rounds | 352 | 2.49 | 7.97 | 5.16 | 0.382 | 1.95 |
| 8 | 1 | two over one | 1.008 | 0.978 | 1.019 | 0.830 | 1.005 |  |
| 8 | 8 | one round | 451 | 16.56 | 40.69 | 6.17 | 0.314 | 2.93 |
| 8 | 8 | two rounds | 523 | 14.64 | 32.28 | 5.20 | 0.320 | 2.89 |
| 8 | 8 | two over one | 1.161 | 0.884 | 0.793 | 0.842 | 1.020 |  |
<!-- END GENERATED: lead_served -->

With the shards saturated at eight clients, two rounds served 1.12 times the q/s at four shards and 1.16 times at eight, at 0.864 and 0.842 of the shard CPU per query. A single client's p50 rose 1.10 times at four shards and not at eight (0.98): one round already runs more searches at once than the host has vCPUs, so most of the second round's wait was already being paid. `SE_COORD_LEAD=1` is recommended for hosts whose `se-shard` shards are CPU-bound under load; it stays off by default, and `coordinator.py` has no such switch.

### Click logging and interleaving

Online evaluation infrastructure for the learning-to-rank row: `/search?interleave=bm25,hybrid` merges two rankers' lists by team draft and tags each result with its team, `POST /click` records clicks against the returned `query_id`, and `/interleaving` reports wins per ranker with a 95% confidence interval (`SE_CLICK_LOG` turns it on; the log is JSONL with no user identifiers). Before any real traffic exists, the harness is checked with simulated users on SciFact: ranker A is our BM25, ranker B is the same index with length normalisation off (`b = 0`), a known worse ranker (nDCG@10 0.6777 against 0.6655, a gap of 1.22 points). Users follow a cascade click model over the qrels: click a relevant result with probability 0.7, stop after a click with probability 0.5, never click a non-relevant one. Impressions and clicks go through the same `ClickLog` the server writes. Behind flags that are off by default the server also closes the loop for a click-trained ranker: `SE_FAIRPAIRS` shows plain searches in FairPairs order and logs each presentation with its features, `python -m search_engine.ltr train` fits the ranker from that log alone, and `SE_LTR_MODEL` serves it as mode `ltr` (also in `interleave=ltr,bm25`, reloaded by `POST /ltr/reload`); its test with simulated users has run over HTTP: 15 of 15 claims held ("Served over HTTP", below).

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

### A click-trained ranker against the offline BM25, simulated users

The ranker in `ltr.py` is a linear model over seven features (BM25 score and rank, the `b = 0` rank, title overlap, length, and with dense features the bi-encoder's cosine and rank), trained on clicks and tested by team-draft interleaving against the offline BM25 on held-out queries. The users are simulated from the BEIR qrels with the cascade model above plus misclicks (a non-relevant result is clicked with probability 0.05), 5,000 in training and 5,000 in the test, over five seeds; a null control interleaves the offline ranker with itself over the same test traffic. The first pair rule, a click preferred to every unclicked result above it, trained a ranker that lists its pool almost bottom-up: on one ranker's own log every such pair prefers the lower result. It is kept as a negative arm, and training uses FairPairs (Radlinski and Joachims, 2006): the log shows the offline top 10 with neighbours swapped at random, so a vote cannot come from position. The prediction (`results/ltr_sim_prediction.json`) went to GitHub ahead of the run; one runner (`AMD EPYC 7763`, offload 49965593254) scored 15 of 17 claims held (`results/ltr_sim_outcome.json`).

<!-- BEGIN GENERATED: ltr_sim -->
| Dataset | Features | Training pairs | Seeds | Win rate against offline BM25, median (lowest to highest seed) | Seeds whose by-query 95% interval is above / below 0.5 | nDCG@10 offline / click-trained (median) |
|---|---|---|---:|---:|---:|---:|
| scifact | lexical | FairPairs | 5 | 0.501 (0.486 to 0.505) | 0 / 0 | 0.6777 / 0.6767 |
| scifact | lexical | skip-above (negative arm) | 5 | 0.160 (0.146 to 0.161) | 0 / 5 | 0.6777 / 0.0015 |
| scifact | dense | FairPairs | 5 | 0.541 (0.531 to 0.547) | 5 / 0 | 0.6777 / 0.7271 |
| scifact | dense | skip-above (negative arm) | 5 | 0.173 (0.170 to 0.179) | 0 / 5 | 0.6777 / 0.0238 |
| nfcorpus | lexical | FairPairs | 5 | 0.500 (0.490 to 0.524) | 1 / 0 | 0.3206 / 0.3215 |
| nfcorpus | lexical | skip-above (negative arm) | 5 | 0.241 (0.233 to 0.252) | 0 / 5 | 0.3206 / 0.1163 |
| nfcorpus | dense | FairPairs | 5 | 0.595 (0.572 to 0.605) | 5 / 0 | 0.3206 / 0.3636 |
| nfcorpus | dense | skip-above (negative arm) | 5 | 0.280 (0.257 to 0.313) | 0 / 5 | 0.3206 / 0.0779 |
| fiqa | lexical | FairPairs | 5 | 0.514 (0.476 to 0.521) | 1 / 0 | 0.2353 / 0.2412 |
| fiqa | lexical | skip-above (negative arm) | 5 | 0.271 (0.249 to 0.282) | 0 / 5 | 0.2353 / 0.0008 |
| scifact | n/a | null control: offline against itself | 5 | 0.505 (0.499 to 0.507) | 0 excluded 0.5 (interval over impressions) | n/a |
| nfcorpus | n/a | null control: offline against itself | 5 | 0.499 (0.491 to 0.507) | 0 excluded 0.5 (interval over impressions) | n/a |
| fiqa | n/a | null control: offline against itself | 5 | 0.503 (0.489 to 0.510) | 0 excluded 0.5 (interval over impressions) | n/a |
<!-- END GENERATED: ltr_sim -->

Reading: with dense features the click-trained ranker wins on both datasets in every seed, but it clears 55% only on NFCorpus, so the bar is not met. The roadmap's 55% is about real clicks, and this run does not claim it: misclicks pull a simulated win rate toward one half, and the next step is the FairPairs order in the serving path behind a flag. The null control stays at one half and no null run's interval excludes it, so the harness itself shows no lean. With lexical features alone the trained ranker stays at its teacher; it has no evidence the offline ranker lacks. SciFact gained more nDCG@10 than NFCorpus but won fewer impressions, against the prediction, and this run does not say why. Script: `uv run python -m search_engine.bench.ltr_sim scifact nfcorpus fiqa --dense scifact nfcorpus` (with `uv sync --group bench`); `python -m search_engine.bench.ltr_sim outcome ltr_sim` scores it.

**Served over HTTP.** `bench/ltr_served.py` runs the same experiment through real `serve` processes. For each dataset and seed, two servers show the offline top 10 to the simulated users, one with neighbours swapped at random (`SE_FAIRPAIRS=1`) and one as ranked (`SE_FAIRPAIRS=unswapped`, the skip-above arm), and log what they showed and what was clicked. A model is trained from each server's own click log (`python -m search_engine.ltr train`), and three fresh servers then interleave against the offline BM25: the offline ranker with itself (the null control), the FairPairs model and the skip-above model (`SE_LTR_MODEL`, `interleave=ltr,bm25`). The qrels that drive the simulated users stay in the harness: the servers and the trainer see only shown lists and clicks, and a test retrains with the qrels deleted and gets the same weights. Dense features, 5,000 training and 5,000 test simulated users per phase, five seeds, SciFact and NFCorpus on one GitHub runner each. The 15 claims were frozen before the run (`results/ltr_served_prediction.json`, with a dated addendum that lengthens the job limit and changes no claim), and all 15 held (`results/ltr_served_outcome.json`, scored against the reviewed commit, which both jobs recorded). The FairPairs model's median win rate was 0.580 on NFCorpus and 0.545 on SciFact, 0.0138 and 0.0048 from the in-process medians above against frozen bounds of 0.0326 and 0.0159, and in 9 of its 10 runs the by-query interval lay above one half. Its median nDCG@10 gain over the served offline ranker was at least 0.041 on each dataset; the lowest single run gained 0.039. The null control's median stayed within 0.0024 of one half, and 2 of its 10 runs had an interval that excluded one half, the most the prediction allowed. The skip-above model lost on both datasets (medians 0.280 and 0.173). All 507,825 requests got a 200, every test server served the trained file, and the first seed rerun in process gave the same click and vote counts and weights. So the served path reproduces the simulation. The 55% bar in the roadmap is about real clicks and stays unclaimed: with simulated users NFCorpus clears it and SciFact does not. Limits: simulated users from the qrels, not real traffic; the harness sends one request at a time, so concurrent logging is not exercised; the two jobs ran on different CPUs (`AMD EPYC 9V74` and `AMD EPYC 9V45`), which no claim reads, since nothing here is timed.

## Demo

Live page: **https://saviturswarup.com/search-engine/** (GitHub Pages, built by `.github/workflows/pages.yml` from `docs/` plus the committed `results/*.json`; `scripts/build_site.py` assembles it).

`docs/index.html` is a static page with search, autocomplete, spelling correction, cited answers and click logging, calling the API over HTTPS. The API runs on this Mac at a fixed Tailscale Funnel URL, `https://nanoserve.tail0904da.ts.net:8443` (free, no DNS change, up only when the laptop is), with a free Cloudflare quick tunnel (random hostname, rate-limited when many are opened) as the fallback while the Funnel does not answer. If neither comes up, the API keeps running: the script keeps retrying the quick tunnel, with no cap on attempts, and probes the Funnel between attempts, and the first that answers is published. The page finds the API through `?api=https://...`, else `docs/api.json` (written by the tunnel script while the API is reachable, empty otherwise). When no API is configured or the configured one does not answer its health check, the page shows a "Live demo offline" notice and searches recorded from the BM25 index over the first 100k arXiv `cs.*` abstracts (`results/demo_examples.json`, written by `uv run python -m search_engine.bench.demo_examples`), labelled as recorded. Below the search box it renders the measured-results tables at load time from the same `results/*.json` files as the README, each with a link to its file; `tests/test_site.py` fails if the page's HTML carries any number or its script any numeric literal outside a short list of UI constants.

The arXiv snapshot used here has far fewer `cs.*`-primary papers than the demo's target size, so the demo corpus puts every `cs.*`-primary paper first and fills up to the target size with the rest of arXiv (`--fill-other`); the benchmarks above use `cs.*` papers only.

```bash
uv run python -m search_engine.bench.build_demo --n 2000000 --fill-other --out data/demo   # BM25, speller, autocomplete, snippets
scripts/demo-tunnel.sh --dir data/demo            # API + Funnel (or a quick tunnel); prints the public URL, writes docs/api.json
scripts/demo-tunnel.sh --dir data/demo --publish  # same, and pushes docs/api.json so the Pages site follows
```

The Funnel is set up once, outside the script, and survives restarts:

```bash
tailscale funnel --bg --https=8443 http://127.0.0.1:8000   # on
tailscale funnel --https=8443 off                          # off; the script then uses quick tunnels
```

After a network change, if the Funnel stops answering from outside, run `launchctl kickstart -k gui/$UID/com.nanoserve.tailscaled` (this Mac's tailscaled runs as that LaunchAgent). `DEMO_FUNNEL_URL=` (empty) runs on quick tunnels only.

The tunnel script runs the API in public mode (`SE_PUBLIC=1`): only health, search, autocomplete, spelling correction and click logging answer; index writes, `/answer` (it would load a language model on the laptop), `/stats`, `/interleaving` and the API docs are not found; query length and `k` are capped, each client is rate-limited (keyed by the live front's own header: `CF-Connecting-IP` behind the quick tunnel, and behind the Funnel the `X-Forwarded-For` that tailscaled sets on requests it marks `Tailscale-Funnel-Request`; the script tells the API which front is live, so a header a client writes through the other front is not trusted), the click log has a size cap, and only the advertised interleaving pair runs (`tests/test_serve.py`). The page hides the answer option when `/health` reports answers off.

Papers the crawler adds keep their titles and abstracts in the live directory's `crawl_docs.jsonl`, appended only while the server holds the directory's lock and loaded when it starts, so after a restart they still show with a title and snippet (before, they came back as bare ids); a line left half-written by a crash is skipped with a warning, and a merge rewrites the file to the documents still in the index.

A dense index (`dense.hnsw` + `dense_ids.json` in the same directory) adds the dense and hybrid modes and turns on the `bm25,hybrid` interleaving experiment. Verified locally in a browser on a small build: search with spelling correction, autocomplete, interleaved results with a click recorded and counted by `/interleaving`, the cited-answer box (with a scripted stand-in model) and the "not reachable" message. The published page was checked the same way in offline mode and against a local API. The full BM25 demo build (1,999,486 documents: index, speller, autocomplete and snippets, `results/demo_build.json`) is done, and so are its embeddings for the dense and hybrid modes (`results/demo_dense_build.json`).

### Demo latency

`search_engine.bench.load` drives the API over HTTP on this Mac with SciDocs queries (paper titles, the corpus's domain) against the 2M-document BM25 index, `k = 10`, 30 s per concurrency level, in a timing window with the other sessions paused (the GIL-released rows are a rerun with no other session's builds running, but not fully quiet: the 1-minute load was 2.88 when it started, over the protocol's 2.5 gate, swap held 5.4 GB, and this session's own Kaggle CLI call was using half a core; `box_at_start` in the results file). It is one client machine talking to the API on the same Mac, BM25 only, not through the tunnel. The first measurement showed throughput flat at every concurrency: the single-query search binding held Python's GIL while it searched, so FastAPI's worker threads took turns. It now releases the GIL like the batch call does (`crates/py/src/lib.rs`, BM25 and HNSW), and the same harness was run again.

<!-- BEGIN GENERATED: demo_load -->
| Server | Clients | QPS | p50 / p99 ms, client | p99 ms, server | Errors |
|---|---:|---:|---:|---:|---:|
| GIL held | 1 | 105 | 8.3 / 29.6 | 28.8 | 0 |
| GIL held | 8 | 109 | 73.3 / 115.9 | 56.9 | 0 |
| GIL held | 32 | 105 | 301.0 / 550.6 | 119.2 | 0 |
| GIL released | 1 | 106 | 8.2 / 28.8 | 28.0 | 0 |
| GIL released | 8 | 578 | 12.2 / 39.5 | 37.2 | 0 |
| GIL released | 32 | 374 | 52.1 / 409.1 | 30.9 | 0 |
<!-- END GENERATED: demo_load -->

With one client, p99 is 28.8 ms end to end, so **the quarter's target (demo p99 under 100 ms) was met for BM25**, which is all the demo served until hybrid went live; the next section has the demo as it is served now, warm on one server, and the one after it an earlier run with two servers resident, which missed it. With 8 concurrent clients the fixed server does 578 QPS at a p99 of 39.5 ms, against 109 QPS and 115.9 ms before; the GIL-held baseline ran while another session's compaction kept most of a core busy, so that comparison is not like for like. At 32 clients the server's own p99 stays at 30.9 ms while the client p99 climbs to 409.1 ms, which is consistent with queueing in the single uvicorn process rather than slow search.

### Demo latency with the torch encoder: one server, warm

In the latest run the same harness ran against one API with the public demo's configuration of that day, the torch encoder (the demo has served the ONNX encoder since; see "Demo latency at 32 clients"), public mode off (so its per-client rate limit would not throttle the load client) and a scratch click log, with the public demo stopped so that only one server held memory. The prediction was committed before any timed run (`results/demo_load_r3_prediction.json`), and a dated addendum before the run that produced these numbers (`results/demo_load_r3_prediction_addendum_2026_12_12.json`). The run stops at any swap-out, or at 256 MB of swap growth, after it takes the HARD lock. With about 7 GB of swap already in use on the machine, that rule stopped three attempts before any timed request was kept, one of them 24 s into a cold pass that was reading the 3.34 GB vector index from disk. So the cold-start claim is scored "not measured", and the runs below are warm: one untimed pass of the SciDocs queries in each mode, then 60 s without a swap-out, then the timed windows. Of the prediction's 7 claims, 6 held (2 of them flagged, below) and 1 was not measured (`results/demo_load_r3_outcome.json`).

<!-- BEGIN GENERATED: demo_load_r3 -->
| Run | Clients | QPS | p50 / p90 / p99 ms, client | p99 ms, server | Swap-ins | Swap-outs | Page-ins (thousands) | Swap-affected | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| interleaved bm25 + hybrid | 1 | 77 | 10.7 / 18.8 / 50.1 | 49.0 | 67 | 0 | 91 | no | 0 |
| interleaved bm25 + hybrid | 8 | 141 | 55.4 / 63.7 / 82.3 | 78.1 | 159 | 0 | 35 | no | 0 |
| interleaved bm25 + hybrid | 32 | 134 | 236.0 / 262.7 / 329.3 | 313.1 | 60 | 0 | 34 | no | 0 |
| hybrid | 1 | 98 | 9.5 / 13.3 / 20.1 | 18.8 | 3,232 | 0 | 22 | yes | 0 |
| hybrid | 8 | 156 | 50.8 / 56.9 / 64.4 | 60.9 | 179 | 0 | 20 | no | 0 |
| hybrid | 32 | 143 | 220.3 / 244.6 / 283.0 | 266.5 | 203 | 0 | 28 | no | 0 |
| bm25 | 1 | 439 | 1.9 / 3.9 / 7.3 | 6.5 | 119 | 0 | 14 | no | 0 |
| bm25 | 8 | 1,575 | 4.7 / 7.4 / 11.3 | 7.8 | 40 | 0 | 4 | no | 0 |
| bm25 | 32 | 802 | 26.1 / 89.6 / 196.3 | 7.2 | 108 | 0 | 10 | no | 0 |
<!-- END GENERATED: demo_load_r3 -->

**The page's request meets the target warm: with one client, the interleaved BM25 + hybrid request has a p50 of 10.7 ms and a p99 of 50.1 ms, against 100 ms.** That is the request the public page sends. Hybrid alone at one client measured a p99 of 20.0 ms, but its window recorded 3,232 swap-ins (about 50 MB), so it is flagged and not quoted as the result. BM25 alone at one client has a p99 of 7.3 ms, and hybrid at 8 clients serves 0.10 of BM25's queries per second.

**Swap.** All nine windows recorded no swap-outs, and swap used fell by 56 MB over the timed runs. Every window recorded some swap-ins; the counters are machine-wide, so they cannot be pinned on the server. A window is flagged swap-affected if it recorded a swap-out or more than 250 swap-ins (about 4 MB). That threshold was set after seeing the data, conservatively against the idle machine's rate measured the same day (about 2,466 swap-ins per 30 s window). Under a strict rule of no swap-ins at all, every window is flagged; the raw counts are in the table.

**What this does not show.** A cold start is not measured in this run, because on this machine at its present swap a cold pass trips the abort every time. Against the earlier run below (hybrid p99 196.3 ms with two servers resident and swap growing), this window had one server, a warm-up pass and no swap growth, so the difference is consistent with memory pressure but does not isolate any one cause. With 32 clients the BM25 client p99 (196.2 ms) is far above the server's (7.2 ms): that time is spent outside the search call. It is one run, in one window.

**Process priority (a note added after the run, `results/run_priority_note_2026_12_13.json`).** The server and the load client of these windows ran at nice 15 (`guarded`'s nice 10 plus 5 from zsh's `BG_NICE`), not at normal priority, on a machine checked quiet beforehand; none ran in background QoS.

### Demo latency, an earlier run: two servers resident

Since hybrid went live the public demo answers in hybrid mode, and its page sends the interleaved experiment by default: one request ranks with BM25 and with hybrid (BM25's top 100, one `bge-small-en-v1.5` query encoding on the CPU, HNSW at `ef = 128`, reciprocal rank fusion), mixes the two lists and logs an impression. The same harness ran against a second API on this Mac over the demo's files with a scratch click log, because the public server rate-limits each client and the bench's impressions would land in the live click log. Each level waited for the CPU quiet gate (`quiet_gate` in each run), the timed runs held the HARD lock, and the public server's access log shows no outside search during the second run (`access_log` in the files). The prediction was committed before the runs (`results/demo_load_hybrid_prediction.json`); 2 of its 8 claims held (`results/demo_load_hybrid_outcome.json`). Its abort rule, stop if swap grows by more than 1 GB, fired in the first run, when swap had grown by 1,500 MB; control then raised the ceiling to 2.5 GB for the second run only, after the prediction was committed, and every steady-state number below comes from that second run.

<!-- BEGIN GENERATED: demo_load_hybrid -->
| Run | Clients | QPS | p50 / p90 / p99 ms, client | p99 ms, server | Swap-ins | Page-ins (thousands) | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| hybrid, cold start (run 1) | 1 | 58 | 11.3 / 28.2 / 110.8 | 107.6 | not recorded | not recorded | 0 |
| hybrid, cold start (run 2) | 1 | 28 | 23.0 / 67.5 / 184.4 | 180.1 | 6,789 | 626 | 0 |
| interleaved bm25 + hybrid | 1 | 23 | 28.3 / 86.4 / 199.3 | 196.1 | 6,618 | 376 | 0 |
| interleaved bm25 + hybrid | 8 | 91 | 71.1 / 137.5 / 357.5 | 338.5 | 12,345 | 759 | 0 |
| interleaved bm25 + hybrid | 32 | 111 | 259.6 / 377.0 / 676.7 | 635.8 | 41,936 | 451 | 0 |
| hybrid | 1 | 29 | 21.3 / 70.7 / 196.3 | 185.5 | 14,993 | 368 | 0 |
| hybrid | 8 | 144 | 50.1 / 73.1 / 153.8 | 145.6 | 17,113 | 331 | 0 |
| hybrid | 32 | 143 | 215.5 / 251.1 / 366.2 | 347.9 | 3,708 | 124 | 0 |
| bm25 | 1 | 451 | 1.8 / 3.9 / 7.8 | 6.7 | 1,417 | 40 | 0 |
| bm25 | 8 | 1,517 | 4.3 / 8.6 / 17.0 | 7.2 | 5,406 | 17 | 0 |
| bm25 | 32 | 632 | 32.7 / 113.6 / 258.9 | 7.4 | 25,150 | 15 | 0 |
<!-- END GENERATED: demo_load_hybrid -->

**The quarter's target is missed as measured here.** With one client the hybrid p99 is 196.3 ms and the interleaved request's is 199.3 ms, against 100 ms. From a fresh server it was 110.8 ms in the first run and 184.4 ms in the second. The medians are low, 21.3 ms for hybrid and 28.3 ms interleaved; the tail is what misses. BM25 alone on the same server in the same window has a p99 of 7.8 ms. These runs had a second server resident. A later window with one server on the machine measured a hybrid p99 of 18.4 ms at one client for the same float32 index ("HNSW vector storage" above); that window also had less memory pressure, so it does not isolate the second server.

**Every window of the second run may be swap-affected.** Other sessions' work held memory, and swap grew by up to 2,040 MB over that run, part of it the second server's own footprint of 2.1 GB. Every window recorded swap-ins, so there is no clean window to set against them. The hybrid runs also paged in 124 to 759 thousand pages each (machine-wide page-ins over each run, warm-up included), against 15 to 40 thousand for BM25: the 3.34 GB HNSW file is memory-mapped and did not stay in the page cache, so the tail is consistent with queries waiting on page faults. That is read off the counters, not a measured breakdown of a request, and a machine with the index resident is not measured. It is also as measured with a second server resident: the public server kept running alongside the bench's, both mapping the same `bm25.idx` and `dense.hnsw` (the public server also maps the crawler's live segments over that base). A read-only mapping of one file shares its cached pages between the two processes, so the index is not cached twice, but the bench server's own footprint added to the memory pressure that evicts those pages. How much of the paging a lone demo server would see is not measured either way.

**BM25 moved since the earlier run.** At one client its p99 is 7.8 ms now against 28.8 ms then; the cause is not investigated.

### Demo latency at 32 clients: one process's throughput

With closed-loop clients, each client sends its next query when its last one is answered, so the latency at 32 clients is about 32 divided by the server's QPS (Little's law): under 100 ms needs more than 320 QPS. Thirty-two closed-loop clients are a throughput target, not a latency one, and in hybrid mode one server process on this Mac does not reach it. Each lever below had its prediction committed first and ran in both run orders. All but the handler cap were measured on this Mac (Apple M4) on the demo's index, under the bench lock with the public demo stopped; the numbers are the two windows of each arm at 32 clients:

- One torch thread per encoding instead of four: 138 to 140 QPS against 135 to 136 (`results/demo_threads_ab_mac.json`).
- The ONNX Runtime encoder on the CPU, which the demo now serves: 246 to 254 QPS against torch's 133 to 134, but a client p99 of 569 to 610 ms against 330 to 344 (`results/demo_onnx_ab_mac.json`).
- At most eight handler threads at once (`SE_HANDLER_THREADS`), measured on a 4-vCPU x86 GitHub runner, not this Mac, with the ONNX encoder on SciDocs' first 5,000 documents: QPS unchanged, and the server's own p99 falls from 143 to 156 ms to 53 to 55 (`results/handler_cap_runner.json`, `results/handler_cap_outcome.json`).
- The encoder on CoreML (`SE_ONNX_PROVIDER=coreml`): a client p99 of 149 to 152 ms, but 233 to 236 QPS against 247 to 253 on the CPU, and 235 against 362 to 380 at eight clients (`results/coreml_ab_mac.json`).
- CoreML when it is free and the CPU otherwise: 262 to 264 QPS against 245 to 249, with a client p99 of 551 to 562 ms (`results/hybrid_outcome.json`). The two paths compete inside one process instead of adding up, so this code is not merged.

So at 32 clients one process on this Mac served at most 264 QPS in hybrid mode, the best 32-client window of any lever here (at 8 clients the ONNX encoder served up to 380 QPS), and 32 closed-loop clients cannot get under 100 ms with it. More server processes were not tried. The demo serves ONNX on the CPU.

### Demo memory

The demo API held about 4 GB at its peak: the BM25 index was read onto the heap at startup, and the snippet store kept a Python dict from every document id to its line. Index files now have a second format version whose arrays sit at 8-byte aligned offsets, so loading maps the file and points into it (`crates/searchcore/src/storage.rs`). Older files still load the old way, and `python -m search_engine.upgrade_index` rewrites one. The snippet store finds a line through a memory-mapped sidecar of sorted 64-bit id hashes (`src/search_engine/docstore.py`), built by one scan of the file on the first open and rebuilt when the file changes; the runs below had it built already. Loading reads every posting once to check it (doc ids increasing and in range, block metadata matching), so a corrupt file fails to load rather than in the middle of a query; a fuzz test of corrupted files (`fuzzed_files_fail_to_load_or_answer_without_panicking`) holds it to that. Mapped pages are page cache: read from disk on first touch, dropped by the kernel under memory pressure, and not part of the process footprint that Activity Monitor shows.

`bench/serve_memory.py` starts the API with the demo's configuration (crawler, click log and public mode off) after evicting every data file from the page cache. It then sends the first 1,000 SciDocs queries one at a time, three times over, and records the server's footprint and the client's latency. The main-branch server ran from a checkout of main with the extension built from it. Each build ran twice, alternating, in one timing window with no other session's builds running, on battery power (`results/serve_memory_*.json`):

<!-- BEGIN GENERATED: serve_memory -->
| Index | Round | Startup s | Peak footprint MB | Cold pass p50 / p99 ms | Warm pass p50 / p99 ms | Index file cached after |
|---|---:|---:|---:|---:|---:|---:|
| heap (main) | 1 | 8.4 | 3,993 | 2.60 / 8.93 | 1.48 / 6.67 | 0% |
| heap (main) | 2 | 8.4 | 3,935 | 2.67 / 8.74 | 1.52 / 6.72 | 0% |
| memory-mapped | 1 | 5.9 | 2,220 | 4.23 / 19.17 | 1.63 / 7.17 | 66% |
| memory-mapped | 2 | 5.6 | 2,220 | 4.01 / 19.15 | 1.78 / 7.69 | 61% |
<!-- END GENERATED: serve_memory -->

These runs predate the load-time posting check described above: they were measured on the build just before it, which did not read the postings at load. Every pass of every run returned the same top-10 ids and scores (to four decimals) for all 1,000 queries. Peak footprint falls by 1.7 GB. On that build the cost was the first touch: on the cold pass the postings came from disk and p99 roughly doubled, to 19.2 ms, still far under the latency target. Warm, the mapped build is 0.1 to 0.3 ms slower at p50 and 0.5 to 1.0 ms at p99, against round-to-round spreads of 0.04 and 0.05 ms for the heap build. The second mapped round started with a browser process at 88% CPU, so the warm gap is not settled. Startup was faster because the index no longer loaded. The load-time check now reads every posting's doc id once, so on the current build part of that first-touch cost moves into startup: the doc-id and block arrays are in the page cache after loading, while the term frequencies and document lengths are still read from disk by the first queries that touch them. Loading the demo's 1.21 GB index file now takes 1.19 s from disk and 0.26 s from the page cache, against 0.13 s and 0.024 s on the build before the check (the merged memory-mapping change, from a checkout whose only local edit was the published tunnel URL; `bench/index_load.py`, `results/index_load.json`: medians of three cold and fifteen warm loads per build, each in a fresh process, the two builds alternating on one copy of the file). The machine was at a load of 2.4 with a browser running, so these are indicative. Startup and the cold query pass have not been re-measured as a whole. The footprint should stay the same, since those pages are clean page cache, but that is an expectation, not a measurement. The last column is the share of the index file left in the page cache after the run: the mapped build's resident set counts those pages, but the kernel can drop them, while the heap build holds its copy in the footprint.

Per component (`bench/serve_components.py`, memory only), loading the lexical index adds 0.7 MB of footprint instead of 1,894 MB, and the snippet store adds 0 MB instead of 313 MB. The speller adds 1.5 to 1.9 GB in both builds, because its SymSpell table of deletions is built in memory at load. It is now most of the footprint and the next thing to move to disk.

## Targets

From the roadmap. The first block is this quarter's scope; the rest are later rows built early, and the README says for each which part is measured.

| Component | Target | Reference |
| --- | --- | --- |
| Inverted index + BM25 | within 1.0 nDCG@10 of Lucene on 5 BEIR datasets | Pyserini BM25 (`k1 = 0.9`, `b = 0.4`) |
| BM25 speed against Lucene (later row) | mean and p99 query time at least 1.2 times as fast, build at least 1.5 times as fast | Anserini 2.4.0 on the same runner; not met (see "Against Lucene itself") |
| HNSW (no FAISS, no hnswlib in serving) | recall@10 ≥ 0.95 on 1M vectors at 5k QPS, p99 < 20 ms | brute force; hnswlib for build time and memory |
| Hybrid fusion + reranker | +5 nDCG@10 over BM25 | our BM25 |
| Answer layer with citations | 90% citation precision on 200 questions | model judge, itself measured against public human labels (none ours) |
| Answer layer v2 (later row) | under 2% unsupported claims, 1,000 questions | two model judges and a bound from constructed negatives; not met |
| arXiv demo, 2M documents | end-to-end p99 < 100 ms | load generator |
| Query understanding (later row) | autocomplete p99 < 10 ms | met served over HTTP with one client and at 1,000 q/s (see "Autocomplete served over HTTP") |
| Live index (later row) | updates visible within 60 s | none |
| Learned sparse retrieval (later row) | +4 nDCG@10 over BM25 on 13 BEIR datasets | our BM25 |
| SPLADE plus our own cross-encoder (later row) | +7 nDCG@10 over BM25 on 13 BEIR datasets | our BM25; not met (see "Reranking SPLADE's top 100 with our own cross-encoder") |
| Interleaving (later row) | a click-trained ranker wins ≥ 55% of comparisons | the offline ranker |
| Distributed index (later row) | 50M documents, 10k QPS, p99 < 50 ms | 10k QPS not reachable on this account's free runners (see "10,000 queries a second at 50M"); the p99 is measured with one client only: 36.8 ms net of the network (37.6 ms gross) through four shard runners, under 50 ms (see "Four shard runners at 50M"), not at 10k QPS |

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

- Mostly one machine at a time. Sharding, replication and the live index are implemented and tested in-process; every measured number but one comes from one machine (this Mac, or one GitHub runner), and the exception is the run with four shard runners at 50M: five runners, a hub and four shards, joined by a WireGuard tunnel, one run (see "Four shard runners at 50M"). Multi-machine throughput beyond that one run is not claimed. Within one process, writes to the live index take one lock (the server's request threads and the crawler run one at a time; searches do not wait for writes, and a delete does not wait for searches of the same segment); a second writer on the same index directory, in another process or the same one, is refused by an exclusive `flock` on the directory's `LOCK` file, and a manifest naming a missing segment is refused at open and at server start; two writers on one rkv index are not guarded against.
- Some measurements are narrower than their headline. The autocomplete and spelling speedups are in-process Rust latencies, without HTTP. Index-update visibility was measured over HTTP with writes posted to a served live index (see "Visible within 60 s with writes, merges and searches running"), but the crawler's own path, from an arXiv fetch to a searchable document, rests on one poll that added papers, searched in-process; at the demo's poll interval, the wait from an arXiv announcement can be longer than the 60 s target. The interleaving intervals treat every impression as independent and come from one seed, so they are too narrow.
- The demo API is one uvicorn process. In the first BM25-only run, at 32 concurrent clients the server's own p99 stayed at 30.9 ms but the client p99 was 409.1 ms: requests queued in front of the single process. In hybrid mode, with the page's interleaved request (one warm server, before the ONNX encoder), the 32-client server p99 was 313.1 ms and the client p99 329.3 ms, so the server's own work is most of it. More uvicorn workers (they would share the memory-mapped index's pages, but each would build its own speller) or admission control that sheds load past a queue depth would bound it.
- The machine is shared. Results files record the machine state at the start (load average, swap, free memory, foreign processes above 50% CPU or 1 GB), and from the second version of the shared benchmark protocol whether other sessions were allowed to build meanwhile (`bg_work`); interference that happened anyway is written into the file (`contention`).
- `f32` vectors, at a measured 1,669 bytes per 384-dimensional vector including the graph, held in RAM while an index is built; a saved index can store them as float16 or int8 (see above), but the graph is always built in float32. An index saved in the current file format is loaded by memory-mapping its vectors from the file (only the graph is read onto the heap), so the operating system's page cache decides how much of them is resident; the demo has been timed serving a mapped index ("HNSW vector storage: float16 and int8" and the demo latency sections), but how much of the file stays resident under other memory pressure is not measured. A running server reads a mapped file's pages for as long as it runs, so an index file must be replaced by writing a new file and renaming it over the old one (as `save` does), never by writing into it in place: a truncated mapped file makes the next read of a missing page crash the server. The 100M-vector study is scaled to this 16 GB machine (1M arXiv vectors, then the DEEP 10M benchmark against hnswlib and FAISS); the plan and the memory math are in `DESIGN.md` section 8, and the 100M point is not claimed.
- The demo serves no reranker. The zero-shot one hurts two of three datasets after two-way fusion and lowers all six after three-way fusion, four of them clearly; in-domain fine-tuning was tried in two recipes and not adopted: both tie RRF on SciFact and fall below it on NFCorpus and FiQA. The cross-encoder trained here on MS MARCO reranks SPLADE's list, not the demo's, and misses its own target.
- Citation precision is judged by 3B, 7B and 8B models, not by a human. The judges' agreement with human annotators is measured on public data from other systems, and it does not transfer to our pairs, so no human-equivalent citation precision is claimed. The lower bound from in-domain negatives assumes the judge misses real errors no more often than it accepts another paper's abstract, an assumption that probably makes it optimistic.
- Not backed by a committed artifact: the NLI-judge negative result (reported without a number) and the hnswlib NEON remark (from hnswlib's build, not measured here).
- The analyzer is English only and matches Lucene's English analysis chain, not a multilingual one.
- Long queries stay slow per step. Neither pruned evaluator gets a cursor step under 100 ns on ArguAna's 93.5-term queries (MaxScore 337 ns, block-max 1,598 ns, on a GitHub Actions runner); the per-step work grows with the number of query terms.

## License

MIT.
