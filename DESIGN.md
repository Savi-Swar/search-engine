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

- Rust core (`crates/searchcore/src/*.rs`, exposed through the pyo3 crate `crates/py` and built with maturin into `search_engine._core`): tokenizer and analyzer, inverted index, BM25 scoring with document-at-a-time traversal, HNSW build and search, on-disk formats. Rust because the HNSW build over 1M vectors and the 2M-document BM25 index are both CPU bound, and the latency targets (p99 under 20 ms for ANN, under 100 ms end to end) are not reachable from the Python interpreter. Parallelism via `rayon`.
- Python package (`src/search_engine/`): BEIR dataset loading, evaluation (nDCG, recall, latency percentiles), embedding with sentence-transformers, fusion, reranking, the answer layer, the HTTP API, and benchmark scripts. Python because every model we call lives there and because the harness needs to be easy to read and audit.

The rule: anything on the per-query hot path that touches the index is Rust; anything that calls a model is Python.

### 2.2 Inverted index and BM25

Analyzer mirrors Lucene's `EnglishAnalyzer` so the comparison is about the index and the scorer, not the tokenizer: Unicode word segmentation (UAX #29), lowercase, Lucene's 33-word English stop list, Porter stemming. Document text is `title + " " + text`, the same as Pyserini's "flat" BEIR indexes.

Index layout: one dictionary (term to term id, sorted), per-term postings as flat `(doc_id, term_frequency)` `u32` pairs (no compression yet), per-document lengths as `u32`, plus an external id table. Build is a single pass over the corpus with an in-memory map, then a sort; save writes the arrays sequentially in a versioned format. Lookup at query time is a binary search in the dictionary, then a sequential decode of each posting list.

Scoring: BM25 with Lucene's current formula (`idf = ln(1 + (N - n + 0.5) / (n + 0.5))`, `tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`), `k1 = 0.9`, `b = 0.4` to match Pyserini's defaults. Document-at-a-time traversal with a bounded min-heap for top-k. One deliberate difference from Lucene: we keep exact document lengths, where Lucene compresses lengths to one byte (`SmallFloat`), so we expect to differ from Lucene by a few tenths of a point in either direction. Lucene's norm quantisation is available as an option (`lucene_norms=True`) and both columns are reported. Block-max WAND is scheduled for the latency work on the 2M-document demo, not for the quality numbers.

### 2.3 HNSW

Standard Malkov and Yashunin construction: layered proximity graph, level assigned by `floor(-ln(U) * mL)` with `mL = 1 / ln(M)`, greedy descent through upper layers, beam search with `ef` at layer 0, heuristic neighbour selection (Algorithm 4 with `extendCandidates = false`, `keepPrunedConnections = true`), `M` neighbours per node on upper layers and `2M` on layer 0. Build is parallel over insertions with per-node locks on adjacency lists. Vectors are `f32`, row-major, in one contiguous buffer; distance kernels are hand-unrolled 8-wide loops for inner product, cosine (vectors pre-normalised) and L2 so that the compiler emits NEON on Apple silicon and AVX2 on x86. The graph is stored as fixed-capacity adjacency arrays so that search is pointer-chasing over one allocation. Search holds a visited bitset per query, reused through a pool.

Nothing in the serving path imports FAISS or hnswlib. They appear only in `bench/` as references.

### 2.4 Hybrid fusion

Two fusions are implemented: reciprocal rank fusion (`k = 60`) as the parameter-free baseline, and convex combination of min-max normalised scores. RRF is evaluated and reported. Convex fusion is unit-tested but not yet evaluated; when it is, its weight is tuned on a held-out BEIR dataset and fixed before evaluating on the others.

### 2.5 Reranker

Cross-encoder over `(query, passage)` pairs. Start from an open checkpoint (`cross-encoder/ms-marco-MiniLM-L-6-v2`) as the zero-shot baseline, then fine-tune on MS MARCO with hard negatives mined from our own BM25 and HNSW candidates. Reranks the top 100 fused candidates. The measured claim is the delta over BM25 at the same candidate depth.

### 2.6 Answer layer

Given the top-n reranked passages, an LLM writes an answer where every sentence carries one or more passage ids as citations; sentences with no citation, or citing a passage that was not provided, are dropped by the parser. Metric is citation precision: of the cited (sentence, passage) pairs, the fraction a judge marks as supported. The 200-question set is generated over the arXiv CS demo corpus (one question per sampled abstract, provenance recorded) and checked into the repo in `eval/answers/`, with every judged pair in a file that a human can label.

The model is pluggable and the default costs nothing: a local open model through Ollama. Two things were learnt building this and are kept as rules. First, the judge is part of the measurement and has to be calibrated: every run judges a sample of sentences against the abstract that contains them (must be yes), against a random abstract (must be no) and against the abstract's nearest BM25 neighbour (a topically related hard negative), and the three rates are stored next to the precision number. An NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`) was tried as a deterministic judge and rejected: it rejected most sentences literally contained in the passage, probably because abstract-length premises are far from its training distribution. That probe was not saved, so no number is quoted. Second, a small model copies whatever citation example the prompt shows; a literal `[1][3]` in the instructions produced citations of exactly passages 1 and 3 on more than half of all kept sentences regardless of content (the README's answer table has the count). The prompt describes the format without a concrete example.

**Answer layer v2** (`search_engine.answer_v2`) keeps v1's drafting prompt and adds three steps. A planning call asks whether the question needs facts about more than one thing and, if so, for up to two search queries, retrieved separately and interleaved so both halves of a comparison reach the draft. A verification pass checks every drafted sentence against its cited passages with the judge's own support prompt; a sentence survives if one cited passage supports it, with its citations cut to those that do. If nothing survives, the layer refuses ("not supported by the retrieved passages") instead of answering weakly. The verifier is a model, so it moves errors rather than removing them: the evaluation (`bench/answer_eval_v2.py`) judges with a model, reports the unsupported-claim rate next to the abstention rate (refusing everything would score zero unsupported claims), and runs on three sets: single-hop, multi-hop (questions written from an abstract and its nearest BM25 neighbour) and out-of-corpus (questions from non-CS abstracts, where refusal is usually right).

### 2.7 Serving

FastAPI process holding the Rust indexes in memory (`search_engine.serve`, configured by `SE_*` environment variables). Endpoints:

- `GET /health`: loaded modes, document and vector counts, the advertised interleaving experiment.
- `GET /search?q=&mode=bm25|dense|hybrid&k=`: with `correct=true` (spelling correction first), `stats=` (global collection statistics from a coordinator) or `interleave=a,b` (team-draft merge, returns a `query_id`).
- `GET /answer?q=&mode=&k=`: cited answer over the top passages; uncited sentences dropped, abstention allowed.
- `GET /suggest?q=`, `GET /correct?q=`: autocomplete and spelling correction.
- `GET /stats?q=`: this process's collection statistics for the query terms (the coordinator's first round trip).
- `POST /index`, `POST /refresh`, `DELETE /index/{id}`: live-index updates (`SE_LIVE_INDEX`).
- `POST /click`, `GET /interleaving`: click logging and the win-rate report.

`search_engine.coordinator` serves the same `/search` over shard groups; `se-coordinator` (`crates/coordinator`) is the same coordinator compiled, tested against it, and the one the README recommends on a shared host. `se-shard` (`crates/shard`) is a shard process compiled, for a lexical index only: the same `/stats` and `/search` as serve's, tested against it byte for byte, and the shard the README recommends behind `se-coordinator`. Latency is measured in-process at the handler and externally with a load generator (`bench/load.py`); both are reported. CORS is open (`SE_CORS_ORIGINS` narrows it) because the demo frontend is a static page on another origin and the API exposes only public read-only search plus anonymous click logging.

The public demo is a static page on GitHub Pages and this API on the Mac behind a free Cloudflare quick tunnel (`scripts/demo-tunnel.sh`). Nothing is hosted or paid for; the trade-off is that the demo is up only while the laptop runs it. The page therefore has an offline state: when no API answers its health check it shows recorded searches (`results/demo_examples.json`) labelled as recorded, and in every state it renders the measured-results tables from the committed `results/*.json` at load time, so the site never carries a number the results files do not (`tests/test_site.py`). Exposed through the tunnel, the API runs with `SE_PUBLIC=1`: a route allowlist (read-only search endpoints and click logging), capped inputs, a per-client sliding-window rate limit keyed on `CF-Connecting-IP`, a click-log size cap, and `/answer` off so strangers cannot drive the laptop's GPU.

### 2.8 Freshness: incremental crawl

`search_engine.crawl` polls the arXiv API (newest `cs.*` submissions and revisions, at most one request every three seconds as arXiv asks) and feeds new papers into a live index whose first segment is the prebuilt demo index (`LiveIndex.open(base=...)`): no rebuild of the 2M documents, deletes of base documents are tombstones in the live directory, and merges fold only the crawled segments. A revision replaces the older version under the same arXiv id. `/health` reports the crawler and `/recent` lists what it added. The measured quantity (`bench/freshness.py`) is fetch-to-searchable time, and a poll counts only if every added paper is then found by its own title. arXiv announces once a day, so "visible within 60 s" is a property of this pipeline, not of how fresh arXiv itself is.

### 2.9 Learned sparse retrieval

A SPLADE-style model (`search_engine.splade`) is fine-tuned here from a pretrained checkpoint. The model that met the row is coCondenser (`Luyu/co-condenser-marco`) fine-tuned by MarginMSE distillation (README, "Learned sparse retrieval"). The first design, kept for the record, fine-tuned on MS MARCO triples with BM25 hard negatives: InfoNCE over the positive, the hard negative and the rest of the batch, plus the FLOPS regulariser on both sides, ramped up quadratically. Vectors are max-pooled `log(1 + relu(MLM logits))` over the vocabulary, documents pruned to their heaviest terms. Evaluation is an exact sparse dot product over BEIR (`bench/beir_splade.py`), reported against our own committed BM25 per dataset. Training runs on a free Kaggle T4 (`KIND=splade scripts/kaggle-answer-eval.sh push`, float16 autocast, the step count sized from a timed probe to fit one session), so the step count is far below the published models'; the result is reported whatever it is.

### 2.10 Query rewriting

Pseudo-relevance feedback with RM3 (`search_engine.rewrite`), Anserini's default settings (10 feedback documents, 10 expansion terms, original weight 0.5), over a weighted BM25 search added to the Rust core (`InvertedIndex.search_weighted`: integer weights reproduce plain search exactly, a tested property). `bench/beir_rm3.py` reports it against plain BM25 per dataset from the same index; RM3 is known to help some collections and hurt others.

### 2.11 Learning to rank from clicks

`search_engine.ltr` turns clicks into preference pairs and fits a linear ranker with logistic loss on feature differences, over a candidate pool from BM25, BM25 without length normalisation and the bi-encoder. The pairs are FairPairs votes (Radlinski and Joachims, 2006): the logging side shows its top 10 with neighbours paired from a random offset and each pair flipped half the time, and a click on the lower result of a pair whose upper result was not clicked is a vote for the lower one, so position cannot explain a vote. The first rule here was skip-above (a clicked result over every unclicked result shown above it). On the log of one deterministic ranker every such pair prefers the lower-ranked result, so the ranker's own score and rank get negative weights and the trained ranker reverses it; the rule stays as the harness's negative arm. `bench/ltr_sim.py` is the offline stand-in for real traffic: cascade users with misclicks generate the training log on the BEIR train queries against the offline ranker, and the trained ranker is interleaved against it on the disjoint test queries, per dataset, feature set (lexical, or with the bi-encoder) and seed, next to a null control (the offline ranker interleaved with itself over the same test traffic). Its prediction is `results/ltr_sim_prediction.json`, scored by `python -m search_engine.bench.ltr_sim outcome`. Serving logs clicks but does not show FairPairs order yet. Real-user numbers need real users and are not claimed.

#### The 1,000-question unsupported-claim evaluation (fixed before running)

Answer layer v2's target is under 2% unsupported claims. This is the evaluation that can support or refute that claim. It is written down before any question is generated or answered, so the decision rule cannot move once numbers exist.

**Questions.** 1,000 questions over the same 100k-abstract cs.* corpus, BM25 top-5, frozen with `--export-inputs` and committed before the first answer is drafted:

- 600 single-hop: the existing 200 plus 400 more drawn by the same procedure (one question per sampled abstract, the source abstract must be in the top-5), with a new seed and disjoint abstracts.
- 250 multi-hop: an abstract and its nearest BM25 neighbour, one question needing both (`answer_eval_v2 --generate`).
- 150 out-of-corpus: questions from non-cs.* abstracts asked against the cs.* index, where refusal is the right answer.

Generation uses the pinned 7B model. Any question the generator refuses or repeats is replaced from the same sampler, in order, and the replacement count is reported.

**Unit and metric.** The unit is a final sentence of an answer, after v2's verifier has dropped what it rejects. A sentence is unsupported when no passage it cites supports it. The rate is unsupported sentences over all final sentences, reported:

- separately for single-hop and multi-hop, and pooled over those two in-corpus sets (the number the target is about);
- for single-hop, separately for the 400 new questions and the existing 200 as well as together. The 200 were in use while both layers were written, the 400 were not, so a gap between them is a sign of fitting to the 200;
- next to the abstention rate of each set, because refusing everything scores zero unsupported claims. A question counts as abstained when the layer refuses or no final sentence is left;
- for out-of-corpus, as the refusal rate and the number of answered sentences. Any answered sentence there counts in a separate out-of-corpus rate, never in the pooled one.

Citation precision over (sentence, cited passage) pairs is reported too, as in v1.

**Judges.** Two judges run, pinned by digest: qwen2.5 7B (the stronger one against human labels, kappa 0.52) and llama3.1 8B (another family, more lenient). Each judge's result is reported, never an average of the two. They do not carry the same weight. The verifier inside v2 uses the 7B model with the judge's own support prompt, so the 7B judge grading v2 repeats decisions the layer has already made: every final sentence is one that model accepted, and its flag rate on v2 is zero unless a call is not deterministic. A judge that cannot fail v2 cannot pass it either. The llama3.1 8B result is therefore the one that decides. The 7B result on v2 is reported as a check of the pipeline and labelled as not independent. On v1's answers no verifier ran, so both judges are independent there: both rates are reported, with the two judges' agreement on the same sentences (Cohen's kappa).

**From a judged rate to a bound.** The judge's error rates on other people's labelled data do not transfer to our pairs (README, judge validation), so no corrected point estimate is attempted. What can be measured in-domain is how often the judge rejects passages that cannot support a sentence, in the style of `bench/judge_negatives.py`. Each final sentence gets negatives in three families, one per family for each passage it cites: `retrieved` (the highest-ranked uncited passage of its own top-5), `neighbour` (the cited abstract's nearest BM25 neighbour outside the results) and `random` (a random retrieved abstract). A sentence with c citations has c negatives in each family and counts as rejected in that family only if the judge rejects all c, the mirror of the rule that one supporting passage is enough (on the 200-question run, 253 of 257 sentences had one citation). The negatives are frozen before judging.

For a judge, f is its flag rate on the real sentences, and sp is its rejection rate in the family where that rate is lowest, never the pooled rate. `results/judge_negatives_bound.json` already works this way; on the 200-question run the lowest family was `retrieved` for both judges, 0.95 for the 7B judge and 0.76 for llama3.1 8B.

The bound rests on one assumption that this evaluation does not test: the judge rejects a really unsupported sentence at least as often as it rejects a constructed negative of that family. If so, f ≥ sp · u for the true unsupported rate u, whatever the judge does with supported sentences, and therefore u ≤ f / sp. The assumption can fail in the unfavourable direction. A constructed negative is another paper, while a real unsupported sentence usually cites the right paper for something it does not say, which is harder to catch. If the judge catches those less often than sp, the true rate can be above the bound. Only human labels on our own sentences would settle it, and this project has none. The result is therefore always stated with the "if".

**Decision rule.** The target is decided on the pooled in-corpus sentences of v2, by the llama3.1 8B judge. It is met only if all three of these hold:

1. B < 0.02 for llama3.1 8B, where B is the larger of two 95% upper ends for f / sp:
   - the 97.5th percentile of f / sp over a bootstrap with 10,000 resamples of questions. A question's sentences and their negatives move together, f and sp are recomputed in each resample with the lowest family chosen inside it, and the seed is fixed in the script;
   - an exact binomial (Clopper-Pearson) upper end for f, divided by the 2.5th percentile of sp from the same bootstrap. With x of n sentences flagged, the upper end is the 0.975 quantile of Beta(x/d + 1, (n − x)/d), where d = Σm² / Σm over questions with m final sentences each. That d is the design effect when the sentences of one question are fully correlated (1.58 on the 200-question run). This is the upper end that counts when few or no sentences are flagged, where the bootstrap interval collapses to nothing.
2. The same B for the 7B judge is below 0.02. This should hold by construction. If the 7B judge flags any v2 sentence, the cause is found and written up before any result is quoted.
3. v2 answers enough: the share of the 850 in-corpus questions it answers is at most 10 percentage points below v1's share on the same questions (v1 abstained on 10 of the existing 200).

What is reported in each case:

- All three hold: "If the llama3.1 8B judge rejects a really unsupported sentence at least as often as it rejects a constructed negative (sp = ...), at most B of v2's final sentences are unsupported (95%), with N% of in-corpus questions answered." The sentence is not shortened to "under 2%" anywhere, the README included.
- 1 fails: the target is reported as not shown, with f, sp and B for both judges. That holds even if f itself is under 2%, and even though the 7B bound clears; the 7B figure is quoted only with its label.
- 2 fails: no result is quoted until the cause is known. If it turns out to be a real disagreement between two calls of the same model on the same pair, the target is not met.
- 3 fails: the rate is reported as reached by refusing, next to both abstention rates, and the target is not met.

**Size.** On the 200-question run v1 kept 257 final sentences (about 1.3 per question), so 850 in-corpus questions give about 1,100 from a layer that drops nothing, and fewer from v2. The figures here use the 200-question run's d = 1.58 and llama3.1 8B's sp = 0.76, whose 95% lower end at this size is about 0.73. With 1,100 sentences and none flagged, B is about 0.7%. Up to 6 flagged (0.55%) still clears, at about 1.96%; 7 flagged does not, at about 2.1%. With 900 sentences the limit is 4 flagged. So this evaluation can show the target only if the deciding judge flags about half a percent of sentences or fewer. A layer it flags at 1% is reported as not shown, although 1% is under 2%. On 200 questions the target could not be shown at all: with none of 257 sentences flagged, B would be about 3.2%. These are planning figures, not results.

**Compute.** Generating the 800 new questions, drafting v1 and v2 answers, and running both judges is about 3 GPU hours on a free Kaggle T4 in the week of 12-12 (the ledger has the line). The v2 run on the existing 200 questions comes first in that session, so a broken pipeline costs minutes, not the whole budget.

#### Running it: what the plan above leaves open (written before generation)

Written on 2026-12-12, before any of the 800 new questions is generated and before any v2 answer is drafted on any question. It fills in what the fixed plan does not say and changes nothing in it. The prediction is `results/answer_v2_1000_prediction.json`, committed with this note.

**Three Kaggle sessions, each ending in a commit.** Each commit freezes what the next session reads, so no later step can change an earlier input:

1. *Questions.* Generate the 400 new single-hop, 250 multi-hop and 150 out-of-corpus questions with the pinned 7B model, then freeze every question with its BM25 top-5 (`answer_eval_v2 --export-inputs`). Commit the three question files and `eval/answers/inputs_answer_v2.json.gz`.
2. *Answers.* Draft v1 and v2 answers from the frozen inputs, v2 on the existing 200 first; if that pilot is broken, the session stops there. Commit the answers. Then build the negatives from them on a GitHub runner and commit them (`eval/answer_v2/negatives.json.gz`), before any judge runs.
3. *Judging.* Both judges judge v1's cited pairs, v2's cited pairs and v2's negatives. `bench/answer_v2_bound.py` computes f, sp, B and the three conditions, and writes the outcome against the prediction.

**Samplers.** Seeds are fixed: 12 for the new single-hop questions, 13 for multi-hop, 14 for out-of-corpus. Across the three sets, a source abstract is used at most once, and none of the 200 existing questions' sources is reused. A generated question is a *refusal* if its first line is empty, does not end in `?`, or starts with an apology or a refusal ("I cannot", "Sorry"). It is a *repeat* if, lowercased with everything but letters and digits removed, it equals an earlier question in any set. Both are replaced by the sampler's next draw, as the plan says. A new single-hop question whose source abstract is not in its own BM25 top-5 is skipped the same way. The plan's "the source abstract must be in the top-5" makes that the same procedure as the 200, which all met it without a filter. The three counts (refusals, repeats, skips) are stored per set. Multi-hop pairs are not filtered on retrieval: whether both sources are retrieved is a result (`both_sources_retrieved`), and filtering on it would keep only the easy pairs. Out-of-corpus abstracts are drawn, by the same seed, from the first 3,000 abstracts in the pinned arXiv shards whose primary category is outside cs.*.

**One known confound in the fitting check.** The existing 200 questions were written by qwen2.5 3B (their provenance says so). The plan fixes the 7B model for generation, so the 400 new ones come from a different generator. A gap between the 200 and the 400 therefore mixes two causes: the 200 were in use while both layers were written, and they come from a different generator. The comparison is still reported, with this caveat, and it is not used as evidence of fitting on its own.

**What v2 retrieves.** v2's planner can issue its own sub-queries. Those cannot be frozen in advance, because they depend on the model's output, so they are run against the same pinned index inside the session, and the ids each one returned are stored with the answer. The frozen top-5 is what v1 reads, and what v2 reads when the planner issues no sub-query. For the negatives, "its own top-5" means the passages the drafting call was shown, in the order shown.

**Negatives, made concrete.** For each cited passage of each final sentence, at most one negative per family, with seed 15:

- *retrieved*: the highest-ranked passage shown to that answer's drafting call that the sentence does not cite. A sentence that cites every passage it was shown has no retrieved negative, and counts as not rejected in that family, which pushes the bound up, not down.
- *neighbour*: the top BM25 hit for the cited abstract's title and text that is neither the abstract itself nor among the passages shown.
- *random*: a uniform draw from the abstracts shown to any drafting call of the 850 in-corpus questions, excluding those shown to this question.

Negatives are built for v2's final sentences, the ones the decision rule is about. v1's sentences get no negatives: the plan reports v1 by each judge's flag rate and the two judges' kappa, and neither needs a bound.

**Settings.** Every model call runs at temperature 0, with the generation, verification and judging prompts already in `answer.py` and `answer_v2.py`, unchanged. Ollama on a GPU is not guaranteed bit-for-bit deterministic, so condition 2 (no 7B flag on v2) can in principle fail on a single pair. If it does, the plan's rule applies: the cause is found before any number is quoted.

**Compute, re-estimated.** The plan's 3 GPU hours assumed drafting and judging cost about what the 200-question run did (639 s for drafting and self-judging 200). Counting calls instead:

- question generation: about 900 short calls;
- v1 drafting: 1,000 calls;
- v2: a planning call, a draft and about 1.3 verification calls per question, about 3,300 calls;
- judging: about 1,150 v1 pairs and 1,000 v2 pairs, each judged by both judges, plus 3,000 v2 negatives for each judge, about 10,300 judge calls.

That is about 4 GPU hours over the three sessions. The ledger's plan line is raised to 4.0 hours. Search's Kaggle share is 15 hours a week. This week's other planned search lines total 8.5 hours (SPLADE v4 7.0, reranker 1.0, probes 0.5), so with this line the week's plan is 12.5 hours, inside the share.

**Addendum, 2026-12-12 (before session 1; no question, answer or negative exists yet).** Three points the note above leaves open, settled while writing the session-2 kernel:

- *When the pilot counts as broken.* Session 2 stops after v2 on the existing 200 unless there are exactly 200 records, at least 100 of them answered, and at least one final sentence. These are pipeline checks, far below the prediction's v2 band (0.76 to 0.93 answered). A stop is followed by a diagnosis. If a defect is found, it is fixed in a commit that says what it was, and the session reruns at that commit. If none is found, the session reruns with unchanged code, and the pilot's answers stand. A low answered rate is a result (condition 3), never a reason to change code.
- *Retrieval is checked, not assumed.* Before drafting, the session exports the inputs again and stops unless the bytes equal the committed file. Drafting then searches the same index again, so after drafting, every stored search whose query is the question itself (all of v1's, and v2's when the planner issues no sub-query) must return exactly the frozen top-5 ids, in order. Any mismatch stops the session before the answers are kept. Every search is stored with the answer as `query_hits` (query, k, ids), sub-queries included.
- *Where the negatives are built.* As step 2 says: on a GitHub runner, from the committed answers (`python -m search_engine.bench.answer_v2_negatives --answers <v2 results>`), never inside the Kaggle session.

**Addendum, 2026-12-13 (after session 1, before session 2; questions exist, no answer does).** Session 1's multi-hop questions often name the generation prompt's labels: 140 of the 250 in `eval/answers/questions_multihop.jsonl` (sha256 `242162b3f977b385114c7ca06b82caf03b348da5c4445406857c3c49fbc1b113`, as committed in session 1) match `\babstract\s+[ab]\b` (Python `re`, case-insensitive), and 110 do not. None of the sampler rules covers this, so the set stays as generated: replacing or dropping those questions now, with them in view, would be a filter chosen after seeing the data. Because no answer exists yet, one breakdown is fixed here:

- *Primary* multi-hop numbers stay on all 250, as the plan says. Every condition, and the prediction, is scored on them alone.
- *Secondary, labelled as such:* the multi-hop results (answered share, `both_sources_retrieved`, each judge's flag rate, for v1 and v2) are also reported separately for the 140 questions that match that regex and the 110 that do not, on the committed file as it is. The split decides nothing; it only shows whether the labels changed the outcome.

A related phrasing habit of the generator is noted, not split: 23 of the 400 new single-hop questions, 2 of the 150 out-of-corpus questions and 7 of the existing 200 match `\b(this paper|the authors|abstract)\b` (case-insensitive).

**Addendum, 2026-12-13, after session 2 (answers exist; no negative, judgment or score does).** Session 2's answers settle a point the plan expected to be partial, and one extra arm is added before anything is judged.

- *v2 read no frozen top-5.* In all 1,000 v2 records (`results/answer_v2_1000_v2_single.json` and `answer_v2_1000_v2_rest.json`), the planner issued 1 or 2 sub-queries, and none was the question itself. So the retrieval check compared v1's 1,000 searches for the question, all equal to the frozen top-5 in order, and no v2 search. The 2026-12-12 rule allows this: a v2 record needs a search for the question only when the planner issues no sub-query. v2's index is the one the inputs byte check confirmed.
- *What a v1-to-v2 difference is credited to.* The prediction (`results/answer_v2_1000_prediction.json`, unchanged) asks about answer layer v2. That layer, as defined above, is the planner, the retrieval of its sub-queries, v1's drafting prompt and the verifier. The headline condition judges v2's sentences against the passages v2 itself was shown, so it is not a comparison with v1. The claims that compare the layers (answered share, both sources cited on multi-hop, out-of-corpus refusals) credit planner, retrieval and answering together. The outcome credits none of them to the drafting or verification step alone.
- *An extra arm, the planner-off ablation.* v2 with the planner off (`max_hops = 1`, so the question is the only query and the drafting call reads v1's frozen top-5). It uses the same drafting model, prompt and verifier, on the existing 200 questions only, written to `results/answer_v2_1000_v2_noplan_single.json`.
  - It is drafted in session 3 before any judging, which avoids a fourth session's setup.
  - It gets the same inputs byte check. Its retrieval check is not vacuous: each of the 200 records must have a search for the question equal to the frozen top-5, or the session stops.
  - It is judged the same way: both judges, the same prompts, on its final sentences. Reported per judge: the answered share, the flag rate, and the bound B with that judge's rejection rate from v2's negatives, since that rate belongs to the judge. No negatives are built from this arm.
  - On the 200, v2 with and without the planner separates the planner and its retrieval from drafting and verification. Planner-off v2 against v1 reads the same passages, so it isolates the verifier.
- *It is an ablation only.* It does not enter the headline's pass/fail, the three conditions, or any of the prediction's twelve claims, and it is reported in its own labelled table.
- *Compute.* About 0.5 T4 hours (200 drafts, about 1.3 verification calls per answer, and about 230 sentences for each of the two judges). The ledger's plan line rises from 4.0 to 4.5 hours. Search's Kaggle use this week is 2.79 of its 15 hours (sessions 1 and 2), and the ledger has no nanoserve Kaggle session this week.

**Addendum, 2026-12-13, after session 3 (verdicts exist; nothing is scored).** Both judges' verdict files are committed (`results/answer_v2_1000_judged_{qwen7b,llama8b}.json`). Before any f, sp, B or claim is computed, this fixes what the plan leaves open for the scorer (`bench/answer_v2_bound.py`, which writes `results/answer_v2_1000_outcome.json`). Seen so far: the files' counts (2,500 cited pairs and 2,989 negative verdicts per judge), each judge's supported-pair total over all four answer files together (qwen 2,246, llama 2,349, as the verifier recounted them), and that planner-off v2's raw draft equals v1's for 159 of the 200 questions.

- *A flag* is a final sentence none of whose cited passages the judge supports. Rates are over pooled final sentences. *Answered* is not abstained; for v2 a refusal after verification counts as abstained. *Single-hop* is the existing 200 plus the 400 new. Bands are inclusive, and "higher" is strict.
  - *Note, 2026-12-13, after the first scored outcome.* "Abstained" here is the plan's definition ("Unit and metric": the layer refuses or no final sentence is left). The first scored outcome (PR 88 at 0fbd633) counted the record's `abstained` flag instead, which misses 25 v1 in-corpus records that kept no sentence (5 existing single-hop, 7 new single-hop, 13 multi-hop); no v2 record has this. The verifier caught it. With the plan's definition, v1 answers 720 of the 850 in-corpus questions (0.847, not 0.876), which moves the `answered` claim from held to missed; condition 3 still holds.
- *Condition 2 counts a 7B flag on any v2 final sentence*, out-of-corpus included, the wider reading of "any v2 sentence". The 7B judge's B stays on the in-corpus pool, like llama's.
- *What a 7B flag on v2 is.* The verifier keeps only citations the 7B model accepted (`answer_v2.verify`). The judge asks the same `supports()` prompt about the same passage text (both read `load_corpus` with 100,000 abstracts) with the same model digest. So a 7B flag on a v2 sentence is a disagreement between two calls of the same model on the same pair. By the plan's rule for condition 2, the target is then not met. The scorer lists every such sentence.
- *Citation precision* (the `llama_precision_v2` claim) is over v2's in-corpus cited pairs, the pool of the decision rule. Out-of-corpus pairs are reported apart.
- *v1's kappa* is Cohen's kappa between the two judges' supported verdicts on v1's in-corpus cited pairs. v1's flag rates are over its in-corpus final sentences.
- *Both sources cited and retrieved* use `answer_eval_v2.evaluate`'s definitions, over all 250 multi-hop records, so an abstention counts as neither.
- *The ablation's B.* For a v2 arm on the existing 200, f comes from that arm's sentences and sp from the judge's verdicts on v2's negatives. The two are resampled independently in the bootstrap (`bound_with_sp`), with the arm's design effect in the Clopper-Pearson end. Planner-on v2 on the same 200 gets the same computation, so the two v2 arms compare like for like. v1's row has the answered share and each judge's flag rate only.
- *Run-to-run variance in the ablation.* Planner-off v2 drafts through v1's `answer()` on v1's frozen passages, and still 41 of 200 raw drafts differ from v1's (`results/answer_v2_1000_v2_noplan_drafts.json`). So a v1 against planner-off difference contains drafting variance as well as the verifier's effect. The table is reported with that count next to it.

## 3. Corpus plan

- Evaluation: BEIR, loaded in its native format (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`) from the public mirror into a gitignored `data/` directory. Measured so far: SciFact, NFCorpus, FiQA-2018, ArguAna, SCIDOCS, TREC-COVID, Quora and Touché-2020. Pyserini references exist for all 13 public datasets; our runs on the five large ones (NQ, DBpedia, HotpotQA, FEVER, Climate-FEVER) need a quiet-machine slot.
- ANN evaluation: embeddings of arXiv CS abstracts from an open model (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, cosine), 100k then 1M vectors, 1k held-out queries, ground truth by exact brute-force search.
- Demo: 2M arXiv abstracts from the arXiv metadata snapshot (Kaggle, CC0). The snapshot has far fewer `cs.*`-primary papers than that, so the demo corpus takes every `cs.*`-primary paper first and fills up with the rest of arXiv (`build_demo --fill-other`); benchmarks use `cs.*` papers only. The snapshot is downloaded once into `data/` and never committed.

## 4. Evaluation methodology

Every number in `README.md` follows these rules.

- Machine named: Apple M4 (10 cores), 16 GB unified memory, macOS 27, single process unless stated. CI runs the tests, not the benchmarks; benchmark numbers are produced locally and the JSON written next to the code in `results/`.
- BM25 quality: nDCG@10 and recall@100 computed by our own `trec_eval`-compatible implementation (`evaluation.py`) against the official qrels; `tests/test_trec_eval_fixture.py` checks it against `trec_eval`'s per-query output on Pyserini's SciFact run. Reference is Pyserini's Lucene BM25 (`k1 = 0.9`, `b = 0.4`) on its prebuilt `beir-v1.0.0-<dataset>.flat` index, run on this machine with the command recorded in `results/pyserini_bm25.json`. The quantity reported is our nDCG@10 minus Pyserini's, per dataset; `tests/test_beir_regression.py` fails if any measured dataset is a point or more away.
- ANN quality: recall@10 is the mean over queries of `|returned ∩ true top-10| / 10`, with ties in true distance broken by including all tied ids. Ground truth is exact search over the same `f32` vectors. We sweep `ef` and report the full recall-versus-QPS curve, and quote the recall at the operating point that reaches the QPS target.
- Throughput and latency: QPS is batch throughput over the Rayon pool (its size is recorded as `machine.rayon_threads`; `all` means one thread per core), the median of 5 runs over the benchmark's query set (1,000 queries for HNSW, after a 200-query warm-up). Latency percentiles (p50, p99) are per-query wall time measured single-threaded, since a p99 under load is a different quantity and will be labelled as such when reported.
- Build time and memory: build wall time and peak resident set size, each measured in a fresh process, for our HNSW and for hnswlib at the same `M` and `ef_construction`.
- Noise floor: every benchmark is run 5 times; the table shows the median and the min-to-max spread. A difference smaller than the spread is reported as "no difference".
- Negative results are kept. If a component misses its target, the number and the reason go in the README.
- Every number in `README.md` comes from a committed results file. Tables are rendered from `results/*.json` by `python -m search_engine.readme`; every number in the prose is listed in `tests/readme_numbers.toml` with the expression that recomputes it (or, for targets and settings, a stated reason). `tests/test_readme_numbers.py` fails CI on a stale table, a wrong number or an unmapped one. A result with no committed file is described without a number.
- Every results file records the machine, the busy cores and the load average at start, the Rayon thread count and the extension's build profile (`release`, `debug` or `unknown`); a `debug` result is never published. Since 2026-12-08 the quiet gate before timed work counts busy cores over one second (`util.cpu_busy`, at most `QUIET_BUSY_CORES`, waiting at most `QUIET_WAIT_S`), not the load average (BENCH-PROTOCOL), because the load average counts runnable threads, not busy CPU. Results from before that gated on the load and say so.

## 5. Targets

From the roadmap, in the order they will be built:

| Component             | Target                                                     | Reference                                          |
| --------------------- | ---------------------------------------------------------- | -------------------------------------------------- |
| Inverted index + BM25 | within 1.0 nDCG@10 of Lucene on 5 BEIR datasets            | Pyserini BM25, `k1 = 0.9`, `b = 0.4`               |
| HNSW                  | recall@10 of 0.95 on 1M vectors at 5k QPS, p99 under 20 ms | brute force (recall); hnswlib (build time, memory) |
| Hybrid + reranker     | +5 nDCG@10 over BM25                                       | our own BM25 on the same datasets                  |
| Answer layer          | 90% citation precision on 200 questions                    | hand judgements                                    |
| 2M-document demo      | end-to-end p99 under 100 ms                                | measured with a load generator                     |

Later roadmap rows built early (README "Targets" has the same list):

| Component           | Target                                              | Status                                         |
| ------------------- | --------------------------------------------------- | ---------------------------------------------- |
| Query understanding | autocomplete p99 under 10 ms                        | built and measured at 100k titles              |
| Live index          | updates visible within 60 s                         | built and measured at 120k documents           |
| Interleaving        | click-trained ranker wins 55% or more of pairs      | harness and click-trained ranker built; simulated users only |
| Learned sparse      | +4 nDCG@10 over BM25 on BEIR                        | met on the 13-dataset mean (results/splade13_outcome.json) |
| Answer layer v2     | 95% citation precision, under 2% unsupported claims | built; evaluation with model judges            |
| Distributed index   | 50M documents, 10k QPS, p99 under 50 ms             | coordinators and a shard server compiled; measured across processes on one machine only |

## 6. Risks

- Tokenizer drift from Lucene. Small differences in word segmentation, stop list or stemmer produce nDCG differences that look like index bugs. Mitigation: `tests/test_analyzer_lucene.py` compares our token streams with Lucene's (via Pyserini) on a committed sample of SciFact documents and requires at least 99% identical; `results/analyzer_agreement.json` has the full 2,000-document comparison.
- Memory on 1M vectors. 1M × 384 × 4 bytes is 1.5 GB for the vectors alone, plus the graph (about 1M × 32 × 4 bytes at `M = 16`). Fits in 16 GB with room for brute-force ground truth, but the 2M-document demo with both indexes will need care. Mitigation: `f32` only this quarter, memory-map the index files, quantise later.
- Embedding throughput. Encoding 1M abstracts with MiniLM on this machine is on the order of ten minutes on the GPU path; 2M is twenty. Acceptable, but it rules out larger models for the demo corpus this quarter.
- Reranker fine-tuning time. MS MARCO fine-tuning of a 6-layer cross-encoder on a laptop is hours per epoch. Mitigation: zero-shot checkpoint first, fine-tune on a subsample, report both.
- Citation-precision judging is manual. 200 questions × several citations each is a few hours of labelling. Mitigation: label once, check the judgements into the repo, never regenerate silently.
- Scale claims that outrun the machine. 10k QPS and 50M documents are next quarter's distributed targets and are explicitly not claimed here.

## 7. Out of scope this quarter

Built ahead of schedule and no longer out of scope: sharding and replication, query understanding, click logging with interleaving, incremental (live) index updates, and the public-demo path. Still open: the fine-tuned reranker, learning to rank from real (not simulated) clicks, which needs real traffic, product quantisation, the 50M-document corpus (needs more than one machine) and the 100M-vector point (section 8).

## 8. The 100M-vector study, scaled to this machine

The roadmap asks for recall@10 of 0.97 at 100M vectors with memory and build time within 1.5x of hnswlib. This Mac has 16 GB of unified memory shared with other projects, so the study is sized from measured bytes per vector, not from the target.

**Measured cost per vector.** The 100k-vector index reports 166,863,260 bytes (`results/hnsw_100000.json`, `memory_bytes_reported`). The float32 vectors are 100,000 x 384 x 4 = 153,600,000 bytes, so the graph at `M = 16` is 133 bytes per vector: 32 layer-0 links of 4 bytes, a length byte, and about 4 bytes of upper layers. The graph cost does not depend on dimension.

| Configuration | Bytes per vector | Fits in a 10 GB budget | 100M vectors need |
|---|---:|---:|---:|
| 384-d float32 + graph (today's index) | 1,669 | about 6M | 167 GB |
| 384-d int8 + graph | 517 | about 19M | 52 GB |
| 96-d float32 + graph (DEEP benchmark vectors) | 517 | about 19M | 52 GB |
| 48-byte PQ codes + graph, rerank from SSD | 181 | about 55M | 18 GB |
| 32-byte PQ codes + `M = 8` graph (estimate), rerank from SSD | about 99 | about 100M | 10 GB |

The 10 GB budget leaves room for the OS and the other projects on the machine. The last two rows also need a product-quantisation codebook and full vectors on the SSD for reranking (DiskANN style); neither is built, and `M = 8` costs recall that would have to be measured.

**What runs here.**

1. 1M arXiv CS vectors at 384 dimensions, float32 (vectors already embedded): ours against hnswlib, the same columns as the 100k table.
2. DEEP 10M (96-dimensional public benchmark vectors from the big-ann-benchmarks suite, about 3.8 GB as float32, free download): ours, hnswlib and FAISS-HNSW, each built in its own process so peak RSS is per library. This is the largest standard benchmark size where all three fit side by side in the budget, and it is where the 1.5x memory and build-time comparison is made.
3. Recall and build time at 1M, 2M, 5M and 10M of DEEP, to give the scaling curve the 100M point would sit on.

Items 2 and 3 run on free Kaggle CPU sessions (4 vCPU, about 30 GB, 12 h), not on this Mac: `scripts/kaggle-deep10m.sh` pushes one kernel per library at 10M and one for the 1M/2M/5M curve (`scripts/kaggle_deep10m.py`, `search_engine.bench.deep`). M = 16, ef_construction = 200 and ef in {10, 20, 40, 80, 160, 320, 640} for every library, all threads of the session. Ground truth is exact L2 by numpy brute force in each kernel, saved with its sha256 and checked against the big-ann-benchmarks deep-10M ground truth. Kaggle timings are relative comparisons within one session, never absolute numbers; recall and memory carry over.

**What does not run here.** The 100M point itself. In RAM it needs about 52 GB for 96-dimensional vectors and 167 GB for 384-dimensional ones. The cheapest way to measure it is one rented memory-optimised machine for an afternoon (priced in `HANDOFF.md`); the free alternative is product quantisation plus an on-disk rerank, which is a new component and a different study. The README reports the scaled study and names the 100M point as not measured until one of those happens.

## 9. Document order for the 50M slow tail (recursive graph bisection)

**Why.** The Distributed index row asks for a p99 under 50 ms at 50M documents. One runner's 50M index answers in a p99 of 93.6 ms on one thread and 130 ms with every vCPU busy (`results/marco_v2_cost.json`). The slowest 1% of queries take about 3.9 million MaxScore steps each, nearly all of them candidates from long essential lists that no non-essential list can lift into the top 10. Two levers on the evaluator have been measured and kept off: block-max MaxScore was slower (1.14 of plain MaxScore's time overall at 50M, 1.60 on the slowest 1%), and high tiers did not move HotpotQA's slowest 1%. Both depend on block bounds, and a block's bound is only as tight as the documents that share it. With documents in arbitrary order, every 128-posting block of a long list holds some high-scoring posting, so the bounds rarely let a block go.

**The lever.** Renumber the documents so that documents sharing terms sit together: recursive graph bisection (BP; Dhulipala et al., KDD 2016, as implemented in PISA and reproduced by Mackenzie et al., ECIR 2019). BP splits the collection in two, swaps documents between the halves while that lowers an estimate of the bits the postings would take as gaps, and recurses. It changes no score and no result: every document keeps its terms and length, and the collection statistics are unchanged. Only which of several documents tied at the k-th score is returned can differ, since ties follow the internal id. The literature reports smaller indexes everywhere and faster block-max evaluation (WAND and its variants) after BP; for plain MaxScore, which never skips a block, the step count barely depends on order, so any gain there would come from memory locality.

**Built.** `InvertedIndex.bp_order(min_df, iterations, depth)` (Rust, `inverted_index/reorder.rs`): deterministic, terms of fewer than `min_df` documents left out, local term ids per part so the degree arrays fit the part, the halves of a split run in parallel, 20 rounds per split at most and `log2(documents) - 5` levels by default (parts of about 32 documents, PISA's default). `permuted(order)` builds the same index under the new ids (packed when the source is); `log_gap_bits` is BP's cost estimate. Tests: a permuted index returns the same documents with the same scores bit for bit at every k up to all matches, on both formats and under every evaluator; BP on interleaved topics groups them; the identity order saves the same file byte for byte.

**Measured first on BEIR, then at 50M.** `bench/bp_ab.py` builds one BEIR index, renumbers it with BP, keeps both loaded and compares the evaluator arms on each: per query the exact top 10 (scores bit for bit, documents above the 10th score equal; ties at it reported as identical or tie-only), the exact work counters, rounds of whole passes on each order, and each query timed four times back to back (original, BP, BP, original, mirrored on every other query). It records BP's wall and CPU time and peak resident memory, and the packed postings' size in both orders. The datasets are HotpotQA (5.2M passages, the slow tail the earlier evaluator work measured) and NQ (2.7M), each planned as one measurement job of about 20 minutes and one BP repeat job on another runner (first planned at about 10 minutes a job, before the DBPedia sizing run). The prediction (`results/bp_ab_prediction.json`) is frozen before those runs. The 50M run follows only if the BEIR result says an evaluator on BP order beats `maxscore+nt+pf8` on the original order on the slowest 1%, and its own prediction includes BP's time and memory at 50M on a 16 GB runner as a claim, because that may be the real limit.

**Result on BEIR (2026-12-21).** Scored in `results/bp_ab_outcome.json` against the prediction frozen at 9a5e7b8: 20 of 27 claims held, every top 10 exact, BP's order repeated on a second runner for both datasets. On HotpotQA block-max WAND did 0.553 of its steps on BP order and its slowest 1% ran at 0.846 of the baseline's on the original order, the decisive claim; the baseline itself gained only memory locality (0.924 of its time, 1.07 times the steps). On NQ, whose corpus order already keeps an article's passages together, BP made every arm slower (baseline 1.17 times its time). So BP is not a free win: it helps where the original order carries no grouping. The 50M prediction comes next, as the rule says, and first measures whether MS MARCO v2's file order already groups a document's passages (the gap-cost estimate before and after BP at 50M), with BP's wall time and peak memory at 50M as claims. The HotpotQA job took about two hours, not the planned twenty minutes; the 50M plan sizes its timing from a full pass, not a sample.

**Grouped corpora and the 50M decision (2026-12-21).** MS MARCO v2's first 50M passages come grouped by source document (91.6% of adjacent pairs share one, every document a single run; `results/marco_v2_order.json`), NQ's case. Whole-collection BP as built would also not fit a 16 GB runner at 50M: 4.72 GiB at HotpotQA's 134M postings is about 49 GiB at 1.389B if linear, and the code holds the unpacked postings (11.1 GB), the forward index (about 5.6 GB) and the permuted copy (11.1 GB) at once, about 28 GB. Document-level BP (`bp_order_grouped`: a document's passages one node, kept together in file order) was tested on NQ first against a frozen prediction (`results/bp_doc_outcome.json`, 7 of 11 held, exact): the baseline took 1.150 of its file-order time and block-max WAND 1.043, level with passage-level BP, with MaxScore fully scoring 2.01 times as many documents. The file order lets the threshold rise sooner, so reordering by shared terms costs more than its smaller gaps save. BP is closed for the 50M p99; `bp_order` and `bp_order_grouped` stay as tools (they shrink packed postings on ungrouped corpora: 0.923 on HotpotQA).

**Plan: the sharded 50M p99 (2026-12-21).** The row's own setup, measured at 50M on one 4-vCPU runner: MS MARCO v2's first 50M passages in 4 `se-shard` processes behind `se-coordinator`, against the same coordinator over one `se-shard` holding the whole index. All shards use the baseline evaluator (`SE_NORM_TABLE=1`, `SE_PREFETCH=8`). The claim is the one-client p99 over dev and dev2's 8,184 kept queries, the set behind the 115.4 ms in-process base. The loaded p99 is reported, not claimed: four shard processes per query on four vCPUs compete under load, which is the expected reason if it misses.

- *Split.* Contiguous ranges of 12.5M passages (shard j holds passages 12.5M·j to 12.5M·(j+1) in file order), not round-robin: the file order groups a document's passages (`results/marco_v2_order.json`) and on NQ that grouping beat every reordering (`results/bp_doc_outcome.json`); a round-robin split would scatter it.
- *Build.* Four worker processes at once, one per shard, each streaming only its tar members (every one of the first 25 files holds 2,000,000 passages, `results/marco_v2_scale.json`; a file a worker reads to its end must hold that many, else the run stops) and writing parts of 500,000 passages. Shard j's 25 parts merge into its file; all 100 parts merged in order give the whole index, byte for byte the file one serial parts build writes (the merge invariant), so the part boundaries match `marco_v2_scale`'s.
- *Memory (16 GB runner).* Build: four workers at `marco_v2_scale`'s 0.32 GB part peak each (1.3 GB), then the merges one at a time; the whole merge peaked at 8.9 GB resident, 3.2 GB of it anonymous (`marco_v2_scale.json`, phase `merge`). Measurement: the whole file is 5.06 GB and the four shard files about as much again, so warm timing needs about 10.3 GB of page cache plus the processes' heaps (a norm table is 4 bytes a passage, 0.2 GB per 50M; `marco_v2_cost`'s loaded 50M index held 0.10 GB anonymous). That is about 11 GB of 15.6 GiB, so both copies stay cached; each server's major faults are recorded per phase, and faults in the timed pass would mean a copy was evicted. The in-process reference index is searched first and dropped before the servers start (its pages stay cached for the whole-index server).
- *Measurement.* Three coordinators over the same processes: `W` (the whole index), `S1` (4 shards, one round) and `S2` (4 shards, `SE_COORD_LEAD=1`). Every coordinator gets an untimed warm pass over every query (a partial warm leaves statistics fetches in the timed rows). The one-client pass sends each query to the three in a mirrored order rotated per query (for example W, S1, S2, S2, S1, W), one request at a time from one Python client, so each arm is timed twice per query and the paired per-query ratios come from the same moment. Every answer is checked against `W` and `W` against the in-process search (identical, or equal up to the order of tied scores). Then loaded closed-loop rows at 4 and 8 clients per arm, in two rounds (forward, then back).
- *Job length.* About 35 minutes on one runner: setup 6, build about 8 (the serial build took 18), merges 3, reference 1, warm-up 3, the one-client pass about 10, loaded rows 5. The index cannot be built in another job, since offload jobs have no token to pass artifacts. The JSON is written after every phase and every 500 queries of the one-client pass, so a killed runner loses at most that.

**Result: the sharded 50M p99 (2026-12-21).** Offload 50783078781 (Intel Xeon 6975P-C, `results/shard50m_outcome.json`): 8 of 11 held, every answer exact. Four shards gave one client a p99 of 51.4 ms against 94.9 ms for the whole index in one process (0.541 of it), missing the 50 ms target by 1.4 ms and beating the plan's 54 to 67 ms estimate. The query set was not the planned one: the plan named the base's 8,184 queries, but the harness timed the 5,777 with a judged passage in the prefix (the base times every dev and dev2 query), so the p99 is over that subset. Under load no arm comes near 50 ms (at 4 clients the two-round arm served the most, 188 q/s at a 119 ms p99). The memory plan held: no major faults in the timed pass, and the four range builds at once took 460 s against the serial 1,088 s.

**Plan: four shard runners (2026-12-21).** The next step after the 51.4 ms miss: each shard on a runner of its own, so a shard's search gets a core instead of sharing two cores with three others, timed over every dev and dev2 query (8,184, the base's set; the first run timed only the 5,777 with a judged passage). Multi-host follows exchange-engine PR 136.

- *Runners.* One workflow run (`.github/workflows/shard-hosts.yml`, triggered only by a push to `claude/shard-hosts-run`, never on pull requests or main) with sixteen slot jobs, each a 4-vCPU ubuntu runner, of which five in one region become `hub` and `shard0` to `shard3` (see *Tunnel*) and the rest stop after the election. Every slot records its CPU model, vCPUs, cloud and region (from the instance metadata service) and its mapping in `tunnel_slot<k>.json`, with the roles and the number of spare slots, whose runner minutes are the election's cost. The selection is a condition of the result: runners are chosen by NAT type, which so far means Azure runners, and the outcome names each chosen runner's cloud, region and CPU model.
- *Tunnel.* A star of WireGuard links around the hub (hub 10.99.0.1, shard j 10.99.0.(11+j)), opened as exchange's probe does: one UDP socket per runner, its public mapping from two STUN servers (same mapping from both, so the NAT maps per source port), addresses and WireGuard public keys exchanged as run artifacts, a UDP hole punch, then kernel WireGuard on the punched port (the hub holds four peers on one port). Every slot publishes its card at once; the cards in the election are those GitHub received within 10 minutes of the run's start (by the artifacts' own `created_at`, so every slot reads the same set), and a slot still queued then stands down. Dry run 50812695430 waited for all sixteen instead: one slot queued 26 minutes behind other jobs on the account's 20, the others gave up, and the elected hub left with them. Each slot takes the same role from the same cards (`tunnel.assign`): of the slots whose card has one mapping from both STUN servers, those in the region with the most of them (ties to the lowest slot) give the hub and the next four the shards, in slot order; the others are spares. With no region holding five, every slot stands down before any build: the run stays green, records `aborted`, times nothing and spends no attempt. Two dry runs with ten slots and no region rule (50805372885, 50807842156) connected across regions with 15 to 59 ms round trips, most of the 50 ms budget, so the row is timed within one region only. Every elected runner punches for 30 s, then brings up WireGuard and pings each peer until it answers (up to 180 s), because a peer that started its punch later still holds the port for a while. The first attempt (run 50797964126) punched 120 s on the hub and 60 s on the shards and pinged only 4 s: every punch got all its pongs (2 to 41 ms round trips), but each shard gave up while the hub still held its port, and tore its tunnel down before the hub's came up. The second attempt (run 50801234697, with the fix) gave three of the five jobs AWS runners in us-west-2 (public addresses 3.42.157.x) whose NAT gave each STUN server another port, so no punch could reach them; the hub and shard0 were Azure runners in eastus2 with one mapping. A job cannot choose its pool, so the workflow starts ten slots and elects five. Exchange PR 136 needed none of this: its six runs (2026-12-17) all drew Azure runners, with no retry, port choice or relay. Before a scored run, a push to `profile/try-shard-hosts-tunnel` runs the election and tunnel alone (no build; its jobs may fail without failing the run) until it connects. While a runner waits, a STUN request every 20 s keeps its mapping open; once up, WireGuard's one-second keepalive does. Each private key is made by root into a root-only file and never printed, uploaded or read by the scripts; the interface is removed and the key shredded at the end of every job, whatever happened.
- *Shards.* Shard runner j builds only its 12.5M range (its tar members, four worker processes over part-aligned sub-ranges, merged into one file), records the file's sha256, and serves it with `se-shard` on its tunnel address (`SE_SHARD_THREADS=4`, `SE_NORM_TABLE=1`, `SE_PREFETCH=8`) plus a small control server (its facts, the shard process's CPU and faults, a 48-byte TCP echo, stop). It also times its shard in process over every query on one thread, the speed of its CPU on its own work.
- *Hub.* Builds all 50M as the first run did (four ranges at once, then the four shard files and the whole index); each local shard file's sha256 must equal its remote twin's, so the remote shards hold exactly the local ones. It times each local shard in process the same way, so each remote/local ratio says how much the CPU mix moves a shard's search. Then the in-process reference over every query, and three coordinators: `W` (one `se-shard` over the whole index on the hub), `S1L` (the four local shards, the first run's S1) and `S1R` (the four remote shards over the tunnel).
- *Network.* Before and after the timed passes: 200 TCP ping-pongs of 48 bytes and 200 `GET /health` requests to each remote shard. Exchange's runners landed in different Azure regions with 12 to 60 ms round trips, so the gross p99 will mostly be the network's. A one-round query waits on all four shards at once, so it pays the slowest shard's round trip once: S1R's p99 is reported gross and net of the slowest shard's median ping-pong (the mean of its before and after figures). The pass also records every runner's TCP segments sent and retransmitted: one lost segment costs at least a 200 ms retransmit timeout, which the median does not remove.
- *Timing.* As the first run: every query to W, S1L and S1R in a rotated, mirrored order from one client on the hub, every answer checked against W and W against the in-process search, then loaded closed-loop rows at 4 and 8 clients per arm in two rounds.
- *Memory.* Hub: as the first run, which held both copies cached with no major faults (about 10.3 GB of page cache on a 16 GB runner). Shard runner: one 1.26 GB shard file and a 50 MB heap, plus the build's four workers at about 0.45 GB each (the first run's worker peaks).
- *Job length.* Shard runners: about 12 minutes to ready, then serving until the hub stops them. Hub: about 50 minutes, longer than the first run because each S1R request waits a network round trip (about 8,184 x 2 x 40 ms of the one-client pass). The JSON is written after every phase and every 500 queries and uploaded as an artifact even if the job fails. Five runners for about an hour of a free public repository's minutes.
- *Mixed CPU models.* S1R's critical path is its slowest shard's search, on whichever CPU that runner got, and W runs on the hub's CPU, so S1R against W mixes CPU models. S1L against W does not (one runner), and the in-process remote/local ratios measure how much each shard's CPU differed from the hub's; the outcome states the S1R figures with those ratios beside them.
