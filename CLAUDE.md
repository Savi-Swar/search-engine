# search-engine

Search and ranking engine with AI answers, built from the inverted index up. Rust core (`crates/searchcore`) exposed to Python through pyo3 (`crates/py` builds `search_engine._core`); Python package in `src/search_engine` for datasets, evaluation, benchmarks, models and serving. Plan and evaluation rules: `DESIGN.md`. Measured results: `README.md` and `results/*.json`.

## Commands

```bash
uv sync                      # builds the Rust extension via maturin, installs dev deps
uv sync --group bench        # adds torch, sentence-transformers, hnswlib, pyarrow, psutil
uv run pytest                # Python tests (tests/)
cargo test -p searchcore     # Rust unit tests
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
uv run ruff check . && uv run ruff format --check .
```

Benchmarks (local only, write `results/*.json`, data in gitignored `data/`):

```bash
uv run python -m search_engine.bench.beir_bm25 scifact nfcorpus fiqa --reference results/pyserini_bm25.json
uv run python -m search_engine.bench.embed --n 100000 --queries 1000
uv run python -m search_engine.bench.hnsw --vectors data/vectors/arxiv_cs_100000.npy
scripts/kaggle-deep10m.sh push [SHA] | status | fetch   # DEEP 10M vs hnswlib/FAISS on Kaggle CPU (PARTS="ours hnswlib faiss scaling")
```

After editing Rust, run `uv sync` again (or `uv run` which re-syncs) so the extension rebuilds; `uv run --no-sync` skips that.

## Architecture

- `crates/searchcore/src/analyzer.rs` + `porter.rs`: Lucene `EnglishAnalyzer` clone (UAX#29 words, lowercase, 33 stop words, possessive strip, original Porter stemmer).
- `crates/searchcore/src/inverted_index.rs`: sorted dictionary, postings as `(doc, tf)` slices, document-at-a-time BM25 (Lucene formula, exact lengths, k1=0.9 b=0.4 default), evaluated with MaxScore by default; block-max WAND (`block_max`) and exhaustive scoring (both flags off) give the same top-k, and tests compare against exhaustive explicitly.
- `crates/searchcore/src/hnsw.rs`: HNSW with parallel insert (per-node RwLock, merged link sets), heuristic neighbour selection, frozen flat adjacency for lock-free search; cosine, L2, inner product. Index file version 2 puts the vectors at a 64-byte aligned offset ahead of the graph so `Hnsw::load` memory-maps them (`vectors_mapped`); version 1 files still load onto the heap; `save` writes a temporary file and renames it over the old one. Version 3 is version 2 with the vectors stored as float16 or int8 (`save(path, storage="f16"|"i8")`; the header padding names the storage and the int8 scale); the graph is always built in float32, and search converts each stored row inside the distance kernel (`distance_f16`, `distance_i8`). `will_need()` issues `madvise(WILLNEED)` on the mapped vectors (`SE_DENSE_WILLNEED=1` in the server).
- `src/search_engine/live.py`: live index of immutable segments; one writer per directory (an exclusive `flock` on `LOCK`, held until `close()`, the end of a `with` block, or garbage collection; a second `LiveIndex` on the directory raises `LiveIndexLocked`, even in the same process, so tests close an index before reopening it); `open` refuses a manifest naming missing segments (`LiveIndexDamaged`, also checked at server start); writes after `close()` raise `LiveIndexClosed`; `record_docs` appends titles and texts to `crawl_docs.jsonl` under the write guard (the crawler and `POST /index` call it; `Engine.from_env` loads it with `read_doc_log`, which skips unreadable lines; merge compacts it), and the server's lifespan stops the crawler and closes the live index at shutdown; `serve.get_engine` builds the Engine once under a lock, and with `SE_LIVE_INDEX` set the server builds it at start, so a held or damaged directory stops the start; add, delete, refresh and merge hold one `RLock`; searches do not take it, and `InvertedIndex.delete` takes `&self` (tombstones are an `Arc<Vec<bool>>` behind a `RwLock`, snapshotted by each search) so a delete never conflicts with a search's borrow; the scoring switches (`maxscore`, `block_max`, `lucene_norms`) are atomics copied by each search, and setting `block_size` while a search runs raises a clear `RuntimeError`; it stores the segments through `segment_store.SegmentStore` (`DirectoryStore` by default, `RkvStore` when `SEARCH_STORE=rkv://host:port,...`). `rkv.py` is the client for storage-engine's rkv protocol (golden frames in `tests/fixtures/rkv-protocol-vectors.json`, vendored from storage-engine `docs/protocol-vectors.json`; `python -m search_engine.rkv` is the driver for its conformance kit). `tests/fake_rkv.py` is an in-process node for tests. Tests about file names carry `@pytest.mark.file_backend_only` and are skipped under another store. CI (`ci.yml`) runs the suite as a matrix `store: [dir, rkv]`; the rkv leg uses storage-engine's `rkv-cluster` action and sets `SEARCH_STORE`. The action and the source it builds are pinned to one storage-engine commit (two SHAs in `ci.yml`, kept equal by a test); bump both together with the vendored vectors file.
- `src/search_engine/beir.py`, `evaluation.py`: BEIR loading in native format; nDCG@10 / recall@100 matching `trec_eval`.
- `src/search_engine/bench/`: benchmark scripts; each writes JSON into `results/` and prints a Markdown table.

## Gotchas

- Pyserini reference runs need Java 21: `JAVA_HOME=/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home` and a dummy `OPENAI_API_KEY=unused` (it imports the OpenAI client at startup). Topic files are passed as local `.tsv` because the anserini-tools URLs it fetches by name 404.
- The pyo3 crate links with `-undefined dynamic_lookup`; `cargo build` of the workspace root fails to link on macOS, which is expected. Build the extension through `uv sync`/maturin and test Rust with `cargo test -p searchcore`.
- Benchmarks never run in CI. Every README number names the machine and the noise floor.
- `MATURIN_PEP517_ARGS="--profile dev" uv sync` gives a fast debug build for running tests, but a later plain `uv sync` does **not** rebuild it; before any benchmark run `uv sync --reinstall-package search-engine`. Every results JSON records `machine.extension_build` (`release`, `debug` or `unknown`, by comparing the imported extension with `target/<profile>/lib_core.dylib`); never publish a number from a `debug` run. The extension (`src/search_engine/_core.abi3.so`) is build output and gitignored; CI builds its own. `CARGO_BUILD_JOBS=2` keeps builds polite on the shared machine.
- Query understanding (`crates/searchcore/src/query.rs`): `Speller` is SymSpell (symmetric deletes, Damerau-Levenshtein verify, max distance 2), `Autocomplete` is a sorted table with precomputed top-k for 1- and 2-character prefixes. Both work on surface words (`surface_words`), not stems.
- Demo site: `docs/index.html` (Pages, deployed by `.github/workflows/pages.yml` via `python3 scripts/build_site.py`). It must never hard-code a result: tables load from `results/*.json` at runtime, offline mode shows `results/demo_examples.json`; `tests/test_site.py` enforces it. `docs/api.json` stays `{"api": ""}` on main unless a tunnel run publishes it; while a tunnel is being replaced the run publishes `{"api": "", "status": "down", "since": ...}` and the page says the demo is temporarily down. Tunnel events (down, each failed attempt with cloudflared's HTTP status, up) go to `$DIR/tunnel-events.log`; retries back off from 30 s, doubling to a 10-minute cap, for 12 attempts. The demo's primary front is the Tailscale Funnel `https://nanoserve.tail0904da.ts.net:8443` (to `127.0.0.1:8000`; `tailscale funnel --https=8443 off` removes it); a quick tunnel is only the fallback while the Funnel's `/health` does not answer, and the script returns to the Funnel when it does. The script writes the live front (`funnel` or `cloudflare`) to `$SE_FRONT_FILE`, and the API keys its rate limit on that front's header only (`PublicLimits.client`). This Mac's tailscaled is nanoserve's LaunchAgent (`com.nanoserve.tailscaled`, socket `~/.local/share/tailscale/tailscaled.sock`, so the CLI needs `--socket=`); never change its 443 entry, which is nanoserve's. `scripts/demo-tunnel.sh` takes the tunnel URL and the publish check from `scripts/tunnel-lib.sh`: cloudflared's API host (`api.trycloudflare.com`) is never a tunnel URL, and no URL is accepted or published until `/health` answers through it.
- README numbers: tables between `<!-- BEGIN GENERATED: name -->` markers are rendered from `results/*.json` by `uv run python -m search_engine.readme` (`--check` fails on drift); every other number in README.md must have an entry in `tests/readme_numbers.toml` mapping it to a value in a committed results file. `tests/test_readme_numbers.py` enforces both in CI.
