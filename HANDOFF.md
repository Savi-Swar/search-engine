# HANDOFF: things only Savi can do

Kept current by the session building this repo. Each item says what is blocked and what unblocks it.

## 1. LLM for the answer layer: free default chosen, paid option proposed (2026-12-03)

No `ANTHROPIC_API_KEY` is set and the `claude` CLI reports "Not logged in" from a non-interactive shell, so the answer layer defaults to a local open model through Ollama (`brew install ollama`, model `qwen2.5:3b-instruct`, ~2 GB, runs on Metal, costs nothing). This is what the demo and the citation-precision eval use.

Paid option, for when answer quality matters more than cost: the Messages API via the official SDK is already wired in (`SE_LLM_BACKEND=anthropic`, default model `claude-opus-5-5` at $4 / $20 per million input / output tokens). The 200-question eval sends about 2k input tokens and 150 output tokens per question, roughly $2 per full run; a public demo at 5,000 answers a day would be about $50 a day at that model, or about $1.50 a day on `claude-haiku-5-5`. To enable: put `ANTHROPIC_API_KEY=...` in a gitignored `.env`. No account was created and nothing was spent.

## 2. Human judgements for citation precision: closed, no hand labelling (Savi, 2026-12-04)

Savi decided not to label any pairs, in chat on 2026-12-04: "i dont wanna hand label anyt". The model judge is instead measured against public human attribution labels: ALCE's human citation evaluation and AttributionBench's permissively licensed sources (`eval/judge_validation/README.md` lists each source, its licence and the paper). The README reports both judges' precision, recall, specificity and kappa against those labels (7B judge: kappa 0.52; Llama 8B: 0.35). A citation precision corrected for the judge's error was attempted and is not identifiable: the 7B judge accepts more of our pairs (0.901) than its measured recall (0.814) allows, so its error rates on other systems' citations do not transfer to ours. The roadmap's human-judged 90% therefore stays unmeasured; nothing here needs Savi.

## 3. Public demo: the tunnel (approved 2026-12-03, runs after the 2M demo build; Pages done 2026-12-03)

Savi approved the tunnel run through the control session on 2026-12-03; this session runs it once `data/demo` is built in a quiet slot. The API then runs with `SE_PUBLIC=1` (read-only endpoints, rate limit, no `/answer`). What follows is how to run or stop it yourself.

GitHub Pages is on (Actions build, `.github/workflows/pages.yml`), enabled by this session after you approved sessions publishing to saviturswarup.com. The page is live at https://saviturswarup.com/search-engine/ and, with no API reachable, shows a "Live demo offline" notice, recorded searches and the measured-results tables, all loaded from committed `results/*.json`.

**Running now (since 2026-12-06 17:04Z):** the live demo runs from the worktree `~/Projects/search-engine-diskserve`, detached at `b3f5e9d` (the memory-mapped index, #24), not from the main checkout. Do not remove that worktree while the demo is up. Restart from it with `scripts/demo-tunnel.sh --dir ~/Projects/search-engine/data/demo --publish`. Rollback: `data/demo/bm25.idx.v1` is the pre-upgrade index file; to go back, stop the script, `mv bm25.idx.v1 bm25.idx` in `data/demo`, and start it from a checkout before #24. That backup is deleted after a day of healthy `/health` checks.

Left for you, because it exposes a server on your laptop to the internet:

1. When you want the demo live: `scripts/demo-tunnel.sh --dir data/demo --publish`. It starts the API on localhost, opens a Cloudflare quick tunnel (no account; `cloudflared` is installed from Homebrew), prints the public URL, and pushes `docs/api.json` so the page follows (the push redeploys Pages). It exposes only the search API, on a random hostname, for as long as the script runs. Ctrl-C stops it; the page then falls back to the offline state within a few seconds of loading, so leaving the stale URL in `docs/api.json` is harmless, or reset it to `{"api": ""}`.
2. Without publishing anything: run the script without `--publish` and open the printed `?api=` link yourself.

The 2M-document demo index (`data/demo`) and its embeddings are built in a quiet-machine slot by this session; until then `data/demo` does not exist and the script says so (`data/demo-small`, a local test build, works). A stable hostname would need a Cloudflare account and a domain (about $10 a year); not needed, not done.

## 4. The 100M-vector point: priced proposal (2026-12-03)

The 100M-vector ANN measurement does not fit this Mac: 100M vectors at 96 dimensions need about 52 GB in RAM, and at 384 dimensions about 167 GB (`DESIGN.md` section 8 has the measured bytes per vector). The scaled study (1M arXiv, DEEP 10M) runs here for free.

Cheapest way to measure the real 100M point: one AWS `r7i.4xlarge` (16 vCPU, 128 GiB) on demand for one working session, for DEEP 100M (96 dimensions) with ours, hnswlib and FAISS built one after another. `r7i.2xlarge` (64 GiB) lists at $0.5292 an hour on demand in us-east-1; the 4xlarge is twice the size at the same per-unit rate, about $1.06 an hour. A 12-hour session plus a 200 GB disk is about $14. Spot pricing would be lower and can be interrupted. Prices from third-party trackers on 2026-12-03 (instances.vantage.sh, calculator.holori.com); check the AWS price page before deciding. Nothing has been created or spent; this needs your go-ahead and your account.

## 5. Search Console: verify the domain and submit the sitemap (one-time, 2026-12-04)

So that search engines index the demo page. Only the domain owner can do this:

1. Open https://search.google.com/search-console, add a **Domain** property for `saviturswarup.com`, and add the TXT record it shows at the DNS host (Spaceship, where the domain's nameservers are). Verification finishes once the record propagates.
2. In the property, open Sitemaps and submit `https://saviturswarup.com/search-engine/sitemap.xml` (deployed with the page).
3. Optional, same steps: Bing Webmaster Tools (https://www.bing.com/webmasters) can import the property from Search Console in one click.

Free; nothing to pay. A root `robots.txt` with `Sitemap:` lines for every project would live in the `savi-swar.github.io` repository, which all projects share; this session has not edited it.
