# HANDOFF: things only Savi can do

Kept current by the session building this repo. Each item says what is blocked and what unblocks it.

## 1. LLM for the answer layer: free default chosen, paid option proposed (2026-12-03)

No `ANTHROPIC_API_KEY` is set and the `claude` CLI reports "Not logged in" from a non-interactive shell, so the answer layer defaults to a local open model through Ollama (`brew install ollama`, model `qwen2.5:3b-instruct`, ~2 GB, runs on Metal, costs nothing). This is what the demo and the citation-precision eval use.

Paid option, for when answer quality matters more than cost: the Messages API via the official SDK is already wired in (`SE_LLM_BACKEND=anthropic`, default model `claude-opus-5-5` at $4 / $20 per million input / output tokens). The 200-question eval sends about 2k input tokens and 150 output tokens per question, roughly $2 per full run; a public demo at 5,000 answers a day would be about $50 a day at that model, or about $1.50 a day on `claude-haiku-5-5`. To enable: put `ANTHROPIC_API_KEY=...` in a gitignored `.env`. No account was created and nothing was spent.

## 2. Human judgements for citation precision (open, 2026-12-03)

The 200-question set over the arXiv CS corpus is in `eval/answers/questions.jsonl` with model-judged support labels in `results/answer_eval_3b.json` (3B model) and the probe files `results/answer_eval_probe20_*.json`. The roadmap metric is *human*-judged citation precision; the model-judged number is labelled as such in the README until you spend the hour or two labelling `eval/answers/judgements_todo.jsonl` (one line per cited sentence: `supported` yes/no).

## 3. Public demo: turn on GitHub Pages and run the tunnel (open, 2026-12-03)

Everything is built and checked locally; the two steps left publish things, so they are yours.

1. Turn on Pages for the repository, serving `main` from `/docs` (Settings, Pages; or `gh api -X POST repos/Savi-Swar/search-engine/pages -f source[branch]=main -f source[path]=/docs`). Free for public repositories. The page then lives at `https://savi-swar.github.io/search-engine/`.
2. When you want the demo up: `scripts/demo-tunnel.sh --dir data/demo --publish`. It starts the API on localhost, opens a Cloudflare quick tunnel (no account; `cloudflared` is installed from Homebrew), prints the public URL, and pushes `docs/api.json` so the page follows. It exposes only the search API, on a random hostname, for as long as the script runs. Ctrl-C stops it.

The 2M-document demo index (`data/demo`) and its embeddings are built in a quiet-machine slot by this session; until then `data/demo` does not exist and the script says so. A stable hostname would need a Cloudflare account and a domain (about $10 a year); not needed, not done.

## 4. The 100M-vector point: priced proposal (2026-12-03)

The 100M-vector ANN measurement does not fit this Mac: 100M vectors at 96 dimensions need about 52 GB in RAM, and at 384 dimensions about 167 GB (`DESIGN.md` section 8 has the measured bytes per vector). The scaled study (1M arXiv, DEEP 10M) runs here for free.

Cheapest way to measure the real 100M point: one AWS `r7i.4xlarge` (16 vCPU, 128 GiB) on demand for one working session, for DEEP 100M (96 dimensions) with ours, hnswlib and FAISS built one after another. `r7i.2xlarge` (64 GiB) lists at $0.5292 an hour on demand in us-east-1; the 4xlarge is twice the size at the same per-unit rate, about $1.06 an hour. A 12-hour session plus a 200 GB disk is about $14. Spot pricing would be lower and can be interrupted. Prices from third-party trackers on 2026-12-03 (instances.vantage.sh, calculator.holori.com); check the AWS price page before deciding. Nothing has been created or spent; this needs your go-ahead and your account.

