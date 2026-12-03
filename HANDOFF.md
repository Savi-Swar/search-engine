# HANDOFF: things only Savi can do

Kept current by the session building this repo. Each item says what is blocked and what unblocks it.

## 1. LLM for the answer layer: free default chosen, paid option proposed (2026-12-03)

No `ANTHROPIC_API_KEY` is set and the `claude` CLI reports "Not logged in" from a non-interactive shell, so the answer layer defaults to a local open model through Ollama (`brew install ollama`, model `qwen2.5:3b-instruct`, ~2 GB, runs on Metal, costs nothing). This is what the demo and the citation-precision eval use.

Paid option, for when answer quality matters more than cost: the Messages API via the official SDK is already wired in (`SE_LLM_BACKEND=anthropic`, default model `claude-opus-5-5` at $4 / $20 per million input / output tokens). The 200-question eval sends about 2k input tokens and 150 output tokens per question, roughly $2 per full run; a public demo at 5,000 answers a day would be about $50 a day at that model, or about $1.50 a day on `claude-haiku-5-5`. To enable: put `ANTHROPIC_API_KEY=...` in a gitignored `.env`. No account was created and nothing was spent.

## 2. Human judgements for citation precision (open, 2026-12-03)

The 200-question set over the arXiv CS corpus is in `eval/answers/questions.jsonl` with model-judged support labels in `results/answer_eval_3b.json` (3B model) and the probe files `results/answer_eval_probe20_*.json`. The roadmap metric is *human*-judged citation precision; the model-judged number is labelled as such in the README until you spend the hour or two labelling `eval/answers/judgements_todo.jsonl` (one line per cited sentence: `supported` yes/no).
