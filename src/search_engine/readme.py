"""README numbers come from committed results, never from memory.

    uv run python -m search_engine.readme           # re-render generated tables
    uv run python -m search_engine.readme --check   # exit 1 on drift or unmapped numbers

Two mechanisms:

* Every table of measured numbers sits between ``<!-- BEGIN GENERATED: name -->``
  and ``<!-- END GENERATED: name -->`` and is rendered here from ``results/*.json``.
* Every other number in README.md (outside code, links and generated blocks)
  needs an entry in ``tests/readme_numbers.toml``: the exact text, a ``near``
  string that pins which occurrence is meant, and an ``expr`` over the results
  files whose formatted value must equal the text. Targets and definitions
  (``kind = "target"`` or ``"definition"``) are listed with a reason instead of
  an expression, so every number in the README is accounted for.

Rounding (2026-12-30): a number is rounded in the direction unfavourable to
the engine, never in its favour. An entry says which way with ``round =
"down"`` (a speed-up, a gain, a quality score, a lower bound) or ``round =
"up"`` (a cost, a latency, a loss, an "at most" bound); its ``expr`` then gives
the unrounded value, and the checker rounds it that way at ``fmt``'s precision
(``directed``). Entries without ``round`` are rounded to nearest by ``format``;
``UNDIRECTED_LIMIT`` caps how many rounded entries may still lack a direction,
so the count only falls.

Absence claims (2026-12-30): a sentence that says something was not measured,
not run or not claimed goes stale silently when a later run measures it. Every
such phrase (``ABSENCE``) in README.md prose and docs/index.html needs an entry
in ``tests/readme_absences.toml``: a ``near`` string holding the phrase, and
``contradicted_by``, the results files (globs under ``results/``) whose
existence would make it false. ``--check`` fails once one of them exists, so
the sentence is rewritten with the run that answers it. A re-run that would
write into a file that already exists (a harness's default output name, or a
file that merges new rows) is caught by ``unchanged``, a table of committed
files and their sha256: ``--check`` fails once one differs, so the claim is
re-read and the hash updated. A phrase that no run can contradict (a label, a
method choice, a quoted verdict) gives ``none = "reason"`` instead;
``NO_FILE_LIMIT`` caps those, so the count only falls. A glob is a guess at a
future run's file name: a run meant to answer a claim writes the name its
entry gives.
"""

from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import math
import re
import statistics
import sys
import tomllib
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from search_engine.bench.util import step_clean

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
README = ROOT / "README.md"
MANIFEST = ROOT / "tests" / "readme_numbers.toml"
ABSENCES = ROOT / "tests" / "readme_absences.toml"
PAGES = ROOT / "docs" / "index.html"


@cache
def J(name: str) -> Any:
    """A committed results file by stem, e.g. ``J("beir_bm25")``."""
    return json.loads((RESULTS / f"{name}.json").read_text())


def load1(name: str) -> float:
    return J(name)["machine"]["loadavg_at_start"][0]


# -- generated tables ---------------------------------------------------------


def beir_bm25() -> str:
    data = J("beir_bm25")
    ref = J("pyserini_bm25")
    rows = [
        "| Dataset | Docs | Queries | Pyserini (Lucene) BM25 | Ours, exact lengths | Delta "
        "| Ours, Lucene 1-byte norms | Delta | Ours R@100 / Pyserini R@100 "
        "| Build s (median, min-max of 5) | p50 / p99 ms | Threads / load at start |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["results"]:
        p = ref[r["dataset"]]
        b = r["build_seconds"]
        m = r["machine"]
        rows.append(
            f"| {r['dataset']} | {r['num_docs']:,} | {r['num_queries']:,} | {p['ndcg@10']:.4f} "
            f"| {r['ndcg@10']:.4f} | {(r['ndcg@10'] - p['ndcg@10']) * 100:+.2f} "
            f"| {r['ndcg@10_lucene_norms']:.4f} "
            f"| {(r['ndcg@10_lucene_norms'] - p['ndcg@10']) * 100:+.2f} "
            f"| {r['recall@100']:.4f} / {p['recall@100']:.4f} "
            f"| {b['median']:.2f} ({b['min']:.2f}-{b['max']:.2f}) "
            f"| {r['latency_ms']['p50']:.2f} / {r['latency_ms']['p99']:.2f} "
            f"| {m['rayon_threads']} / {m['loadavg_at_start'][0]:.1f} |"
        )
    return "\n".join(rows)


def beir_hybrid() -> str:
    rows = [
        "| Dataset | BM25 (ours) | Dense | RRF (delta) | BM25 + rerank (delta) "
        "| RRF + rerank (delta) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in J("beir_hybrid")["results"]:
        n = r["ndcg@10"]

        def d(key: str, n: dict = n) -> str:
            return f"{n[key]:.4f} ({(n[key] - n['bm25']) * 100:+.2f})"

        rows.append(
            f"| {r['dataset']} | {n['bm25']:.4f} | {n['dense']:.4f} | {d('rrf')} "
            f"| {d('bm25+rerank')} | {d('rrf+rerank')} |"
        )
    return "\n".join(rows)


def reranker_finetune() -> str:
    rows = [
        "| Recipe | Dataset | Train groups | Steps (epochs done) | RRF | RRF + zero-shot rerank "
        "| RRF + fine-tuned rerank (vs RRF) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, recipe in (
        ("reranker_finetune_allpos", "all judged positives"),
        ("reranker_finetune_inpool", "in-pool positives only"),
    ):
        for r in J(name)["results"]:
            n = r["ndcg@10"]
            ft = n["rrf+rerank_fine_tuned"]
            epochs = r["train_steps"] / r["steps_per_epoch"]
            rows.append(
                f"| {recipe} | {r['dataset']} | {r['train_groups']:,} "
                f"| {r['train_steps']:,} ({epochs:.2f}) | {n['rrf']:.4f} "
                f"| {n['rrf+rerank_zero_shot']:.4f} | {ft:.4f} ({(ft - n['rrf']) * 100:+.2f}) |"
            )
    return "\n".join(rows)


def hybrid_phase_a() -> str:
    rows = [
        "| Dataset | BM25 (ours) | SPLADE | Dense | RRF(BM25, dense) "
        "| RRF(BM25, SPLADE, dense) (vs dense) | That + rerank (vs RRF of three) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in J("hybrid_phase_a")["results"]:
        n = r["ndcg@10"]
        rows.append(
            f"| {r['dataset']} | {n['bm25']:.4f} | {n['splade']:.4f} | {n['dense']:.4f} "
            f"| {n['rrf']:.4f} | {n['rrf3']:.4f} ({(n['rrf3'] - n['dense']) * 100:+.2f}) "
            f"| {n['rrf3+rerank']:.4f} ({(n['rrf3+rerank'] - n['rrf3']) * 100:+.2f}) |"
        )
    return "\n".join(rows)


def splade13() -> str:
    o = J("splade13_outcome")
    rows = [
        "| Dataset | Queries | BM25 (ours) | SPLADE (ours) | Delta, points (95% interval) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in o["datasets"]:
        lo, hi = r["ci95_points"]
        rows.append(
            f"| {r['dataset']} | {r['queries']:,} | {up(r['baseline_ndcg@10'], '.4f')} "
            f"| {dn(r['candidate_ndcg@10'], '.4f')} | {dn(r['delta_points'], '+.2f')} "
            f"({dn(lo, '+.2f')} to {dn(hi, '+.2f')}) |"
        )
    lo, hi = o["mean13_ci95"]
    rows.append(
        f"| **mean of 13** | | | | **{dn(o['mean13'], '+.2f')}** "
        f"({dn(lo, '+.2f')} to {dn(hi, '+.2f')}) |"
    )
    return "\n".join(rows)


def rerank13() -> str:
    o = J("rerank13_outcome")
    rows = [
        "| Dataset | Queries | BM25 (ours) | Reranked (ours) "
        "| SPLADE's own order, points over BM25 | Reranked, points over BM25 (95% interval) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in o["datasets"]:
        lo, hi = r["ci95_points"]
        rows.append(
            f"| {r['dataset']} | {r['queries']:,} | {up(r['baseline_ndcg@10'], '.4f')} "
            f"| {dn(r['candidate_ndcg@10'], '.4f')} | {dn(r['first_stage_delta_points'], '+.2f')} "
            f"| {dn(r['delta_points'], '+.2f')} ({dn(lo, '+.2f')} to {dn(hi, '+.2f')}) |"
        )
    lo, hi = o["mean13_ci95"]
    rows.append(
        f"| **mean of 13** | | | | {dn(o['first_stage_mean13'], '+.2f')} "
        f"| **{dn(o['mean13'], '+.2f')}** ({dn(lo, '+.2f')} to {dn(hi, '+.2f')}) |"
    )
    return "\n".join(rows)


def hnsw(name: str) -> str:
    h = J(name)
    rows = [
        "| Library | ef | recall@10 | QPS, all cores (median, min-max of 5) "
        "| p50 / p99 ms, 1 thread |",
        "|---|---:|---:|---:|---:|",
    ]
    for lib in ("ours", "hnswlib"):
        # ours rounded against itself, the baseline in its favour
        good, bad = (dn, up) if lib == "ours" else (up, dn)
        for p in h[lib]["points"]:
            q, lat = p["qps"], p["latency_ms"]
            rows.append(
                f"| {lib} | {p['ef']} | {good(p['recall@10'], '.4f')} "
                f"| {good(q['median'], ',.0f')} "
                f"({good(q['min'], ',.0f')}-{good(q['max'], ',.0f')}) "
                f"| {bad(lat['p50'], '.3f')} / {bad(lat['p99'], '.3f')} |"
            )
    rows += ["", "| Library | Build s (fresh process) | Peak RSS |", "|---|---:|---:|"]
    for lib in ("ours", "hnswlib"):
        b = h["build"][lib]
        bad = up if lib == "ours" else dn
        rows.append(
            f"| {lib} | {bad(b['build_seconds'], '.1f')} "
            f"| {bad(b['peak_rss_bytes'] / 2**30, '.2f')} GiB |"
        )
    return "\n".join(rows)


def demo_load() -> str:
    """The demo API under load, before and after single-query search released the GIL."""
    rows = [
        "| Server | Clients | QPS | p50 / p99 ms, client | p99 ms, server | Errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, name in (("GIL held", "demo_load_gil_held"), ("GIL released", "demo_load")):
        d = J(name)
        for r in d.get("levels") or d["runs"]:
            lat, srv = r["external_latency_ms"], r["server_took_ms"]
            rows.append(
                f"| {label} | {r['concurrency']} | {r['qps']:,.0f} "
                f"| {lat['p50']:.1f} / {lat['p99']:.1f} | {srv['p99']:.1f} | {r['errors']} |"
            )
    return "\n".join(rows)


def demo_load_hybrid() -> str:
    """The demo as served since 2026-12-09 (hybrid, and the page's interleaved
    request), with BM25 rerun in the same window; cold passes first."""
    rows = [
        "| Run | Clients | QPS | p50 / p90 / p99 ms, client | p99 ms, server "
        "| Swap-ins | Page-ins (thousands) | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    runs = (
        ("hybrid, cold start (run 1)", "demo_load_hybrid_cold"),
        ("hybrid, cold start (run 2)", "demo_load_hybrid_cold_r2"),
        ("interleaved bm25 + hybrid", "demo_load_interleave"),
        ("hybrid", "demo_load_hybrid"),
        ("bm25", "demo_load_bm25_2026-12-09"),
    )
    for label, name in runs:
        for r in J(name)["runs"]:
            lat, srv = r["external_latency_ms"], r["server_took_ms"]
            pg = r.get("paging")
            swap = f"{pg['swapins']:,}" if pg else "not recorded"
            pin = f"{pg['pageins'] / 1000:,.0f}" if pg else "not recorded"
            rows.append(
                f"| {label} | {r['concurrency']} | {r['qps']:,.0f} "
                f"| {lat['p50']:.1f} / {lat['p90']:.1f} / {lat['p99']:.1f} "
                f"| {srv['p99']:.1f} | {swap} | {pin} | {r['errors']} |"
            )
    return "\n".join(rows)


def demo_load_r3() -> str:
    """The demo as served, one server, warm (2026-12-12): raw machine-wide swap
    counts per window, and the swap flag set in the outcome file."""
    flags = {
        (w["run"], w["concurrency"]): w["flagged"]
        for w in J("demo_load_r3_outcome")["swap_flag"]["windows"]
    }
    rows = [
        "| Run | Clients | QPS | p50 / p90 / p99 ms, client | p99 ms, server "
        "| Swap-ins | Swap-outs | Page-ins (thousands) | Swap-affected | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for label, run in (
        ("interleaved bm25 + hybrid", "interleave"),
        ("hybrid", "hybrid"),
        ("bm25", "bm25"),
    ):
        for r in J(f"demo_load_r3_{run}")["runs"]:
            lat, srv, pg = r["external_latency_ms"], r["server_took_ms"], r["paging"]
            flag = "yes" if flags[(run, r["concurrency"])] else "no"
            rows.append(
                f"| {label} | {r['concurrency']} | {dn(r['qps'], ',.0f')} "
                f"| {up(lat['p50'], '.1f')} / {up(lat['p90'], '.1f')} / {up(lat['p99'], '.1f')} "
                f"| {up(srv['p99'], '.1f')} | {pg['swapins']:,} | {pg['swapouts']:,} "
                f"| {pg['pageins'] / 1000:,.0f} | {flag} | {r['errors']} |"
            )
    return "\n".join(rows)


def serve_memory() -> str:
    """The demo API from a cold page cache: heap-loaded index (main) against the
    memory-mapped one, two alternating rounds each."""
    rows = [
        "| Index | Round | Startup s | Peak footprint MB | Cold pass p50 / p99 ms "
        "| Warm pass p50 / p99 ms | Index file cached after |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arm in (("heap (main)", "heap"), ("memory-mapped", "mapped")):
        for rnd in (1, 2):
            d = J(f"serve_memory_{arm}_r{rnd}")
            cold, warm = d["passes"][0], d["passes"][-1]
            last = list(d["memory_mb"].values())[-1]
            cached = d["page_cache_share_after"][d["index_file"]["name"]]
            rows.append(
                f"| {label} | {rnd} | {d['startup_s']:.1f} | {last['peak_footprint']:,.0f} "
                f"| {cold['external_latency_ms']['p50']:.2f} / "
                f"{cold['external_latency_ms']['p99']:.2f} "
                f"| {warm['external_latency_ms']['p50']:.2f} / "
                f"{warm['external_latency_ms']['p99']:.2f} | {cached:.0%} |"
            )
    return "\n".join(rows)


def parroting() -> dict[str, int]:
    """Counts behind the v1-prompt note: kept sentences whose citations are
    exactly passages 1 and 3 (the prompt's literal ``[1][3]`` example), and how
    often passage 3 was cited and judged supported."""
    v = J("answer_eval_3b_v1_prompt_with_example")
    sentences = copied = cited3 = supported3 = 0
    for a in v["answers"]:
        sentences += len(a["sentences"])
        number = {p["doc_id"]: p["n"] for p in a["passages"]}
        copied += sum({number.get(c) for c in s["citations"]} == {1, 3} for s in a["sentences"])
        third = next((p["doc_id"] for p in a["passages"] if p["n"] == 3), None)
        for j in a.get("judged", []):
            if j["doc_id"] == third:
                cited3 += 1
                supported3 += bool(j["model_supported"])
    return {
        "sentences": sentences,
        "copied": copied,
        "cited3": cited3,
        "supported3": supported3,
    }


def model(name: str) -> str:
    """``ollama:qwen2.5:7b-instruct`` -> ``qwen2.5 7B`` (and the same for llama)."""
    m = re.search(r"((?:qwen|llama)[\d.]+):(\d+)b", name)
    return f"{m.group(1)} {m.group(2)}B" if m else name


def answer_eval() -> str:
    rows = [
        "| Answer model | Judge | Questions | Abstained | Cited pairs | Precision "
        "| Judge calibration (contained / random / neighbour) | Note |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    par = parroting()
    st = J("answer_eval_7b_stats")
    ci, ag = st["judges"]["source"]["question_bootstrap95"], st["agreement"]
    notes = {
        "answer_eval_3b_v1_prompt_with_example": (
            "prompt showed a literal `[1][3]` example; "
            f"{par['copied']} of {par['sentences']} kept sentences cite exactly passages 1 and 3, "
            f"and passage 3 was cited {par['cited3']} times and judged supported "
            f"{par['supported3']} of them"
        ),
        "answer_eval_3b": "example removed; the 3B model now abstains on "
        f"{J('answer_eval_3b')['abstained'] / J('answer_eval_3b')['num_questions']:.1%} "
        "of questions although the source abstract was retrieved for all of them",
        "answer_eval_probe20_3b_judge7b": "3B answers, larger judge",
        "answer_eval_probe20_7b": "20-question probe of the full run's setup",
        "answer_eval_7b": "the full run, self-judged (the answer model judges its own citations); "
        f"95% interval {dn(ci[0], '.3f')} to {dn(ci[1], '.3f')}, resampling questions; "
        "on a free Kaggle T4 "
        "from frozen inputs (`machine.run_env`: GPU, commit, model digests)",
    }
    for name, note in notes.items():
        r = J(name)
        c = r.get("judge_calibration")
        if not c:
            cal = "not run"
        elif "true_positive_rate_contained" in c:
            cal = (
                f"{c['true_positive_rate_contained']:.2f} / {c['true_negative_rate_random']:.2f}"
                f" / {c['true_negative_rate_bm25_neighbour']:.2f} (n = {c['n']})"
            )
        else:
            cal = (
                f"{c['true_positive_rate']:.2f}* / {c['true_negative_rate']:.2f} / - (n = {c['n']})"
            )
        rows.append(
            f"| {model(r['llm'])} | {model(r['judge'])} | {r['num_questions']} | {r['abstained']} "
            f"| {r['cited_pairs']} | {dn(r['citation_precision_model_judged'], '.3f')} "
            f"| {cal} | {note} |"
        )
    src, rj = J("answer_eval_7b"), J("answer_eval_7b_judge_llama8b")
    rows.append(
        f"| {model(src['llm'])} | {model(rj['judge'])} | {src['num_questions']} "
        f"| {src['abstained']} | {rj['cited_pairs']} "
        f"| {dn(rj['citation_precision_model_judged'], '.3f')} "
        f"| not run | the full run's pairs re-judged by a model from another family; same "
        f"verdict as the 7B judge on {rj['agreement_with_source_judge']:.1%} of pairs, but "
        f"Cohen's kappa is {ag['cohen_kappa']:.2f}: of the "
        f"{ag['both_unsupported'] + ag['only_second_supported']} pairs the 7B judge rejected, "
        f"it also rejected {ag['both_unsupported']} |"
    )
    return "\n".join(rows)


WAND_DATASETS = (
    "scifact",
    "nfcorpus",
    "arguana",
    "scidocs",
    "fiqa",
    "trec-covid",
    "touche2020",
    "quora",
    "nq",
    "dbpedia-entity",
    "hotpotqa",
    "fever",
    "climate-fever",
)


def wand_equality() -> str:
    """Block-max WAND and MaxScore against exhaustive BM25: exactness and same-job
    time ratios."""
    rows = [
        "| Dataset | Documents | Queries | Top-k lists compared | Mismatches "
        "| Block-max, exact lengths, k = 10 | k = 100 "
        "| MaxScore, exact lengths, k = 10 | k = 100 "
        "| MaxScore, Lucene norms, k = 10 | k = 100 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in WAND_DATASETS:
        bm, ms = J(f"wand_equality_{name}"), J(f"maxscore_equality_{name}")
        cs = bm["configs"] + ms["configs"]
        b = {(c["lucene_norms"], c["k"]): c["speedup"] for c in bm["configs"]}
        m = {(c["lucene_norms"], c["k"]): c["speedup"] for c in ms["configs"]}
        rows.append(
            f"| {name} | {bm['docs']:,} | {cs[0]['queries']:,} | {sum(c['queries'] for c in cs):,} "
            f"| {sum(c['mismatches'] for c in cs)} "
            f"| {b[(False, 10)]:.2f}x | {b[(False, 100)]:.2f}x "
            f"| {m[(False, 10)]:.2f}x | {m[(False, 100)]:.2f}x "
            f"| {m[(True, 10)]:.2f}x | {m[(True, 100)]:.2f}x |"
        )
    return "\n".join(rows)


def wand_profile() -> str:
    """Where the pruned evaluators win and lose: work counters and per-step cost."""
    rows = [
        "| Dataset | Queries | Terms per query | Block-max k = 10 | k = 1000 "
        "| MaxScore k = 10 | k = 100 | k = 1000 | Round spread, MaxScore k = 10 "
        "| Documents scored, block-max / MaxScore (k = 10) "
        "| ns per step, block-max / MaxScore (k = 10) | Block-max k = 10, block size 32 to 512 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in WAND_DATASETS:
        d = J(f"wand_profile_{name}")
        c = {r["config"]: r for r in d["configs"]}
        bm, ms = c["block-max b=128 k=10"], c["maxscore k=10"]
        sizes = [c[f"block-max b={x} k=10"]["speedup_median"] for x in (32, 64, 128, 256, 512)]
        spread = max(ms["speedup_per_round"]) / min(ms["speedup_per_round"]) - 1
        rows.append(
            f"| {name} | {d['queries']:,} | {bm['totals']['terms'] / d['queries']:.1f} "
            f"| {bm['speedup_median']:.2f}x | {c['block-max b=128 k=1000']['speedup_median']:.2f}x "
            f"| {ms['speedup_median']:.2f}x | {c['maxscore k=100']['speedup_median']:.2f}x "
            f"| {c['maxscore k=1000']['speedup_median']:.2f}x | {spread:.1%} "
            f"| {bm['scored_fraction']:.1%} / {ms['scored_fraction']:.1%} "
            f"| {bm['ns_per_step']:,.0f} / {ms['ns_per_step']:,.0f} "
            f"| {min(sizes):.2f}x to {max(sizes):.2f}x |"
        )
    return "\n".join(rows)


JV_GROUPS = ("all", "ALCE", "AttributionBench")


def judge_validation() -> str:
    """Both answer judges against public human attribution labels (none ours)."""
    runs = [J("judge_validation_qwen7b"), J("judge_validation_llama8b")]
    rows = [
        "| Judge | Human labels | Items | Human: supported | Judge precision | Judge recall "
        "| Judge specificity | Cohen's kappa |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def iv(r: dict) -> str:
        lo, hi = r["wilson95"]
        return f"{r['value']:.3f} ({lo:.3f} to {hi:.3f})"

    for r in runs:
        for g in JV_GROUPS:
            m = r["metrics"][g]
            label = {"all": "all sources", "AttributionBench": "AttributionBench (5 sources)"}
            rows.append(
                f"| {model(r['judge'])} | {label.get(g, g)} | {m['n']:,} "
                f"| {m['human_supported_rate']:.1%} | {iv(m['precision'])} | {iv(m['recall'])} "
                f"| {iv(m['specificity'])} | {m['cohen_kappa']:.2f} |"
            )
    sources = sorted(s for s in runs[0]["metrics"] if s not in JV_GROUPS)
    rows += [
        "",
        "| Source (licence) | Items | Human: supported | "
        + " | ".join(f"{model(r['judge'])} kappa" for r in runs)
        + " |",
        "|---|---:|---:|" + "---:|" * len(runs),
    ]
    lic = runs[0]["sources"]["AttributionBench"]["sources_used"]
    for s in sources:
        m = runs[0]["metrics"][s]
        name = s if s.startswith("ALCE") else f"{s}, {lic[s].split(' (')[0]}"
        if s.startswith("ALCE"):
            name += ", MIT"
        kappas = " | ".join(f"{r['metrics'][s]['cohen_kappa']:.2f}" for r in runs)
        rows.append(f"| {name} | {m['n']:,} | {m['human_supported_rate']:.1%} | {kappas} |")
    cp = J("answer_eval_7b_corrected")
    rows += [
        "",
        f"| Judge of our {cp['judges']['source']['pooled']['pairs']} pairs | Error rates from "
        "| Accepts our pairs | Accept rate its measured errors allow | Correction |",
        "|---|---|---:|---:|---|",
    ]
    for key in ("source", "rejudge"):
        j = cp["judges"].get(key)
        if not j:
            continue
        for g, label in (
            ("pooled", "all sources"),
            ("ALCE_only", "ALCE only"),
            ("AttributionBench_only", "AttributionBench only"),
        ):
            c = j[g]
            lo, hi = c["accept_rate_range_if_rates_transfer"]
            verdict = (
                f"{dn(c['corrected_precision'], '.3f')}"
                if c["identifiable"]
                else "not identifiable: the rates do not transfer"
            )
            rows.append(
                f"| {model(j['judge'])} | {label} | {dn(c['observed_precision'], '.3f')} "
                f"| {lo:.3f} to {hi:.3f} | {verdict} |"
            )
        # closer sources, judged in a separate run with the same judge
        for name, c in j.get("closer_sources", {}).items():
            if not isinstance(c, dict):
                continue
            lo, hi = c["accept_rate_range_if_rates_transfer"]
            verdict = (
                f"{dn(c['corrected_precision'], '.3f')} ({dn(c['bootstrap95'][0], '.3f')} to "
                f"{dn(c['bootstrap95'][1], '.3f')})"
                if c["identifiable"]
                else "not identifiable: the rates do not transfer"
            )
            rows.append(
                f"| {model(j['judge'])} | {name} (closer source, "
                f"{c['validation_items']:,} items) | {dn(c['observed_precision'], '.3f')} "
                f"| {lo:.3f} to {hi:.3f} | {verdict} |"
            )
    return "\n".join(rows)


def judge_negatives() -> str:
    """Judge specificity on constructed in-domain negatives and the lower bound."""
    b = J("judge_negatives_bound")
    rows = [
        "| Judge | Re-judged our pairs the same | Accepts our pairs "
        "| Rejects: retrieved | neighbour | random "
        "| Attributable precision at least (95% interval) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for j in b["judges"].values():
        sp = j["specificity"]
        lo, hi = j["bootstrap95"]
        rows.append(
            f"| {model(j['judge'])} | {j['positive_reproduced']:.1%} "
            f"| {dn(j['accept_rate'], '.3f')} "
            f"| {sp['retrieved']:.3f} | {sp['neighbour']:.3f} | {sp['random']:.3f} "
            f"| {dn(j['bound'], '.3f')} ({dn(lo, '.3f')} to {dn(hi, '.3f')}) |"
        )
    return "\n".join(rows)


def query_understanding() -> str:
    q = J("query_understanding")
    sp, ac = q["speller"], q["autocomplete"]

    def lat(d: dict) -> str:
        return f"{d['p50']:.4f} / {d['p99']:.4f} ms"

    rows = [
        "| Component | Measurement | Result | Queries | p50 / p99 latency |",
        "|---|---|---:|---:|---:|",
    ]
    for edits in (1, 2):
        e = sp[f"{edits}_edit"]
        rows.append(
            f"| Speller | top-1 recovers the word, {edits} edit{'s' if edits > 1 else ''} "
            f"| {e['top1_accuracy']:.3f} | {e['queries']:,} | {lat(e['latency_ms'])} |"
        )
    for n in range(1, 9):
        p = ac[f"prefix_len_{n}"]
        how = "precomputed" if n <= 2 else "range scan"
        rows.append(
            f"| Autocomplete | k = {ac['k']}, {n} {'character' if n == 1 else 'characters'} "
            f"cut from a title ({how}) "
            f"| {p['mean_results']:.2f} results on average | {p['queries']:,} "
            f"| {lat(p['latency_ms'])} |"
        )
    return "\n".join(rows)


def live_index() -> str:
    li = J("live_index")
    s = li["search_latency_ms_k10"]
    rows = ["| Operation | Result |", "|---|---:|"]
    rows.append(
        f"| Base segment, 100,000 docs: add + build | {li['base_add_plus_build_s']:.1f} s |"
    )
    r = li["batch_refresh_s"]
    rows.append(
        f"| Refresh of a 1,000-doc batch (add to visible), {r['n']} batches "
        f"| p50 {r['p50']:.3f} s, max {r['max']:.3f} s |"
    )
    for key, v in s.items():
        label = key.replace("_", " ")
        if key == "after_merge":
            continue
        rows.append(f"| Search p50 / p99, {label} | {v['p50']:.2f} / {v['p99']:.2f} ms |")
    rows.append(
        f"| Merge of {li['num_docs_final']:,} docs into one segment | {li['merge_s']:.1f} s |"
    )
    a = s["after_merge"]
    rows.append(f"| Search p50 / p99 after the merge | {a['p50']:.2f} / {a['p99']:.2f} ms |")
    return "\n".join(rows)


def interleaving_sim() -> str:
    rows = [
        "| Simulated queries | Decided (not tied) | Win rate of A | 95% CI |",
        "|---:|---:|---:|---:|",
    ]
    for c in J("interleaving_sim")["curve"]:
        rows.append(
            f"| {c['queries']:,} | {c['decided']:,} | {c['win_rate_a']:.3f} "
            f"| {c['ci95_low']:.3f}-{c['ci95_high']:.3f} |"
        )
    return "\n".join(rows)


ANALYZER_CORPORA = [
    ("scifact", "SciFact"),
    ("nfcorpus", "NFCorpus"),
    ("arguana", "ArguAna"),
    ("scidocs", "SciDocs"),
    ("fiqa", "FiQA"),
    ("trec-covid", "TREC-COVID"),
    ("webis-touche2020", "Touché-2020"),
    ("quora", "Quora"),
    ("nq", "NQ"),
    ("dbpedia-entity", "DBpedia"),
    ("hotpotqa", "HotpotQA"),
    ("fever", "FEVER"),
    ("climate-fever", "Climate-FEVER"),
    ("msmarco", "MS MARCO passage"),
]


def analyzer_corpora() -> str:
    """Documents whose token stream differs from Lucene's, before and after
    the analyzer took Lucene's tokenizer tables."""
    a = J("analyzer_corpora")["arms"]
    before, after = a["before"], a["after"]

    def tok(t: str) -> str:
        # an over-long token is shown by its start and its length
        return f"`{t[:10]}…` ({len(t)} chars)" if len(t) > 24 else f"`{t}`"

    def top(row: dict, key: str) -> str:
        return ", ".join(f"{tok(t)} x{n:,}" for t, n in row[key][:3]) or "none"

    rows = [
        "| Corpus | Documents | Differ, before | Differ, after | Only in Lucene, after "
        "| Only in ours, after |",
        "|---|---:|---:|---:|---|---|",
    ]
    for key, name in ANALYZER_CORPORA:
        b, n = before[key], after[key]
        rows.append(
            f"| {name} | {n['documents']:,} | {b['differ']:,} | {n['differ']:,} "
            f"| {top(n, 'only_lucene_top')} | {top(n, 'only_ours_top')} |"
        )
    docs = sum(after[k]["documents"] for k, _ in ANALYZER_CORPORA)
    b_all = sum(before[k]["differ"] for k, _ in ANALYZER_CORPORA)
    n_all = sum(after[k]["differ"] for k, _ in ANALYZER_CORPORA)
    rows.append(f"| All | {docs:,} | {b_all:,} | {n_all:,} | | |")
    return "\n".join(rows)


def bm25_speed() -> str:
    """Query speed per evaluator on this Mac, from a timed (HARD) slot."""
    d = J("bm25_speed")
    by = {r["dataset"]: r for r in d["datasets"]}
    rows = [
        "| Dataset | Documents | k | Clean rounds "
        "| One thread, q/s: exhaustive | MaxScore | block-max "
        "| MaxScore speedup per round, one thread | MaxScore p50 / p99 ms "
        "| All cores, q/s: exhaustive | MaxScore (min to max) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [n for n in WAND_DATASETS if n in by]:
        r = by[name]
        met = sum(step_clean(g) for g in r["timed_steps"])
        c = {(x["evaluator"], x["k"]): x for x in r["configs"]}
        for k in sorted({x["k"] for x in r["configs"]}):
            ex, ms, bm = c[("exhaustive", k)], c[("maxscore", k)], c[("block_max", k)]
            b = ms["batch_qps"]
            per = [
                m["one_thread"]["qps"] / e["one_thread"]["qps"]
                for m, e in zip(ms["rounds"], ex["rounds"], strict=True)
            ]
            rows.append(
                f"| {name} | {r['docs']:,} | {k} | {met} of {len(r['timed_steps'])} "
                f"| {ex['one_thread_qps']['median']:,.0f} "
                f"| {ms['one_thread_qps']['median']:,.0f} ({ms['one_thread_speedup']:.2f}x) "
                f"| {bm['one_thread_qps']['median']:,.0f} ({bm['one_thread_speedup']:.2f}x) "
                f"| {min(per):.2f}x to {max(per):.2f}x "
                f"| {ms['p50_ms']:.3f} / {ms['p99_ms']:.3f} "
                f"| {ex['batch_qps']['median']:,.0f} "
                f"| {b['median']:,.0f} ({b['min']:,.0f} to {b['max']:,.0f}) |"
            )
    return "\n".join(rows)


def deep_ann() -> str:
    """DEEP 1M-10M: ours, hnswlib and FAISS-HNSW (results/deep*m_*.json)."""
    rows = [
        "| Vectors | Library | Kaggle session | Build s (vs hnswlib) | Peak RSS GiB (vs hnswlib) "
        "| ef 40: recall@10, q/s | ef 160: recall@10, q/s (vs hnswlib) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for n in ("1m", "2m", "5m", "10m"):
        r = {lib: J(f"deep{n}_{lib}") for lib in ("ours", "hnswlib", "faiss")}
        h = r["hnswlib"]

        def at(x: dict, ef: int) -> dict:
            return next(p for p in x["points"] if p["ef"] == ef)

        for lib in ("ours", "hnswlib", "faiss"):
            x = r[lib]
            b, hb = x["build"], h["build"]
            p40, p160 = at(x, 40), at(x, 160)
            q160 = p160["qps"]["median"] / at(h, 160)["qps"]["median"]
            part = x["machine"]["run_env"]["kernel_part"]
            rows.append(
                f"| {x['n']:,} | {lib} | {'shared' if part == 'scaling' else 'own'} "
                f"| {b['seconds']:,.0f} ({b['seconds'] / hb['seconds']:.2f}x) "
                f"| {b['peak_rss_bytes'] / 2**30:.2f} "
                f"({b['peak_rss_bytes'] / hb['peak_rss_bytes']:.2f}x) "
                f"| {p40['recall@10']:.3f}, {p40['qps']['median']:,.0f} "
                f"| {p160['recall@10']:.3f}, {p160['qps']['median']:,.0f} ({q160:.2f}x) |"
            )
    return "\n".join(rows)


def xproc_scale() -> str:
    """One serve process against a coordinator over shard processes, all on
    one runner (results/xproc_scale_nq.json): closed-loop QPS, then the
    open-loop sweep's highest sustained rate. The generator-limited marks are
    computed from the stored rows with ``xproc_scale.saturation``, the rule
    the bench now applies itself."""
    from search_engine.bench.xproc_scale import saturation

    d = J("xproc_scale_nq")
    rows = [
        "| Layout (single machine, multi-process) | Server processes "
        "| Closed-loop QPS at 1 / 8 / 32 clients | Closed-loop p99 ms at 1 / 8 / 32 "
        "| Highest sustained offered QPS (share of closed-loop peak) "
        "| p50 / p99 ms there (generator send lag p99) | First offered QPS not sustained |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lay in d["layouts"]:
        procs = 1 if lay["layout"] == "single" else lay["shards"] + 1
        load = lay["load"]
        qps = " / ".join(f"{r['qps']:,.0f}" for r in load)
        p99 = " / ".join(f"{r['external_latency_ms']['p99']:.1f}" for r in load)
        sat = saturation(lay["sweep"]["rows"])
        peak = lay["sweep"]["closed_loop_peak_qps"]
        best, bad = sat["highest_sustained_qps"], sat["first_unsustained_qps"]
        lat, lag = sat["latency_ms_there"], sat["send_lag_ms_there"]
        at_least = "at least " if sat["first_unsustained_generator_limited"] else ""
        there = f"{lat['p50']:.1f} / {lat['p99']:.1f} ({lag['p99']:.0f})" if lat and lag else "n/a"
        if sat["generator_limited_there"]:
            there += ", generator-limited"
        gen = " (generator-limited)" if sat["first_unsustained_generator_limited"] else ""
        rows.append(
            f"| {lay['layout']} | {procs} | {qps} | {p99} "
            f"| {f'{at_least}{best:,.0f} ({best / peak:.2f})' if best else 'none'} "
            f"| {there} "
            f"| {f'{bad:,.0f}{gen}' if bad else 'not reached'} |"
        )
    return "\n".join(rows)


def coord_ab() -> str:
    """The coordinator's one-trip path against its two-phase path, same build,
    over 1, 2 and 4 shards on one runner (results/coord_ab_nq_outcome.json):
    each cell is the median of an arm's two blocks."""
    d = J("coord_ab_nq_outcome")
    cores = {(r["shards"], r["clients"]): r for r in d["cores"]}
    rows = [
        "| Shards (single machine) | Clients | QPS one-trip / two-phase (ratio) "
        "| p50 ms one-trip / two-phase | p99 ms one-trip / two-phase "
        "| Coordinator CPU ms per query one-trip / two-phase "
        "| Coordinator vCPUs busy one-trip / two-phase |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["summary"]:
        one, two = r["one_trip"], r["two_phase"]
        c = cores[(r["shards"], r["clients"])]
        rows.append(
            f"| {r['shards']} | {r['clients']} "
            f"| {one['qps']:,.0f} / {two['qps']:,.0f} ({r['one_over_two']['qps']:.2f}) "
            f"| {one['p50']:.1f} / {two['p50']:.1f} | {one['p99']:.1f} / {two['p99']:.1f} "
            f"| {one['coordinator_cpu_ms_per_query']:.2f} / "
            f"{two['coordinator_cpu_ms_per_query']:.2f} "
            f"| {c['one_trip']['coordinator']:.2f} / {c['two_phase']['coordinator']:.2f} |"
        )
    return "\n".join(rows)


def coord_workers() -> str:
    """One coordinator process against two over the same shards, one-trip path
    in both, on one runner (results/coord_workers_nq_outcome.json): each cell
    is the median of an arm's two blocks."""
    d = J("coord_workers_nq_outcome")
    rows = [
        "| Shards (single machine) | Clients | QPS one / two coordinators (ratio) "
        "| p50 ms one / two | p99 ms one / two "
        "| Busiest coordinator vCPUs one / two | Server vCPUs busy one / two (of 3) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["summary"]:
        one, two = r["c1"], r["c2"]
        rows.append(
            f"| {r['shards']} | {r['clients']} "
            f"| {one['qps']:,.0f} / {two['qps']:,.0f} ({r['c2_over_c1']['qps']:.2f}) "
            f"| {one['p50']:.1f} / {two['p50']:.1f} | {one['p99']:.1f} / {two['p99']:.1f} "
            f"| {one['busiest_coordinator_vcpus']:.2f} / {two['busiest_coordinator_vcpus']:.2f} "
            f"| {one['server_vcpus']:.2f} / {two['server_vcpus']:.2f} |"
        )
    return "\n".join(rows)


def ltr_sim() -> str:
    """The click-trained ranker interleaved with the offline BM25 under
    simulated users (results/ltr_sim_outcome.json): per dataset, feature set
    and pair rule the median, lowest and highest seed, then each dataset's
    null control."""
    d = J("ltr_sim_outcome")["summary"]
    rows = [
        "| Dataset | Features | Training pairs | Seeds | Win rate against offline BM25, "
        "median (lowest to highest seed) | Seeds whose by-query 95% interval is above / below 0.5 "
        "| nDCG@10 offline / click-trained (median) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    names = {"fair_pairs": "FairPairs", "skip_above": "skip-above (negative arm)"}
    for a in d["arms"]:
        w, off, got = a["win_rate"], a["ndcg@10_offline"], a["ndcg@10_click_trained"]
        rows.append(
            f"| {a['dataset']} | {a['features']} | {names[a['pairs']]} | {a['seeds']} "
            f"| {w['median']:.3f} ({w['min']:.3f} to {w['max']:.3f}) "
            f"| {a['by_query_interval_above_half']} / {a['by_query_interval_below_half']} "
            f"| {off['median']:.4f} / {got['median']:.4f} |"
        )
    for n in d["null"]:
        w = n["win_rate"]
        rows.append(
            f"| {n['dataset']} | n/a | null control: offline against itself | {n['runs']} "
            f"| {w['median']:.3f} ({w['min']:.3f} to {w['max']:.3f}) "
            f"| {n['interval_excludes_half']} excluded 0.5 (interval over impressions) | n/a |"
        )
    return "\n".join(rows)


def coord_rs() -> str:
    """The compiled coordinator against one and two Python coordinator
    processes over the same shards, on one runner
    (results/coord_rs_nq_outcome.json): each cell is the median of an arm's
    two blocks."""
    d = J("coord_rs_nq_outcome")
    rows = [
        "| Shards (single machine) | Clients | QPS one Python / two Python / compiled "
        "| Compiled over two Python | p50 ms one / two / compiled | p99 ms one / two / compiled "
        "| Coordinator CPU ms per query one / two / compiled "
        "| Server vCPUs busy one / two / compiled (of 3) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["summary"]:
        a, b, c = r["py1"], r["py2"], r["rs1"]

        def cell(key: str, spec: str, arms: tuple = (a, b, c)) -> str:
            return " / ".join(format(x[key], spec) for x in arms)

        rows.append(
            f"| {r['shards']} | {r['clients']} | {cell('qps', ',.0f')} "
            f"| {r['rs1_over_py2']['qps']:.2f} | {cell('p50', '.1f')} | {cell('p99', '.1f')} "
            f"| {cell('coordinator_cpu_ms_per_query', '.2f')} | {cell('server_vcpus', '.2f')} |"
        )
    return "\n".join(rows)


def shard_rs() -> str:
    """se-shard shards against serve shards behind one se-coordinator, on one
    runner (results/shard_rs_nq_outcome.json): each cell is the median of an
    arm's two blocks."""
    d = J("shard_rs_nq_outcome")
    rows = [
        "| Shards (single machine) | Clients | QPS serve / se-shard | se-shard over serve "
        "| p50 ms serve / se-shard | p99 ms serve / se-shard "
        "| Shard CPU ms per query serve / se-shard | se-shard over serve (CPU) "
        "| Server vCPUs busy serve / se-shard (of 3) "
        "| Server vCPUs for 10,000 q/s serve / se-shard |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["summary"]:
        arms = (r["py"], r["rs"])

        def cell(key: str, spec: str, arms: tuple = arms) -> str:
            return " / ".join(format(x[key], spec) for x in arms)

        x = r["rs_over_py"]
        rows.append(
            f"| {r['shards']} | {r['clients']} | {cell('qps', ',.0f')} | {x['qps']:.2f} "
            f"| {cell('p50', '.1f')} | {cell('p99', '.1f')} "
            f"| {cell('shard_cpu_ms_per_query', '.2f')} | {x['shard_cpu_ms_per_query']:.2f} "
            f"| {cell('server_vcpus', '.2f')} | {cell('vcpus_for_target', '.1f')} |"
        )
    return "\n".join(rows)


def shard_prof() -> str:
    """Where a loaded se-shard shard's CPU per shard request goes, on one
    runner (results/shard_prof_nq_outcome.json): each cell is the median of
    the layout's two blocks."""
    d = J("shard_prof_nq_outcome")
    rows = [
        "| Shards (single machine) | Clients | Shard CPU ms per shard request | Search ms "
        "| Outside the search ms | Search share | Search over in-process | Kernel ms "
        "| Context switches per request |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["summary"]:
        rows.append(
            f"| {r['shards']} | {r['clients']} | {r['shard_ms_per_request']:.3f} "
            f"| {r['search_ms']:.3f} | {r['outside_search_ms']:.3f} | {r['search_share']:.3f} "
            f"| {r['search_slowdown']:.2f} | {r['kernel_ms']:.3f} "
            f"| {r['per_request']['context-switches']:.2f} |"
        )
    return "\n".join(rows)


def shard_place() -> str:
    """se-shard placements on one runner (results/shard_place_nq_outcome.json):
    each cell is the median of the arm's two blocks."""
    d = J("shard_place_nq_outcome")
    arms = {a["name"]: a for a in J("shard_place_nq")["arms"]}
    free = {(r["shards"], r["clients"]): r for r in d["summary"] if r["arm"] == "free"}
    rows = [
        "| Shards (single machine) | Clients | Arm | Shard vCPUs | Search threads per shard "
        "| Shard CPU ms per query | Over free | q/s | Over free | p99 ms |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(d["summary"], key=lambda r: (r["shards"], r["clients"])):
        f = free[(r["shards"], r["clients"])]
        a = arms[r["arm"]]
        rows.append(
            f"| {r['shards']} | {r['clients']} | {r['arm']} | {a['cpus']} | {a['threads']} "
            f"| {r['shard_cpu_ms_per_query']:.2f} "
            f"| {r['shard_cpu_ms_per_query'] / f['shard_cpu_ms_per_query']:.2f} "
            f"| {r['qps']:.0f} | {r['qps'] / f['qps']:.2f} | {r['p99']:.1f} |"
        )
    return "\n".join(rows)


def shard_floor() -> str:
    """Each shard's MaxScore threshold started from a floor, in process
    (results/shard_floor_nq_outcome.json): exact steps, CPU interleaved per
    query (median of the blocks)."""
    d = J("shard_floor_nq_outcome")
    run = {lay["shards"]: lay for lay in J("shard_floor_nq")["layouts"]}
    rows = [
        "| Shards (in process, summed statistics) | Floor | Steps per query (exact) "
        "| Over no floor | Over 1 shard, no floor | Share of the split's excess removed "
        "| CPU over no floor |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for s in sorted(run):
        r = d["ratios"][str(s)]
        st = run[s]["steps_per_query"]
        for a in ("indep", "term", "seq", "oracle"):
            if s == 1 and a == "seq":
                continue
            over = 1.0 if a == "indep" else r["steps_over_indep"][a]
            ex = r.get("excess_removed", {}).get(a)
            cpu = r.get("cpu_over_indep", {}).get(a)
            rows.append(
                f"| {s} | {a} | {st[a]:,.0f} | {over:.3f} "
                f"| {r['steps_over_one_shard'][a]:.3f} "
                f"| {'' if ex is None else f'{ex:.2f}'} "
                f"| {'not timed' if cpu is None else f'{cpu:.3f}'} |"
            )
    return "\n".join(rows)


def shard_lead() -> str:
    """Two rounds, shard 0 first (results/shard_lead_nq_outcome.json): exact
    steps, CPU and critical-path CPU interleaved per query (median of the
    blocks)."""
    d = J("shard_lead_nq_outcome")
    run = {lay["shards"]: lay for lay in J("shard_lead_nq")["layouts"]}
    rows = [
        "| Shards (in process, summed statistics) | Arm | Rounds | Steps per query (exact) "
        "| Share of the split's excess removed | CPU over no floor "
        "| Critical-path CPU over no floor |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    rounds = {"indep": "1", "lead": "2", "seq": "S", "oracle": "1 (not deployable)"}
    for s in (4, 8):
        r = d["ratios"][str(s)]
        st = run[s]["steps_per_query"]
        for a in ("indep", "lead", "seq", "oracle"):
            ex = "" if a == "indep" else f"{r['excess_removed'][a]:.2f}"
            rows.append(
                f"| {s} | {a} | {rounds[a]} | {st[a]:,.0f} | {ex} "
                f"| {r['cpu_over_indep'][a]:.3f} | {r['critical_over_indep'][a]:.2f} |"
            )
    return "\n".join(rows)


def lead_served() -> str:
    """Two rounds served (results/lead_served_nq_outcome.json): each arm's
    median over its blocks per layout and client count, then two over one."""
    d = J("lead_served_nq_outcome")
    rows = [
        "| Shards (se-shard, one host) | Clients | Arm | q/s | p50 ms | p99 ms "
        "| Shard CPU ms per query | Coordinator CPU ms per query | Server vCPUs busy |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in d["summary"]:
        for arm, label in (("one", "one round"), ("two", "two rounds")):
            a = r[arm]
            rows.append(
                f"| {r['shards']} | {r['clients']} | {label} | {a['qps']:,.0f} | {a['p50']:.2f} "
                f"| {a['p99']:.2f} | {a['shard_cpu_ms_per_query']:.2f} "
                f"| {a['coordinator_cpu_ms_per_query']:.3f} | {a['server_vcpus']:.2f} |"
            )
        t = r["two_over_one"]
        rows.append(
            f"| {r['shards']} | {r['clients']} | two over one | {t['qps']:.3f} | {t['p50']:.3f} "
            f"| {t['p99']:.3f} | {t['shard_cpu_ms_per_query']:.3f} "
            f"| {t['coordinator_cpu_ms_per_query']:.3f} |  |"
        )
    return "\n".join(rows)


def xproc_faults() -> str:
    """A serve process of shard 0 killed under open-loop load, with and
    without a second replica (results/xproc_scale_nq.json, ``faults``)."""
    f = J("xproc_scale_nq")["faults"]
    rows = [
        "| Layout (single machine, multi-process) | Offered QPS "
        "| Requests before / while down / after the restart command "
        "| Failed before / while down / after | Worst one-second p99 ms before / down / after "
        "| Seconds from the restart command to the first second with no failure "
        "| Top-k same as one process, ties in any order |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("replicated", "two replicas"), ("unreplicated", "one replica")):
        r = f[key]
        o = r["outage"]
        phases = [o["before"], o["down"], o["after"]]

        def ms(x: float | None) -> str:
            return "none" if x is None else f"{x:.1f}"

        chk = r.get("check_with_replica_down") or r["check_after_recovery"]
        when = "replica down" if "check_with_replica_down" in r else "after recovery"
        clean = o["clean_after_restart_s"]
        rows.append(
            f"| {f['shards']} shards, {label} each | {f['offered_qps']:,.0f} "
            f"| {' / '.join(f'{p["offered"]:,}' for p in phases)} "
            f"| {' / '.join(f'{p["failed"]:,}' for p in phases)} "
            f"| {' / '.join(ms(p['worst_second_p99_ms']) for p in phases)} "
            f"| {'no failure' if clean is None else f'{clean} s'} "
            f"| {chk['same_up_to_ties']} of {chk['queries']} ({when}) |"
        )
    return "\n".join(rows)


def node_layouts() -> list[dict]:
    """The per-node sweep's layouts in run order (results/xproc_node_nq.json)."""
    return sorted(J("xproc_node_nq")["layouts"], key=lambda lay: lay["order"])


def node_peak_row(lay: dict) -> dict:
    """A layout's closed-loop row with the highest QPS."""
    return max(lay["load"], key=lambda r: r["qps"])


def node_p99_50(lay: dict) -> dict | None:
    """A layout's highest offered rate that was sustained (>= 95% answered
    200 in the window, none failed) with a latency p99 under 50 ms: the
    prediction's ``sustained_p99_50``."""
    ok = [
        r
        for r in lay["sweep"]["rows"]
        if r["sustained_share"] >= 0.95
        and not r["failed"]
        and r["latency_ms"]
        and r["latency_ms"]["p99"] < 50
    ]
    return max(ok, key=lambda r: r["offered_qps"]) if ok else None


def node_generator_max(lay: dict) -> float:
    return max(r["generator_core_share"] for r in [*lay["load"], *lay["sweep"]["rows"]])


def xproc_node() -> str:
    """One serve process with 1 or 3 uvicorn workers on 3 pinned cores, the
    compiled generator on the fourth (results/xproc_node_nq.json)."""
    rows = [
        "| Run order | Serve worker processes (cores 0-2) "
        "| Closed-loop QPS at 1 / 8 / 32 / 64 clients | Closed-loop p99 ms at 1 / 8 / 32 / 64 "
        "| Server cores busy at the peak "
        "| Highest offered QPS sustained with p99 under 50 ms (p99 ms there) "
        "| Generator's share of its core, highest row |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lay in node_layouts():
        load = lay["load"]
        best = node_p99_50(lay)
        held = f"{best['offered_qps']:,.0f} ({best['latency_ms']['p99']:.1f})" if best else "none"
        rows.append(
            f"| {lay['order'] + 1} | {lay['workers']} "
            f"| {' / '.join(f'{r["qps"]:,.0f}' for r in load)} "
            f"| {' / '.join(f'{r["external_latency_ms"]["p99"]:.1f}' for r in load)} "
            f"| {node_peak_row(lay)['server_cpu_cores']:.2f} "
            f"| {held} "
            f"| {node_generator_max(lay):.0%} |"
        )
    return "\n".join(rows)


AB_NEW = "maxscore+nt+pf8"


def ab_row(dataset: str, arm: str, k: int, part: str = "held_out") -> dict[str, Any]:
    """One arm's row of results/evaluator_ab_<dataset>.json at one k."""
    rows = J(f"evaluator_ab_{dataset}")["configs"]
    return next(r for r in rows if r["arm"] == arm and r["k"] == k and r["part"] == part)


def evaluator_ab() -> str:
    """Four exact evaluators on the same held-out queries, one thread, timed
    inside Rust (results/evaluator_ab_nq.json, evaluator_ab_hotpotqa.json)."""
    rows = [
        "| Dataset (runner CPU) | Documents | Held-out queries | Mean query terms | k "
        "| Plain MaxScore, ms per query "
        "| Norm table + prefetch: time relative to plain MaxScore, median of the rounds "
        "(min to max) "
        "| Held-out queries it was faster on "
        "| Block-max MaxScore, relative time | Block-max WAND, relative time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in ("nq", "hotpotqa"):
        d = J(f"evaluator_ab_{dataset}")
        for k in d["ks"]:
            base, new = ab_row(dataset, "maxscore", k), ab_row(dataset, AB_NEW, k)
            per_round = new["ratio_to_maxscore_per_round"]
            rows.append(
                f"| {dataset} ({d['machine']['cpu']}) | {d['docs']:,} | {new['queries']:,} "
                f"| {base['per_query']['terms']:.1f} | {k} | {base['mean_ms']:.2f} "
                f"| {new['ratio_to_maxscore_median']:.3f} "
                f"({min(per_round):.3f} to {max(per_round):.3f}) "
                f"| {new['queries_faster_than_maxscore']:,} "
                f"| {ab_row(dataset, 'block_maxscore', k)['ratio_to_maxscore_median']:.2f} "
                f"| {ab_row(dataset, 'block_max', k)['ratio_to_maxscore_median']:.2f} |"
            )
    return "\n".join(rows)


# The scored runs and the unscored ones noted in the prediction's addenda.
AB_RUNS = (
    ("nq", "NQ, scored"),
    ("nq_repeat1", "NQ, repeat 1"),
    ("nq_repeat2", "NQ, repeat 2"),
    ("nq_paired", "NQ, interleaved only"),
    ("nq_both1", "NQ, both designs, run 1"),
    ("nq_both2", "NQ, both designs, run 2"),
    ("hotpotqa", "HotpotQA, scored"),
    ("hotpotqa_paired", "HotpotQA, interleaved only"),
)


def ab_design(name: str, design: str, k: int) -> dict[str, Any] | None:
    """The new arm against plain MaxScore in results/evaluator_ab_<name>.json
    on the held-out queries, for one timing design: ``rounds`` (the arms take
    turns over all queries; the ratio is the median round, low and high the
    extreme rounds) or ``paired`` (the arms alternate inside each query; the
    ratio is each arm's first run of the pair, low and high the extreme
    eighths of the run). Milliseconds per query are means over every timed
    run of every query, so the two designs compare like for like. None when
    the run did not use that design."""
    d = J(f"evaluator_ab_{name}")
    if design == "rounds":
        if not d.get("configs"):
            return None
        base, new = ab_row(name, "maxscore", k), ab_row(name, AB_NEW, k)
        per = new["ratio_to_maxscore_per_round"]
        plain_s, arm_s = base["seconds_per_round"], new["seconds_per_round"]
        return {
            "ratio": new["ratio_to_maxscore_median"],
            "low": min(per),
            "high": max(per),
            "plain_ms": sum(plain_s) / len(plain_s) * 1e3 / base["queries"],
            "arm_ms": sum(arm_s) / len(arm_s) * 1e3 / new["queries"],
            "plain_spread": max(plain_s) / min(plain_s),
            "arm_spread": max(arm_s) / min(arm_s),
        }
    rows = [r for r in d.get("paired", []) if r["arm"] == AB_NEW and r["k"] == k]
    if not rows:
        return None
    h = rows[0]["held_out"]
    blocks = h["ratio_first_touch_by_block"]
    return {
        "ratio": h["ratio_first_touch"],
        "repeat": h["ratio_repeat"],
        "low": min(blocks),
        "high": max(blocks),
        "plain_ms": h["base_first_touch_ms_per_query"],
        "arm_ms": h["base_first_touch_ms_per_query"] * h["ratio_first_touch"],
        "plain_spread": None,
        "arm_spread": None,
        "by_query_terms": h["by_query_terms"],
    }


def evaluator_ab_runs() -> str:
    """Every run of the norm-table arm against plain MaxScore, by timing design."""
    rows = [
        "| Run | Runner CPU | L3 cache | Timing design "
        "| Plain MaxScore, mean ms per query over the run, k = 10 "
        "| Norm table + prefetch, the same | Time relative to plain MaxScore at k = 10 "
        "(lowest to highest part of the run) | At k = 100 "
        "| Plain MaxScore's slowest round over its fastest, k = 10 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    names = {"rounds": "arms take turns per round", "paired": "arms alternate inside each query"}
    for name, label in AB_RUNS:
        m = J(f"evaluator_ab_{name}")["machine"]
        l3 = m.get("lscpu", {}).get("L3 cache", "").split(" (")[0] or "not recorded"
        for design in ("rounds", "paired"):
            a, b = ab_design(name, design, 10), ab_design(name, design, 100)
            if a is None or b is None:
                continue
            spread = f"{a['plain_spread']:.2f}x" if a["plain_spread"] else "n/a"
            rows.append(
                f"| {label} | {m['cpu']} | {l3} | {names[design]} "
                f"| {a['plain_ms']:.2f} | {a['arm_ms']:.2f} "
                f"| {a['ratio']:.3f} ({a['low']:.3f} to {a['high']:.3f}) "
                f"| {b['ratio']:.3f} ({b['low']:.3f} to {b['high']:.3f}) | {spread} |"
            )
    return "\n".join(rows)


SERVED_RUNS = (
    ("served_ab_nq", "scored"),
    ("served_ab_nq_repeat1", "repeat, not scored"),
)


def served_stats(name: str, clients: int, skip_pairs: int = 0) -> dict[str, Any]:
    """results/<name>.json at one client count (bench/served_ab.py's
    ``run_stats``), optionally with the first pairs of blocks set aside."""
    from search_engine.bench.served_ab import run_stats

    return run_stats(J(name), clients, skip_pairs)


def served_arms(name: str) -> dict[str, Any]:
    """Memory and first-search time by arm in results/<name>.json."""
    from search_engine.bench.served_ab import arm_blocks

    return arm_blocks(J(name))


def served_ab() -> str:
    """The served A/B of the norm table and prefetch: one row per run and
    client count, server CPU per query by which arm led its pair."""
    rows = [
        "| Run | Runner CPU | L3 cache | Clients "
        "| Plain MaxScore: QPS | Plain MaxScore: server CPU ms per query "
        "| Norm table + prefetch: QPS | Norm table + prefetch: server CPU ms per query "
        "| CPU per query, new over plain: mean of the pairs (lowest to highest pair) "
        "| Pairs plain MaxScore led / pairs the new arm led "
        "| The same without the run's first pair "
        "| Plain MaxScore's most expensive block over its cheapest |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in SERVED_RUNS:
        d = J(name)
        m = d["machine"]
        l3 = m.get("lscpu", {}).get("L3 cache", "").split(" (")[0] or "not recorded"
        for c in d["clients"]:
            s, w = served_stats(name, c), served_stats(name, c, 1)
            plain, new = s["arms"]["maxscore"], s["arms"][AB_NEW]
            by, wby = s["cpu_ratio_by_first"], w["cpu_ratio_by_first"]
            rows.append(
                f"| {label} | {m['cpu']} | {l3} | {c} "
                f"| {plain['qps']:,.0f} | {plain['cpu_ms_per_query']:.2f} "
                f"| {new['qps']:,.0f} | {new['cpu_ms_per_query']:.2f} "
                f"| {s['cpu_ratio_mean']:.3f} "
                f"({s['cpu_ratio_min']:.3f} to {s['cpu_ratio_max']:.3f}) "
                f"| {by['maxscore']:.3f} / {by[AB_NEW]:.3f} "
                f"| {wby['maxscore']:.3f} / {wby[AB_NEW]:.3f} "
                f"| {s['arm_spread']['maxscore']:.2f}x |"
            )
    return "\n".join(rows)


SCALE_RUNS = (("index_scale_nq", "NQ"), ("index_scale_msmarco", "MS MARCO passage"))


def index_scale() -> str:
    """One row per corpus: what the index is, what building it took and what
    its postings would take packed."""
    # sizes, seconds, memory and bits are costs: rounded up
    rows = [
        "| Corpus | Passages | Postings (per passage) | Index file, MB "
        "| Postings' share of the file | Add + build + save, s "
        "| Peak resident memory while building, GiB (bytes per posting) "
        "| Postings packed, bits each: doc-id gaps + frequencies + widths = total "
        "| File with the postings packed, MB (share of the current file) "
        "| What is not postings, share of that file | Runner CPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, label in SCALE_RUNS:
        d = J(name)
        ix, plan, b, p = d["index"], d["file_plan"], d["build_summary"], d["packed_estimate"]["128"]
        width_bits = 8 * p["width_bytes"] / p["postings"]
        rows.append(
            f"| {label} | {ix['docs']:,} | {ix['postings']:,} ({ix['postings_per_doc']:.1f}) "
            f"| {up(ix['file_bytes'] / 1e6, ',.1f')} | {plan['postings_share'] * 100:.1f}% "
            f"| {up(b['add_build_save_s'], '.1f')} "
            f"| {up(b['peak_rss_bytes'] / 2**30, '.2f')} "
            f"({up(b['peak_rss_bytes_per_posting'], '.1f')}) "
            f"| {up(p['doc_bits_per_posting'], '.2f')} + {up(p['tf_bits_per_posting'], '.2f')} "
            f"+ {up(width_bits, '.2f')} = {up(p['bits_per_posting'], '.2f')} "
            f"| {up(plan['planned_bytes'] / 1e6, ',.1f')} "
            f"({up(plan['planned_over_current'], '.3f')}) "
            f"| {plan['other_share_of_planned'] * 100:.1f}% | {d['machine']['cpu']} |"
        )
    return "\n".join(rows)


def index_scale_quality() -> str:
    """BM25 on the MS MARCO dev queries against Pyserini's published numbers."""
    ref = J("packed_postings_prediction")["reference"]["default_k1_0.9_b_0.4"]
    q = J("index_scale_msmarco")["quality"]
    exact, lucene = q["exact_lengths"], q["lucene_norms"]
    rows = [
        f"| BM25, k1 = 0.9, b = 0.4, {exact['queries']:,} dev queries | MRR@10 | Recall@1000 |",
        "|---|---:|---:|",
        f"| Pyserini, published | {ref['rr@10']:.4f} | {ref['recall@1000']:.4f} |",
        f"| Ours, exact lengths | {dn(exact['mrr@10_trec_ties'], '.4f')} "
        f"| {dn(exact['recall@1000'], '.4f')} |",
        f"| Ours, Lucene's one-byte norms | {dn(lucene['mrr@10_trec_ties'], '.4f')} "
        f"| {dn(lucene['recall@1000'], '.4f')} |",
    ]
    return "\n".join(rows)


def scale_value(claim_id: str, v: Any) -> str:
    """One measured value of a packed-postings claim, in the claim's unit."""
    if v is None:
        return "not scored"
    if isinstance(v, list):
        return " and ".join(scale_value(claim_id, x) for x in v)
    # costs round up, quality down (the rounding rule in the docstring)
    if "peak" in claim_id and "per_posting" not in claim_id:
        return f"{up(v / 2**30, '.2f')} GiB"
    if claim_id.endswith("_file"):
        return f"{up(v / 1e9, '.2f')} GB"
    if claim_id.endswith("_postings"):
        return f"{v / 1e6:.1f}M"
    if claim_id.endswith("_build_s"):
        return f"{up(v, '.1f')} s"
    if "mrr" in claim_id or "recall" in claim_id:
        return dn(v, ".4f")
    if "bits" in claim_id or "per_posting" in claim_id:
        return up(v, ".2f")
    return f"{v:.3f}"


def packed_postings_claims() -> str:
    """Every claim of the packed-postings prediction with what was measured."""
    out = J("packed_postings_outcome")
    rows = [
        "| Claim, written before the runs | Probability given | Measured | Held |",
        "|---|---:|---:|---|",
    ]
    for c in out["claims"]:
        held = {True: "yes", False: "**no**", None: "not scored"}[c["held"]]
        rows.append(
            f"| {c['claim']} | {c['p']:.2f} | {scale_value(c['id'], c['value'])} | {held} |"
        )
    return "\n".join(rows)


PACKED_RUNS = (
    ("packed_ab_nq", "NQ"),
    ("packed_ab_msmarco", "MS MARCO passage"),
    ("packed_ab_nq_repeat", "NQ, repeat with `evaluate` out of line"),
    ("packed_ab_msmarco_repeat", "MS MARCO passage, repeat with `evaluate` out of line"),
)
RAW_PATH_RUNS = (
    ("raw_path_check", "as first measured"),
    ("raw_path_check_repeat", "with `evaluate` out of line"),
)


def packed_format() -> str:
    """One row per corpus: the version-3 file against the version-2 file of
    the same index, in bytes, in results and in query time."""
    rows = [
        "| Corpus | Passages | Queries | Version-2 file, MB | Version-3 file, MB (share) "
        "| Packed postings minus the estimate, bytes "
        "| Queries with a different top 10 / different work counters "
        "| Version 3 over version 2, time per query: rounds version 2 led / rounds version 3 led "
        "| Interleaved inside each query | ms per query, version 2 / version 3 "
        "| Load, s, version 2 / version 3 | Runner CPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, label in PACKED_RUNS:
        d = J(name)
        size, ident, r, ph = d["size"], d["identity"], d["rounds"], d["phases"]
        by = r["ratio_by_first"]
        rows.append(
            f"| {label} | {d['build']['docs']:,} | {ident['queries']:,} "
            f"| {size['v2_file_bytes'] / 1e6:,.1f} "
            f"| {size['v3_file_bytes'] / 1e6:,.1f} ({size['v3_over_v2']:.3f}) "
            f"| {size['packed_minus_estimate']} "
            f"| {ident['top_k_mismatches']} / {ident['work_mismatches']} "
            f"| {by['v2']:.3f} / {by['v3']:.3f} | {d['paired']['ratio']:.3f} "
            f"| {r['v2_ms_median']:.2f} / {r['v3_ms_median']:.2f} "
            f"| {ph['load_v2']['wall_s']:.2f} / {ph['load_v3']['wall_s']:.2f} "
            f"| {d['machine']['cpu']} |"
        )
    return "\n".join(rows)


def raw_path() -> str:
    """The raw (version-2) path at this branch against main's build: one row
    per check, eight processes each."""
    rows = [
        "| This branch's build | Commit | Time per query over main's build: median of four pairs "
        "| Pairs main's build led / pairs this build led | The four pairs "
        "| ms per query, main's build / this build | Same top 10 | Runner CPU |",
        "|---|---|---:|---:|---|---:|---|---|",
    ]
    for name, label in RAW_PATH_RUNS:
        c = J(name)
        by, pairs = c["ratio_by_first"], c["pairs"]
        base = sorted(p["base_ms"] for p in pairs)
        new = sorted(p["new_ms"] for p in pairs)
        rows.append(
            f"| {label} | `{c['sha']['new'][0][:7]}` | {c['ratio_median']:.3f} "
            f"| {by['base']:.3f} / {by['new']:.3f} "
            f"| {', '.join(format(p['ratio'], '.3f') for p in pairs)} "
            f"| {(base[1] + base[2]) / 2:.2f} / {(new[1] + new[2]) / 2:.2f} "
            f"| {'yes' if c['same_top_k'] else '**no**'} | {c['machine']['cpu']} |"
        )
    return "\n".join(rows)


def packed_value(claim_id: str, v: Any) -> str:
    """One measured value of a version-3 claim, in the claim's unit."""
    if v is None:
        return "not scored"
    if claim_id in ("v3_identical", "repeat_identical"):
        return f"{v} queries differ"
    if claim_id == "v3_size_is_the_estimate":
        return " and ".join(str(x) for x in v) + " bytes apart"
    if isinstance(v, list):
        return " and ".join(f"{x:.3f}" for x in v)
    return f"{v:.3f}"


def packed_v3_claims() -> str:
    """The version-3 claims of the prediction and the plan's raw-path claim
    with what was measured."""
    return packed_claim_rows(J("packed_v3_outcome")["claims"], "the runs")


def packed_claim_rows(claims: list[dict[str, Any]], before: str) -> str:
    rows = [
        f"| Claim, written before {before} | Probability given | Measured | Held |",
        "|---|---:|---:|---|",
    ]
    for c in claims:
        held = {True: "yes", False: "**no**", None: "not scored"}[c["held"]]
        rows.append(
            f"| {c['claim']} | {c['p']:.2f} | {packed_value(c['id'], c['value'])} | {held} |"
        )
    return "\n".join(rows)


PARTS_RUNS = (
    ("nq", "", "NQ"),
    ("nq", "_rerun", "NQ, rerun"),
    ("msmarco", "", "MS MARCO passage"),
    ("msmarco", "_rerun", "MS MARCO passage, rerun"),
)


def parts_build() -> str:
    """One row per run of the parts-build check: the build in parts against
    the build in one go on the same runner."""
    from search_engine.bench.parts_build import values

    gib = 2**30
    rows = [
        "| Corpus | Passages | Parts (passages a part) | Merged file is the one-build file "
        "| Largest peak of a part, GiB | Merge, anonymous memory, GiB "
        "| Peak resident memory, GiB: in parts / in one go (ratio) "
        "| Build, s: in parts / in one go (ratio) | Of which the merge, s "
        "| Part files over the merged file | Runner CPU |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ds, tag, label in PARTS_RUNS:
        one, parts = J(f"parts_one_{ds}{tag}"), J(f"parts_build_{ds}{tag}")
        v = values(one=one, parts=parts, committed=J(f"index_scale_{ds}"))
        a, b = one["build_summary"], parts["build_summary"]
        on_disk = "not recorded" if v["parts_over_file"] is None else f"{v['parts_over_file']:.3f}"
        rows.append(
            f"| {label} | {parts['index']['docs']:,} "
            f"| {b['parts']} ({parts['parts'][0]['docs']:,}) "
            f"| {'yes' if v['identical'] else '**no**'} "
            f"| {v['part_peak_gib']:.2f} | {v['merge_anon_gib']:.2f} "
            f"| {b['peak_rss_bytes'] / gib:.2f} / {a['peak_rss_bytes'] / gib:.2f} "
            f"({v['peak_over_one_build']:.3f}) "
            f"| {b['add_build_save_s']:.1f} / {a['add_build_save_s']:.1f} "
            f"({v['time_over_one_build']:.3f}) "
            f"| {b['merge_s']:.1f} | {on_disk} | {parts['machine']['cpu']} |"
        )
    return "\n".join(rows)


def parts_claim_rows(claims: list[dict[str, Any]], before: str) -> str:
    rows = [
        f"| Claim, written before {before} | Probability given | Measured | Held |",
        "|---|---:|---:|---|",
    ]
    for c in claims:
        v = c["value"]
        shown = "not recorded" if v is None else ("yes" if v else "no") if "is" in c else f"{v:.3f}"
        held = {True: "yes", False: "**no**", None: "not scored"}[c["held"]]
        rows.append(f"| {c['claim']} | {c['p']:.2f} | {shown} | {held} |")
    return "\n".join(rows)


def parts_build_claims() -> str:
    """The plan's claims on the first runs."""
    return parts_claim_rows(J("parts_build_outcome")["claims"], "the runs")


def parts_build_rerun_claims() -> str:
    """The addendum's claims on the rerun."""
    return parts_claim_rows(J("parts_build_outcome")["rerun"]["claims"], "the rerun")


def scale_size_rows(runs: tuple[tuple[str, str], ...]) -> str:
    """Build cost of each run named, all built in parts on a GitHub runner."""
    gib = 2**30
    rows = [
        "| Collection | Passages | Postings | Parts | Merged file, GB | Build, s (of which merge) "
        "| Largest peak of a part, GiB | Merge, anonymous memory, GiB "
        "| Peak resident memory of the build, GiB | Query, ms (10 results, one thread) "
        "| Runner CPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, label in runs:
        r = J(name)
        b, ix = r["build_summary"], r["index"]
        postings = r["merge"]["postings"]
        q = r["query_time"]
        ms = q.get("k10", q)["mean_ms_median"]  # index_scale times one k, the others two
        rows.append(
            f"| {label} | {ix['docs']:,} | {postings:,} | {b['parts']} "
            f"| {ix['file_bytes'] / 1e9:.2f} "
            f"| {up(b['add_build_save_s'], ',.0f')} ({up(b['merge_s'], '.0f')}) "
            f"| {up(b['part_peak_rss_bytes'] / gib, '.2f')} "
            f"| {up(b['merge_anon_peak_bytes'] / gib, '.2f')} "
            f"| {up(b['peak_rss_bytes'] / gib, '.2f')} | {up(ms, '.1f')} | {r['machine']['cpu']} |"
        )
    return "\n".join(rows)


BUILT_IN_PARTS = (
    ("parts_build_nq", "NQ"),
    ("parts_build_msmarco", "MS MARCO passage"),
    ("wiki_scale", "Wikipedia (DPR, 100-word passages)"),
)


def wiki_scale_sizes() -> str:
    """Build cost at each size measured: the two parts-build first runs and
    the Wikipedia run, all built in parts on a GitHub runner."""
    return scale_size_rows(BUILT_IN_PARTS)


def marco_v2_sizes() -> str:
    """The same table with the MS MARCO v2 prefix run added."""
    return scale_size_rows((*BUILT_IN_PARTS, ("marco_v2_scale", "MS MARCO v2 passage, first 50M")))


def marco_v2_quality() -> str:
    """MRR@100 and recall on the dev queries judged in the prefix, beside the
    whole collection's published BM25 (context, not a reference for the prefix)."""
    ref, r = J("marco_v2_scale_prediction")["reference"], J("marco_v2_scale")["retrieval"]
    rows = [
        "| BM25, k1 = 0.9, b = 0.4 | Queries | MRR@100 | R@100 | R@1000 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in ("dev", "dev2"):
        rows.append(
            f"| Anserini, published, whole collection "
            f"({J('marco_v2_scale_prediction')['next_size_rule']['passages']:,} passages), {s} "
            f"| {r[s]['queries']:,} | {ref[s]['mrr100']:.4f} | {ref[s]['r100']:.4f} "
            f"| {ref[s]['r1000']:.4f} |"
        )
        rows.append(
            f"| Ours, first {J('marco_v2_scale')['index']['docs']:,} passages, {s} queries "
            f"judged in them | {r[s]['kept']:,} | {dn(r[s]['rr100'], '.4f')} "
            f"| {dn(r[s]['r100'], '.4f')} | {dn(r[s]['r1000'], '.4f')} |"
        )
    return "\n".join(rows)


def marco_v2_full_sizes() -> str:
    """Build cost of the 50M prefix and of the whole MS MARCO v2 collection."""
    return scale_size_rows(
        (
            ("marco_v2_scale", "MS MARCO v2 passage, first 50M"),
            ("marco_v2_full", "MS MARCO v2 passage, whole"),
        )
    )


def marco_v2_full_quality() -> str:
    """The whole collection against Anserini's published BM25 on it."""
    ref, r = J("marco_v2_full_prediction")["reference"], J("marco_v2_full")["retrieval"]
    docs = J("marco_v2_full")["index"]["docs"]
    rows = [
        "| BM25, k1 = 0.9, b = 0.4, all passages | Queries | MRR@100 | R@100 | R@1000 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in ("dev", "dev2"):
        rows.append(
            f"| Anserini, published, {s} | {r[s]['kept']:,} | {ref[s]['mrr100']:.4f} "
            f"| {ref[s]['r100']:.4f} | {ref[s]['r1000']:.4f} |"
        )
        rows.append(
            f"| Ours, {docs:,} passages, {s} | {r[s]['kept']:,} | {dn(r[s]['rr100'], '.4f')} "
            f"| {dn(r[s]['r100'], '.4f')} | {dn(r[s]['r1000'], '.4f')} |"
        )
    return "\n".join(rows)


def wiki_scale_quality() -> str:
    """Top-k accuracy by answer match on the NQ test questions, beside the
    reference quoted in the prediction."""
    ref, r = J("wiki_scale_prediction")["reference"], J("wiki_scale")["retrieval"]
    return "\n".join(
        [
            f"| BM25, k1 = 0.9, b = 0.4, {r['questions']:,} NQ test questions "
            "| Top-20 accuracy | Top-100 accuracy |",
            "|---|---:|---:|",
            f"| Pyserini, published | {ref['top20']:.4f} | {ref['top100']:.4f} |",
            f"| Ours, exact lengths | {dn(r['top20'], '.4f')} | {dn(r['top100'], '.4f')} |",
        ]
    )


def scale_claim_rows(
    name: str, four_places: tuple[str, ...], five_places: tuple[str, ...] = ()
) -> str:
    rows = [
        "| Claim, written before the run | Probability given | Measured | Held |",
        "|---|---:|---:|---|",
    ]
    for c in J(name)["claims"]:
        v = c["value"]
        if v is None:
            shown = "not measured"
        elif isinstance(v, int) or c["id"] == "postings":
            shown = f"{v:,.0f}"
        elif c["id"] in five_places:  # quality: rounded down
            shown = dn(v, ".5f")
        elif c["id"] in four_places:
            shown = dn(v, ".4f")
        elif c["id"] == "build_s":  # time: rounded up
            shown = up(v, ",.0f")
        elif "peak" in c["id"] or "gib" in c["id"] or c["id"].startswith("query_ms"):
            shown = up(v, ".2f")  # memory and latency: rounded up
        else:
            shown = f"{v:.2f}"
        held = {True: "yes", False: "**no**", None: "not scored"}[c["held"]]
        rows.append(f"| {c['claim']} | {c['p']:.2f} | {shown} | {held} |")
    return "\n".join(rows)


def wiki_scale_claims() -> str:
    return scale_claim_rows("wiki_scale_outcome", ("top20", "top100"))


def marco_v2_claims() -> str:
    return scale_claim_rows("marco_v2_scale_outcome", ("dev_mrr100", "dev_r1000"))


def marco_v2_full_claims() -> str:
    return scale_claim_rows(
        "marco_v2_full_outcome",
        ("dev_r1000", "dev2_r1000"),
        five_places=("dev_mrr100", "dev2_mrr100"),
    )


def marco_v2_cost() -> str:
    """One node's per-query cost on the 50M index: warm and cold, one thread and all cores."""
    run = J("marco_v2_cost")
    rows = [
        "| Pass | Page cache | Queries/s | Mean, ms | p50, ms | p99, ms | p99.9, ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    one = J("marco_v2_cost_summary")["one_thread_qps"]
    for name, label in (
        ("one_thread_warm", "one thread"),
        ("all_cores_warm", f"{run['threads']} threads at once"),
        ("one_thread_cold", "one thread"),
        ("all_cores_cold", f"{run['threads']} threads at once"),
    ):
        p = run["phases"][name]
        q = p["per_query_median"]
        cache = "cold (dropped)" if p["cold"] else "warm"
        if name == "one_thread_warm":
            qps = f"{one:.0f}"
        elif name == "one_thread_cold":
            qps = f"{q['queries'] / p['rounds'][0]['wall_s']:.0f}"
        else:
            qps = f"{p['qps_median']:.0f}"
        rows.append(
            f"| {label} | {cache} | {qps} | {q['mean_ms']:.1f} | {q['p50_ms']:.1f} "
            f"| {q['p99_ms']:.1f} | {q['p99.9_ms']:.1f} |"
        )
    return "\n".join(rows)


def marco_v2_arms() -> str:
    """The evaluator arms on the 50M index: time against plain MaxScore and load."""
    out = J("marco_v2_arms_outcome")["values"]["arms"]
    rows = [
        "| Evaluator | Time vs plain, all queries | Slowest 1% | Paired inside each query "
        "| 1 thread, q/s | 4 threads, q/s | 4-thread p99, ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in (
        ("maxscore", "MaxScore (default)"),
        ("maxscore+nt+pf8", "MaxScore, norm table + prefetch 8"),
        ("block_maxscore", "block-max MaxScore"),
    ):
        v = out[arm]
        paired = f"{v['paired_ratio']:.2f}" if "paired_ratio" in v else "1.00"
        rows.append(
            f"| {label} | {v['ratio']:.2f} | {v['tail_ratio']:.2f} | {paired} "
            f"| {v['one_thread_qps']:.0f} | {v['loaded_qps']:.0f} | {v['loaded_p99_ms']:.1f} |"
        )
    return "\n".join(rows)


def marco_v2_fp() -> str:
    """The fused pivot on the 50M index: time against plain MaxScore and load."""
    out = J("marco_v2_fp_outcome")["values"]["arms"]
    rows = [
        "| Evaluator | Time vs plain, all queries | Slowest 1% | Paired inside each query "
        "| 1 thread, q/s | 4 threads, q/s | 4-thread p99, ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in (
        ("maxscore", "MaxScore (default)"),
        ("maxscore+fp", "MaxScore, fused pivot"),
        ("maxscore+nt+pf8", "MaxScore, norm table + prefetch 8"),
        ("maxscore+nt+pf8+fp", "MaxScore, norm table + prefetch 8 + fused pivot"),
    ):
        v = out[arm]
        paired = f"{v['paired_ratio']:.3f}" if "paired_ratio" in v else "1.000"
        rows.append(
            f"| {label} | {v['ratio']:.3f} | {v['tail_ratio']:.3f} | {paired} "
            f"| {v['one_thread_qps']:.1f} | {v['loaded_qps']:.1f} | {v['loaded_p99_ms']:.1f} |"
        )
    return "\n".join(rows)


TIER_ARMS = (
    ("maxscore+nt+pf8+fp", "norm table + prefetch 8 + fused pivot (base)"),
    ("maxscore+nt+pf8+fp+t8", "base + high tiers, N = 8"),
    ("maxscore+nt+pf8+fp+t16", "base + high tiers, N = 16"),
    ("maxscore+nt+pf8+fp+t32", "base + high tiers, N = 32"),
)


def tiers_hotpotqa() -> str:
    """High tiers on HotpotQA (packed index, one runner): time against the base
    arm in rounds and paired, and the exact steps, overall and on the slowest 1%."""
    run = J("evaluator_ab_hotpotqa_tiers2")
    steps = J("evaluator_ab_hotpotqa_tiers2_steps")["arms"]

    def cfg(arm: str, part: str) -> dict:
        return next(
            c for c in run["configs"] if c["arm"] == arm and c["part"] == part and c["k"] == 10
        )

    rows = [
        "| Evaluator | Tune part: time vs plain MaxScore | Held-out: vs plain | Held-out: vs base "
        "| Paired vs base, all | Slowest 1%: vs base | Slowest 1%, paired | p99, ms "
        "| Steps a query | Steps, slowest 1% | Lists scanned a step, slowest 1% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    base = cfg(TIER_ARMS[0][0], "held_out")["ratio_to_maxscore_median"]
    for arm, label in TIER_ARMS:
        held = cfg(arm, "held_out")["ratio_to_maxscore_median"]
        s = steps[arm]
        paired, tail_paired = (
            f"{s[g]['paired_over_base']['both']:.3f}" if "paired_over_base" in s[g] else "-"
            for g in ("all", "slowest_1pct")
        )
        rows.append(
            f"| {label} | {cfg(arm, 'tune')['ratio_to_maxscore_median']:.3f} | {held:.3f} "
            f"| {held / base:.3f} | {paired} "
            f"| {s['slowest_1pct']['time_over_base']:.3f} "
            f"| {tail_paired} "
            f"| {cfg(arm, 'all')['p99_ms']:.1f} | {s['all']['per_query']['steps']:,.0f} "
            f"| {s['slowest_1pct']['per_query']['steps']:,.0f} "
            f"| {s['slowest_1pct']['pivot_scan_per_step']:.2f} |"
        )
    return "\n".join(rows)


RANGES_RUNS = (
    ("marco_v2_ranges", "first run (publish every step)"),
    ("marco_v2_ranges2", "after the fix (publish on rise)"),
)


def ranges_50m() -> str:
    """Two doc-id ranges at 50M against the base, at one, two and four client
    threads: p99 and the ranges arm's ratio to the base, loaded q/s, CPU per query."""
    rows = [
        "| Run | Arm | p99, 1 client | p99, 2 clients | p99, 4 clients (every vCPU) "
        "| q/s, 4 clients | CPU per query, 1 client |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, label in RANGES_RUNS:
        o = J(f"{name}_outcome")
        v = o["values"]["arms"]
        label_cpu = f"{label}, {o['cpu'].split(' 64-Core')[0]}"
        for arm, text in (("maxscore+nt+pf8", "base"), ("maxscore+nt+pf8+r2+l0", "two ranges")):
            a = v[arm]
            cells = [
                f"{a['one_client_p99_ms']:.1f} ms",
                f"{a['two_client_p99_ms']:.1f} ms",
                f"{a['loaded_p99_ms']:.1f} ms",
                f"{a['loaded_qps']:.1f}",
                f"{a['cpu_ms_per_query']:.1f} ms",
            ]
            rows.append(f"| {label_cpu} | {text} | " + " | ".join(cells) + " |")
        r = o["ranges_over_base"]
        cells = [
            f"{r['one_client_p99_ms']:.3f}",
            f"{r['two_client_p99_ms']:.3f}",
            f"{r['loaded_p99_ms']:.3f}",
            f"{r['loaded_qps']:.3f}",
            f"{r['one_client_cpu_ms_per_query']:.2f}",
        ]
        rows.append(f"| {label_cpu} | ranges / base | " + " | ".join(cells) + " |")
    return "\n".join(rows)


BP_ARMS = (
    ("maxscore+nt+pf8", "MaxScore + norm table + prefetch 8 (baseline)"),
    ("block_maxscore+nt+pf8", "block-max MaxScore + same switches"),
    ("block_max", "block-max WAND"),
)


def bp_order() -> str:
    """Each arm on BP order against itself and against the baseline on the
    original order: time over all queries and the slowest 1%, steps."""
    rows = [
        "| Dataset | Evaluator | Time, BP / original | Slowest 1%, BP / original "
        "| Steps, BP / original | Time vs baseline on original "
        "| Slowest 1% vs baseline on original | Paired, BP / original |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d, label in (("hotpotqa", "HotpotQA"), ("nq", "NQ")):
        r = J(f"bp_ab_{d}")
        for arm, text in BP_ARMS:
            t, ab = r["times"][arm], r["against_baseline"][arm]
            cells = [
                f"{t['ratio_total']:.3f}",
                f"{t['ratio_slowest_1pct']:.3f}",
                f"{r['work'][arm]['steps']['ratio']:.3f}",
                f"{ab['ratio_total']:.3f}",
                f"{ab['ratio_slowest_1pct']:.3f}",
                f"{r['paired'][arm]['first_touch']:.3f}",
            ]
            rows.append(f"| {label} | {text} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def shard50m() -> str:
    """One client's latency at 50M: the whole index in one process against four
    shards, in one round and in two."""
    r = J("shard50m")["one_client"]["arms"]
    rows = ["| Arm, one client | p50 | p99 | p99.9 |", "|---|---:|---:|---:|"]
    for arm, label in (
        ("W", "W: one process, whole index"),
        ("S1", "S1: four shards"),
        ("S2", "S2: four shards, two rounds"),
    ):
        a = r[arm]
        rows.append(
            f"| {label} | {a['p50_ms']:.2f} ms | {a['p99_ms']:.1f} ms | {a['p99.9_ms']:.1f} ms |"
        )
    return "\n".join(rows)


def shard_hosts() -> str:
    """One client's latency at 50M with each shard on its own runner, against the
    same four shards on one runner and the whole index, plus 4 clients."""
    r = J("shard_hosts")
    a, ld, s = r["one_client"]["arms"], r["loaded_summary"], r["summary"]
    rows = [
        "| Arm | One client p50 | One client p99 | p99.9 | 4 clients q/s | 4 clients p99 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, label in (
        ("W", "W: whole index, hub"),
        ("S1L", "S1L: four shards, hub"),
        ("S1R", "S1R: four shard runners, gross"),
    ):
        x, l4 = a[arm], ld[arm]["4"]
        rows.append(
            f"| {label} | {up(x['p50_ms'], '.2f')} ms | {up(x['p99_ms'], '.1f')} ms "
            f"| {up(x['p99.9_ms'], '.1f')} ms | {dn(l4['qps'], '.0f')} "
            f"| {up(l4['p99_ms'], '.1f')} ms |"
        )
    rows.append(
        f"| S1R net of the tunnel ({s['slowest_tunnel_pingpong_p50_ms']:.2f} ms) | - "
        f"| {up(s['s1r_net_p99_ms'], '.1f')} ms | - | - "
        f"| {up(s['s1r_loaded_net_p99_ms'], '.1f')} ms |"
    )
    return "\n".join(rows)


def suggest_served() -> str:
    """/suggest over HTTP on the demo's 2M-title table: closed loop at 1 and 4
    clients, open loop at set rates; each cell spans the row's blocks."""
    r = J("suggest_served")

    def span(vals: list[float], f: str) -> str:
        lo, hi = min(vals), max(vals)
        return f"{lo:{f}}" if f"{lo:{f}}" == f"{hi:{f}}" else f"{lo:{f}} to {hi:{f}}"

    rows = [
        "| Load | Strings | q/s | p50 | p99 | p99.9 | Server CPU per request |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in (1, 4):
        for name, label in (("typed", "typed prefixes"), ("worst", "largest ranges")):
            xs = [x for x in r["rows"] if x["set"] == name and x["concurrency"] == c]
            rows.append(
                f"| {c} client{'s' if c > 1 else ''}, closed loop | {label} "
                f"| {span([x['qps'] for x in xs], ',.0f')} "
                f"| {span([x['external_latency_ms']['p50'] for x in xs], '.2f')} ms "
                f"| {span([x['external_latency_ms']['p99'] for x in xs], '.2f')} ms "
                f"| {span([x['external_p999_ms'] for x in xs], '.2f')} ms "
                f"| {span([x['server_cpu_ms_per_request'] for x in xs], '.2f')} ms |"
            )
    for rate in sorted({x["offered_qps"] for x in r["open_rows"]}):
        xs = [x for x in r["open_rows"] if x["offered_qps"] == rate]
        rows.append(
            f"| {rate:,.0f} q/s offered, open loop | typed prefixes "
            f"| {span([x['achieved_qps'] for x in xs], ',.0f')} "
            f"| {span([x['latency_ms']['p50'] for x in xs], '.2f')} ms "
            f"| {span([x['latency_ms']['p99'] for x in xs], '.2f')} ms "
            f"| {span([x['latency_p999_ms'] for x in xs], '.2f')} ms | - |"
        )
    return "\n".join(rows)


def bp_cost() -> str:
    """What BP costs and saves per dataset, on both runners that ran it."""
    rows = [
        "| Dataset | Documents | Queries | Runner | BP wall | BP CPU | Peak resident "
        "| Gap cost, BP / original | Packed postings, BP / original | Same order on both runners |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for d, label in (("hotpotqa", "HotpotQA"), ("nq", "NQ")):
        a, o = J(f"bp_ab_{d}"), J(f"bp_ab_{d}_order")
        same = "yes" if a["bp"]["order_sha256"] == o["bp"]["order_sha256"] else "no"
        for r, job in ((a, "measurement"), (o, "repeat")):
            cpu = r["machine"]["cpu"].split(" 80-Core")[0].split(" 96-Core")[0]
            cells = [
                f"{r['docs']:,}",
                f"{a['queries']:,}" if job == "measurement" else "-",
                f"{cpu} ({job})",
                f"{r['bp']['wall_s']:.0f} s",
                f"{r['bp']['cpu_s']:.0f} s",
                f"{r['peak_rss_kib'] / 2**20:.2f} GiB",
                f"{r['log_gap_bits']['bp'] / r['log_gap_bits']['orig']:.3f}",
                f"{r['packed_ratio']:.3f}",
                same,
            ]
            rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


TIE_ARMS = (
    ("exact_trec", "trec_eval's (highest id first)", "exact"),
    ("exact_anserini", "Anserini's (lowest id first)", "exact"),
    ("lucene_trec", "trec_eval's (highest id first)", "Lucene's one byte"),
    ("lucene_anserini", "Anserini's (lowest id first)", "Lucene's one byte"),
)


def marco_v2_ties() -> str:
    """The rerun's four arms on the whole collection, against Anserini's BM25."""
    ref = J("marco_v2_ties_prediction")["reference"]
    v = J("marco_v2_ties_outcome")["values"]
    rows = [
        "| Tie order | Lengths | MRR@100, dev | MRR@100, dev2 | Share of the gap closed, "
        "dev / dev2 | R@1000, dev | R@1000, dev2 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm, order, lengths in TIE_ARMS:
        d, d2 = v[arm]["dev"], v[arm]["dev2"]
        rows.append(
            f"| {order} | {lengths} | {d['mrr100']:.5f} | {d2['mrr100']:.5f} "
            f"| {100 * d['share_of_gap_closed']:.1f}% / {100 * d2['share_of_gap_closed']:.1f}% "
            f"| {d['r1000']:.4f} | {d2['r1000']:.4f} |"
        )
    rows.append(
        f"| Anserini, published | | {ref['dev']['mrr100']:.4f} | {ref['dev2']['mrr100']:.4f} "
        f"| | {ref['dev']['r1000']:.4f} | {ref['dev2']['r1000']:.4f} |"
    )
    return "\n".join(rows)


def marco_v2_ties_claims() -> str:
    rows = [
        "| Claim, written before the rerun | Probability given | Measured | Held |",
        "|---|---:|---:|---|",
    ]
    for c in J("marco_v2_ties_outcome")["claims"]:
        shown = f"{c['value']:.4f}" if c["id"].endswith("r1000") else f"{c['value']:.5f}"
        held = {True: "yes", False: "**no**"}[c["held"]]
        rows.append(f"| {c['claim']} | {c['p']:.2f} | {shown} | {held} |")
    return "\n".join(rows)


def marco_v2_norms() -> str:
    """The tie rerun's four arms again with the corrected one-byte encoding."""
    ref = J("marco_v2_norms_prediction")["reference"]
    v = J("marco_v2_norms_outcome")["values"]
    old = J("marco_v2_ties_outcome")["values"]
    rows = [
        "| Tie order | Lengths | MRR@100, dev | MRR@100, dev2 | Moved from the run above, "
        "dev / dev2 | R@1000, dev | R@1000, dev2 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm, order, lengths in TIE_ARMS:
        d, d2 = v[arm]["dev"], v[arm]["dev2"]
        moved = [v[arm][s]["mrr100"] - old[arm][s]["mrr100"] for s in ("dev", "dev2")]
        rows.append(
            f"| {order} | {lengths} | {d['mrr100']:.5f} | {d2['mrr100']:.5f} "
            f"| {' / '.join(f'{m:+.6f}' if m else '0' for m in moved)} "
            f"| {d['r1000']:.5f} | {d2['r1000']:.5f} |"
        )
    rows.append(
        f"| Anserini, published | | {ref['dev']['mrr100']:.4f} | {ref['dev2']['mrr100']:.4f} "
        f"| | {ref['dev']['r1000']:.4f} | {ref['dev2']['r1000']:.4f} |"
    )
    return "\n".join(rows)


def marco_v2_norms_claims() -> str:
    rows = [
        "| Claim, written before the rerun | Probability given | Measured | Held |",
        "|---|---:|---:|---|",
    ]
    for c in J("marco_v2_norms_outcome")["claims"]:
        held = {True: "yes", False: "**no**"}[c["held"]]
        rows.append(f"| {c['claim']} | {c['p']:.2f} | {c['value']:.5f} | {held} |")
    return "\n".join(rows)


LANES = (("msmarco", "MS MARCO v1, 8.8M"), ("v2_50m", "MS MARCO v2, first 50M"))


def lucene_lanes_latency() -> str:
    """One-thread query time of Lucene and ours on the same queries, both designs."""
    rows = [
        "| Collection | Queries | Statistic | Lucene ms | Ours ms | Lucene / ours, paired "
        "| Lucene / ours, blocks |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for job, name in LANES:
        r = J(f"lucene_lanes_{job}")
        p, b = r["paired"], r["blocks"]
        for stat in ("p50", "mean", "p99"):
            lucene, ours = p[f"lucene_{stat}_ms"], p[f"ours_{stat}_ms"]
            blocks = b[f"lucene_{stat}_ms"] / b[f"ours_{stat}_ms"]
            rows.append(
                f"| {name} | {r['queries']:,} | {stat} | {dn(lucene, '.2f')} | {up(ours, '.2f')} "
                f"| {dn(lucene / ours, '.3f')} | {dn(blocks, '.3f')} |"
            )
    return "\n".join(rows)


def lucene_lanes_builds() -> str:
    """Build time at equal worker counts: both builds of each arm."""
    rows = [
        "| Collection | Threads | Anserini s (both builds) | Ours s (both builds) "
        "| Anserini / ours, medians |",
        "|---|---:|---:|---:|---:|",
    ]
    for job, name in LANES:
        b = J(f"lucene_lanes_{job}")["build_summary"]
        for n in (1, 4):
            if f"A{n}" not in b:
                continue
            lucene, ours = b[f"A{n}"], b[f"O{n}"]
            rows.append(
                f"| {name} | {n} | {' / '.join(dn(s, '.1f') for s in lucene['all_s'])} "
                f"| {' / '.join(up(s, '.1f') for s in ours['all_s'])} "
                f"| {dn(lucene['median_s'] / ours['median_s'], '.3f')} |"
            )
    return "\n".join(rows)


def lucene_lanes_claims() -> str:
    def shown(c: dict[str, Any]) -> str:
        v, kind = c["value"], c["id"].split(":")[0]
        if kind == "target":
            return "; ".join(f"{s} {both(v[s])}" for s in ("mean", "p99"))
        if kind == "designs_agree":
            return " / ".join(up(v[j], ".3f") for j, _ in LANES)
        if kind == "docs":
            return " / ".join({True: "yes", False: "no"}[v[j]] for j, _ in LANES)
        if kind == "quality":
            return f"{v['lucene_norms']:.5f} / {v['exact']:.5f}"
        if kind == "unexplained":
            return str(v)
        return both(v) if isinstance(v, dict) else dn(v, ".3f")

    def both(v: dict[str, float]) -> str:
        return f"{dn(v['paired'], '.3f')} / {dn(v['blocks'], '.3f')}"

    text = {c["id"]: c["claim"] for c in J("lucene_lanes_prediction")["claims"]}
    rows = [
        "| Claim, written before the runs | Probability given | Measured | Held |",
        "|---|---:|---:|---|",
    ]
    for c in J("lucene_lanes_outcome")["claims"]:
        held = {True: "yes", False: "**no**"}[c["held"]]
        rows.append(f"| {text[c['id']]} | {c['p']:.2f} | {shown(c)} | {held} |")
    return "\n".join(rows)


def packed_v3_repeat_claims() -> str:
    """The repeat plan's claims with what the repeat measured."""
    return packed_claim_rows(J("packed_v3_outcome")["repeat"]["claims"], "the repeat")


def hnsw_storage() -> str:
    """The demo's HNSW index with its vectors stored as float32, float16 and int8."""
    demo, beir = J("hnsw_storage_demo"), J("beir_dense_storage")
    efs = [p["ef"] for p in demo["storages"][0]["sweep"]]
    rows = [
        "| Storage | File GB | recall@10 at ef "
        + " / ".join(str(e) for e in efs)
        + " | recall@10, exact search | "
        + " | ".join(f"{r['dataset']} nDCG@10 (top-10 overlap)" for r in beir["results"])
        + " |",
        "|---|---:|---:|---:|" + "---:|" * len(beir["results"]),
    ]
    for s in demo["storages"]:
        name = s["storage"]
        rec = " / ".join(f"{p['recall@10']:.4f}" for p in s["sweep"])
        cells = " | ".join(
            f"{r['ndcg@10'][name]:.4f} ({r['top10_overlap_with_f32'][name]:.3f})"
            for r in beir["results"]
        )
        exact = f"{s['exact_recall@10']:.4f}"
        rows.append(f"| {name} | {s['file_bytes'] / 1e9:.2f} | {rec} | {exact} | {cells} |")
    return "\n".join(rows)


def hnsw_storage_speed() -> str:
    """One-thread speed on the 1M arXiv graph in each storage, then the demo
    API alone on the machine with the 2M index in each storage."""
    sp = J("hnsw_storage_speed_1m")
    efs = sorted({r["ef"] for r in sp["summary"]})
    head = " | ".join(f"ef {e}: recall@10, QPS (min-max), vs f32" for e in efs)
    rows = [f"| Storage | {head} |", "|---|" + "---:|" * len(efs)]
    for s in ("f32", "f16", "i8"):
        cells = []
        for e in efs:
            r = next(x for x in sp["summary"] if x["storage"] == s and x["ef"] == e)
            cells.append(
                f"{r['recall@10']:.4f}, {r['qps_median']:,.0f} ({r['qps_min']:,.0f}-"
                f"{r['qps_max']:,.0f}), {r['qps_vs_f32']:.2f}x"
            )
        rows.append(f"| {s} | " + " | ".join(cells) + " |")

    def cell(name: str, kind: str, c: int) -> str:
        try:
            runs = J(f"demo_quant_{name}_{kind}")["runs"]
        except FileNotFoundError:
            return "not run"
        r = next(x for x in runs if x["concurrency"] == c)
        e = r["external_latency_ms"]
        return f"{e['p50']:.1f} / {e['p99']:.1f} ({r['paging']['swapins']:,})"

    rows += [
        "",
        "| Demo index | fresh server, first 60 s, hybrid c = 1 | hybrid c = 1 | hybrid c = 8 "
        "| interleaved c = 1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in (
        ("f32", "f32"),
        ("f16", "f16"),
        ("i8", "i8"),
        ("f16_willneed", "f16 + WILLNEED"),
    ):
        rows.append(
            f"| {label} | {cell(name, 'cold', 1)} | {cell(name, 'hybrid', 1)} "
            f"| {cell(name, 'hybrid', 8)} | {cell(name, 'interleave', 1)} |"
        )
    return "\n".join(rows)


RENDERERS: dict[str, Callable[[], str]] = {
    "beir_bm25": beir_bm25,
    "analyzer_corpora": analyzer_corpora,
    "beir_hybrid": beir_hybrid,
    "hybrid_phase_a": hybrid_phase_a,
    "splade13": splade13,
    "rerank13": rerank13,
    "reranker_finetune": reranker_finetune,
    "hnsw_100000": lambda: hnsw("hnsw_100000"),
    "hnsw_1000000": lambda: hnsw("hnsw_1000000"),
    "deep_ann": deep_ann,
    "hnsw_storage": hnsw_storage,
    "hnsw_storage_speed": hnsw_storage_speed,
    "demo_load": demo_load,
    "demo_load_hybrid": demo_load_hybrid,
    "demo_load_r3": demo_load_r3,
    "serve_memory": serve_memory,
    "answer_eval": answer_eval,
    "judge_validation": judge_validation,
    "judge_negatives": judge_negatives,
    "query_understanding": query_understanding,
    "live_index": live_index,
    "interleaving_sim": interleaving_sim,
    "wand_equality": wand_equality,
    "wand_profile": wand_profile,
    "bm25_speed": bm25_speed,
    "xproc_scale": xproc_scale,
    "xproc_node": xproc_node,
    "coord_ab": coord_ab,
    "coord_workers": coord_workers,
    "coord_rs": coord_rs,
    "shard_rs": shard_rs,
    "shard_prof": shard_prof,
    "shard_place": shard_place,
    "shard_floor": shard_floor,
    "shard_lead": shard_lead,
    "lead_served": lead_served,
    "ltr_sim": ltr_sim,
    "evaluator_ab": evaluator_ab,
    "evaluator_ab_runs": evaluator_ab_runs,
    "served_ab": served_ab,
    "index_scale": index_scale,
    "index_scale_quality": index_scale_quality,
    "packed_format": packed_format,
    "parts_build": parts_build,
    "parts_build_claims": parts_build_claims,
    "parts_build_rerun_claims": parts_build_rerun_claims,
    "wiki_scale_sizes": wiki_scale_sizes,
    "wiki_scale_quality": wiki_scale_quality,
    "wiki_scale_claims": wiki_scale_claims,
    "marco_v2_sizes": marco_v2_sizes,
    "marco_v2_quality": marco_v2_quality,
    "marco_v2_claims": marco_v2_claims,
    "marco_v2_full_sizes": marco_v2_full_sizes,
    "marco_v2_full_quality": marco_v2_full_quality,
    "marco_v2_full_claims": marco_v2_full_claims,
    "marco_v2_ties": marco_v2_ties,
    "marco_v2_cost": marco_v2_cost,
    "marco_v2_arms": marco_v2_arms,
    "marco_v2_fp": marco_v2_fp,
    "tiers_hotpotqa": tiers_hotpotqa,
    "ranges_50m": ranges_50m,
    "bp_order": bp_order,
    "bp_cost": bp_cost,
    "shard50m": shard50m,
    "shard_hosts": shard_hosts,
    "suggest_served": suggest_served,
    "marco_v2_ties_claims": marco_v2_ties_claims,
    "marco_v2_norms": marco_v2_norms,
    "marco_v2_norms_claims": marco_v2_norms_claims,
    "lucene_lanes_latency": lucene_lanes_latency,
    "lucene_lanes_builds": lucene_lanes_builds,
    "lucene_lanes_claims": lucene_lanes_claims,
    "packed_v3_claims": packed_v3_claims,
    "packed_v3_repeat_claims": packed_v3_repeat_claims,
    "raw_path": raw_path,
    "packed_postings_claims": packed_postings_claims,
    "xproc_faults": xproc_faults,
}

BLOCK = re.compile(
    r"<!-- BEGIN GENERATED: (?P<name>[\w-]+) -->\n(?P<body>.*?)<!-- END GENERATED: (?P=name) -->",
    re.S,
)
BLOCK_NAMES = re.compile(r"<!-- BEGIN GENERATED: ([\w-]+) -->")


def render(text: str) -> str:
    def sub(m: re.Match[str]) -> str:
        name = m.group("name")
        return (
            f"<!-- BEGIN GENERATED: {name} -->\n{RENDERERS[name]()}\n<!-- END GENERATED: {name} -->"
        )

    return BLOCK.sub(sub, text)


# -- prose numbers -------------------------------------------------------------

# A number token: optional sign, digits with optional thousands commas and decimals.
NUMBER = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")
# Spans that are not prose claims: generated blocks, fenced code, inline code,
# link targets, HTML comments.
SKIP = re.compile(
    r"<!-- BEGIN GENERATED: ([\w-]+) -->.*?<!-- END GENERATED: \1 -->"
    r"|```.*?```|`[^`\n]*`|\]\([^)]*\)|<!--.*?-->"
    r"|^\s*\d+\.(?=\s)",  # ordered-list markers
    re.S | re.M,
)


def number_tokens(text: str) -> list[tuple[int, str]]:
    """(offset, token) of every number in README prose. Digits glued to a
    letter or ``@ _ . / :`` before them are part of a name (``nDCG@10``,
    ``bge-small-en-v1.5``, ``M4``) and are not claims."""
    masked = list(text)
    for m in SKIP.finditer(text):
        masked[m.start() : m.end()] = " " * (m.end() - m.start())
    s = "".join(masked)
    out = []
    for m in NUMBER.finditer(s):
        start, tok = m.start(), m.group()
        before = s[start - 1] if start else " "
        if tok[0] in "+-" and before.isalnum():
            if before.isalpha():  # a name such as "Touché-2020"
                continue
            start, tok = start + 1, tok[1:]  # a range such as "0.5-0.7"
        elif before.isalnum() or before in "@_./:":
            continue
        out.append((start, tok))
    return out


def nums(s: str) -> list[int]:
    """Integers written in a results string, e.g. the corpus description
    ``"first 100,000 arXiv cs.* abstracts"`` -> ``[100000]``."""
    return [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\d|\d", s)]


def lines(path: str) -> int:
    """Line count of a committed file (fixtures, the labelling file)."""
    return len((ROOT / path).read_text().splitlines())


def speed_config(name: str, evaluator: str, k: int) -> dict:
    r = next(x for x in J("bm25_speed")["datasets"] if x["dataset"] == name)
    return next(c for c in r["configs"] if c["evaluator"] == evaluator and c["k"] == k)


def bucket_wins() -> tuple[int, list[tuple[str, str, int]]]:
    """Profile query-length buckets at k = 10: how many there are, and the
    (dataset, bucket, queries) where block-max beat MaxScore."""
    total, wins = 0, []
    for name in WAND_DATASETS:
        c = {r["config"]: r for r in J(f"wand_profile_{name}")["configs"]}
        bm = c["block-max b=128 k=10"]["by_query_terms"]
        for bucket, m in c["maxscore k=10"]["by_query_terms"].items():
            total += 1
            if bm[bucket]["speedup"] > m["speedup"]:
                wins.append((name, bucket, m["queries"]))
    return total, wins


def profile_config(name: str, config: str) -> dict:
    return next(r for r in J(f"wand_profile_{name}")["configs"] if r["config"] == config)


def equality_speedup(prefix: str, name: str, k: int, norms: bool = False) -> float:
    return next(
        c["speedup"]
        for c in J(f"{prefix}_equality_{name}")["configs"]
        if c["k"] == k and c["lucene_norms"] == norms
    )


SAFE = {
    "J": J,
    "bucket_wins": bucket_wins,
    "speed_config": speed_config,
    "profile_config": profile_config,
    "equality_speedup": equality_speedup,
    "nums": nums,
    "lines": lines,
    "load1": load1,
    "node_layouts": node_layouts,
    "ab_row": ab_row,
    "ab_design": ab_design,
    "served_stats": served_stats,
    "served_arms": served_arms,
    "AB_NEW": AB_NEW,
    "node_peak_row": node_peak_row,
    "node_p99_50": node_p99_50,
    "node_generator_max": node_generator_max,
    "parroting": parroting,
    "statistics": statistics,
    "math": math,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "round": round,
    "sorted": sorted,
    "int": int,
    "float": float,
    "isinstance": isinstance,
    "dict": dict,
    "zip": zip,
}


def directed(value: float, fmt: str, way: str) -> str:
    """``value`` rounded down or up (``way``) at ``fmt``'s precision, then
    formatted: ``.Nf`` keeps N decimals, ``.N%`` N decimals of the percentage,
    ``d`` and ``,`` (no precision) whole numbers. The value is first rounded to
    10 decimals, so float noise (0.1 + 0.2, 1.0500000000000003) is not rounded
    up a whole display unit."""
    if way not in ("down", "up"):
        raise ValueError(f"round must be 'down' or 'up', not {way!r}")
    m = re.search(r"\.(\d+)([f%])", fmt)
    places = int(m.group(1)) if m else 0
    pct = bool(m) and m.group(2) == "%"
    d = decimal.Decimal(repr(float(value))) * (100 if pct else 1)
    # float noise first: 1.0500000000000003 is 1.05, not a value to round up
    d = d.quantize(decimal.Decimal("1e-10"), rounding=decimal.ROUND_HALF_EVEN)
    mode = decimal.ROUND_FLOOR if way == "down" else decimal.ROUND_CEILING
    q = d.quantize(decimal.Decimal(1).scaleb(-places), rounding=mode)
    if pct:
        q = q / 100
    if not m:
        return format(int(q), fmt)
    return format(float(q), fmt)


def dn(value: float, fmt: str) -> str:
    """A gain, speed or score in a generated table: rounded down."""
    return directed(value, fmt, "down")


def up(value: float, fmt: str) -> str:
    """A cost, latency, loss or memory figure in a generated table: rounded up."""
    return directed(value, fmt, "up")


# Measured entries whose fmt rounds a fraction (``.Nf`` or ``.N%``, N >= 0)
# and that carry no ``round`` direction: this may only fall.
UNDIRECTED_LIMIT = 740


def undirected(manifest: dict) -> list[dict]:
    """Measured entries that round a fraction to nearest, with no direction."""
    return [
        e
        for e in manifest.get("n", [])
        if e.get("kind", "measured") == "measured"
        and "round" not in e
        and re.search(r"\.\d+[f%]", e.get("fmt", ""))
    ]


def check_numbers(text: str, manifest: dict) -> list[str]:
    """Problems with README prose numbers: unmapped, ambiguous or mismatched."""
    problems: list[str] = []
    covered: set[int] = set()
    for e in manifest.get("n", []):
        near = e["near"]
        hits = [m.start() for m in re.finditer(re.escape(near), text)]
        if len(hits) != 1:
            problems.append(f"near {near!r} occurs {len(hits)} times in README (need exactly 1)")
            continue
        base = hits[0]
        kind = e.get("kind", "measured")
        if kind in ("target", "definition"):
            if not e.get("reason"):
                problems.append(f"{kind} entry {near!r} needs a reason")
            covered.update(range(base, base + len(near)))
            continue
        t = e["text"]
        if near.count(t) != 1:
            problems.append(f"text {t!r} must occur exactly once in near {near!r}")
            continue
        pos = base + near.index(t)
        try:
            # Globals, not locals, so names resolve inside comprehensions.
            value = eval(e["expr"], {"__builtins__": {}, **SAFE})
            if "round" in e:
                shown = directed(value, e.get("fmt", ""), e["round"])
            else:
                shown = format(value, e.get("fmt", ""))
        except Exception as exc:
            problems.append(f"{t!r} near {near!r}: expr failed: {exc}")
            continue
        if shown != t:
            problems.append(f"{t!r} near {near!r}: results give {shown!r}")
        covered.update(range(pos, pos + len(t)))
    n_undirected = len(undirected(manifest))
    if n_undirected > UNDIRECTED_LIMIT:
        problems.append(
            f"{n_undirected} rounded entries have no round direction"
            f" (limit {UNDIRECTED_LIMIT}): give new entries round = 'down' or 'up'"
        )
    for off, tok in number_tokens(text):
        if off not in covered:
            line = text.count("\n", 0, off) + 1
            ctx = text[max(0, off - 40) : off + len(tok) + 20].replace("\n", " ")
            problems.append(f"README:{line}: unmapped number {tok!r} in ...{ctx}...")
    return problems


# -- absence claims ------------------------------------------------------------

# A phrase saying something was not measured, run or claimed.
ABSENCE = re.compile(
    r"\b(?:not|never)\s+(?:yet\s+|been\s+|ever\s+|re-)*"
    r"(?:measured|run|timed|tested|tried|claimed|scored|evaluated|recorded|done|built"
    r"|repeated|compared|checked|served|made)\b"
    r"|\b(?:has|have|had)\s+not\s+(?:yet\s+)?(?:run|been)\b|\bhasn't\b"
    r"|\bno\s+(?:\w+\s+){0,2}(?:run|runs|measurement|measurements)\b(?!\s+(?:of|is))"
    r"|\bnot\s+yet\b|\buntested\b|\bunmeasured\b|\bplanned\b|\bunscored\b"
    r"|\bnot\s+(?:a\s+)?(?:result|claim)s?\b|\bdoes\s+not\s+claim\b",
    re.I,
)
# Entries with ``none`` (no file could contradict them): this may only fall.
NO_FILE_LIMIT = 14


def prose_mask(text: str) -> str:
    """``text`` with code, link targets, comments and generated blocks blanked,
    newlines kept, so offsets and line numbers still match ``text``."""
    out = list(text)
    for m in SKIP.finditer(text):
        for i in range(m.start(), m.end()):
            if out[i] != "\n":
                out[i] = " "
    return "".join(out)


def file_sha256(path: str) -> str | None:
    """sha256 of a committed file (relative to the repo), None if it is absent."""
    f = ROOT / path
    if not f.is_file():
        return None
    return hashlib.sha256(f.read_bytes()).hexdigest()


def results_matching(pattern: str) -> list[str]:
    """Committed-tree paths (relative to the repo) that ``pattern`` matches."""
    return sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(pattern))


def check_absences(
    texts: dict[str, str],
    manifest: dict,
    matching: Callable[[str], list[str]] = results_matching,
    digest: Callable[[str], str | None] = file_sha256,
) -> list[str]:
    """Problems with absence claims in ``texts`` (file name -> text; README.md
    is read as prose, other files whole): unregistered, ambiguous, stale
    entries, and claims a committed results file now contradicts, by
    existing or by no longer matching its pinned hash."""
    problems: list[str] = []
    hits: dict[str, list[re.Match[str]]] = {}
    for name, text in texts.items():
        scan = prose_mask(text) if name.endswith(".md") else text
        hits[name] = list(ABSENCE.finditer(scan))
    covered: set[tuple[str, int]] = set()
    n_none = 0
    for e in manifest.get("a", []):
        name, near = e.get("file", "README.md"), e["near"]
        text = texts.get(name)
        if text is None:
            problems.append(f"absence entry {near!r}: unknown file {name!r}")
            continue
        at = [m.start() for m in re.finditer(re.escape(near), text)]
        if len(at) != 1:
            problems.append(f"absence near {near!r} occurs {len(at)} times in {name} (need 1)")
            continue
        lo, hi = at[0], at[0] + len(near)
        inside = [m for m in hits[name] if lo <= m.start() and m.end() <= hi]
        if not inside:
            problems.append(f"absence entry {near!r} holds no absence phrase: drop it")
        covered.update((name, m.start()) for m in inside)
        globs, pins, none = e.get("contradicted_by", []), e.get("unchanged", {}), e.get("none")
        if bool(globs or pins) == bool(none):
            problems.append(
                f"absence entry {near!r} needs contradicted_by or unchanged, or none; not both"
            )
            continue
        if none:
            n_none += 1
            continue
        for path, want in pins.items():
            if not path.startswith("results/"):
                problems.append(f"absence entry {near!r}: {path!r} is not under results/")
                continue
            got = digest(path)
            if got is None:
                problems.append(f"absence entry {near!r}: pinned {path} does not exist")
            elif got != want:
                problems.append(
                    f"{name}: {path} changed since absence claim {near!r} was written:"
                    " re-read the claim against it, then update its sha256"
                )
        for g in globs:
            if not g.startswith("results/"):
                problems.append(f"absence entry {near!r}: {g!r} is not under results/")
                continue
            for path in matching(g):
                problems.append(
                    f"{name}: absence claim {near!r} is contradicted by {path}:"
                    " rewrite it with that run, or narrow it"
                )
    if n_none > NO_FILE_LIMIT:
        problems.append(
            f"{n_none} absence entries name no file (limit {NO_FILE_LIMIT}):"
            " name the results file that would contradict a new claim"
        )
    for name, ms in hits.items():
        for m in ms:
            if (name, m.start()) not in covered:
                line = texts[name].count("\n", 0, m.start()) + 1
                problems.append(
                    f"{name}:{line}: absence claim {m.group()!r} has no entry in"
                    " tests/readme_absences.toml"
                )
    return problems


def check(text: str | None = None) -> list[str]:
    text = README.read_text() if text is None else text
    problems = []
    rendered = render(text)
    if rendered != text:
        problems.append("generated tables are stale: run `python -m search_engine.readme`")
    begun = BLOCK_NAMES.findall(text)
    closed = [m.group("name") for m in BLOCK.finditer(text)]
    if sorted(begun) != sorted(closed):
        problems.append(f"unterminated generated block(s): {sorted(set(begun) - set(closed))}")
    for missing in set(RENDERERS) - set(closed):
        problems.append(f"no generated block for {missing!r} in README")
    for m in BLOCK.finditer(text):
        if not m.group("body").strip():
            problems.append(f"generated block {m.group('name')!r} is empty")
    manifest = tomllib.loads(MANIFEST.read_text())
    problems += check_numbers(text, manifest)
    texts = {"README.md": text, "docs/index.html": PAGES.read_text()}
    problems += check_absences(texts, tomllib.loads(ABSENCES.read_text()))
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        problems = check()
        for p in problems:
            print(p)
        sys.exit(1 if problems else 0)
    text = README.read_text()
    README.write_text(render(text))
    print("README tables rendered; run with --check to verify prose numbers")


if __name__ == "__main__":
    main()
