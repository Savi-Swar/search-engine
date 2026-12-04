"""Validate the answer judge against public human attribution labels.

The citation-precision numbers in the README come from a model judge. This
module measures that judge against labels people gave in published datasets:
none of the labels are ours.

* ALCE (Gao et al., 2023, MIT): for sentences that LLM systems wrote with
  citations, annotators scored whether each cited passage fully (2), partially
  (1) or not (0) supports the sentence. This is our format exactly: one
  sentence, one cited passage. "Supported" means score 2, which matches the
  judge's instruction ("states or directly implies everything the sentence
  claims"). Identical (sentence, passage) pairs with conflicting scores are
  dropped.
* AttributionBench (Li et al., 2024, Apache-2.0): claim, evidence and a human
  attributable / not-attributable label, merged from earlier datasets. Only
  sources with a permissive licence are used (``SOURCES``), only items with
  evidence, and only those whose evidence fits the judge's 1,500-character
  passage window, so the judge always sees all of it.

    # freeze the items (downloads the pinned files, checks sha256)
    uv run python -m search_engine.bench.judge_validation \\
        --export eval/judge_validation/items.json.gz
    # judge them with one model (any Ollama model; the Kaggle kernel runs both)
    SE_LLM_BACKEND=ollama uv run python -m search_engine.bench.judge_validation \\
        --items eval/judge_validation/items.json.gz --judge-model qwen2.5:7b-instruct \\
        --out judge_validation_qwen7b
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from search_engine.answer import Passage, default_llm, supports
from search_engine.bench.answer_stats import wilson
from search_engine.bench.util import machine, save
from search_engine.pins import ALCE_HUMAN_EVAL, ATTRIBUTION_BENCH

MAX_PASSAGE = 1500  # the judge prompt's passage window (answer.supports)
MAX_CLAIM = 600

# AttributionBench sources, by the licence of the dataset each came from
# (checked on 2026-12-04 in each upstream repository). Sources without a clear
# permissive licence are excluded.
SOURCES = {
    "ExpertQA": "MIT (chaitanyamalaviya/ExpertQA)",
    "Stanford-GenSearch": "MIT (nelson-liu/evaluating-verifiability-in-generative-search-engines)",
    "AttributedQA": "Apache-2.0 (google-research-datasets/Attributed-QA)",
    "HAGRID": "Apache-2.0 (project-miracl/hagrid)",
    "AttrScore-GenSearch": "MIT (OSU-NLP-Group/AttrScore)",
}
EXCLUDED = {
    "LFQA": "no licence in timchen0618/LFQA-verification",
    "BEGIN": "dialogue turns, with per-corpus licences (google/BEGIN-dataset)",
}


def _fetch(url: str, sha256: str, cache: Path) -> bytes:
    if cache.exists():
        data = cache.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise SystemExit(f"{url}: sha256 {got} != pinned {sha256}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(data)
    return data


def alce_items(raw: dict) -> tuple[list[dict], dict]:
    """One item per distinct (sentence, cited passage) pair with a human score."""
    seen: dict[tuple[str, str, str], dict] = {}
    conflicts: set[tuple[str, str, str]] = set()
    for dataset, runs in raw.items():
        for run in runs.values():
            for qid, out in run.items():
                for s in out.get("sentences", []):
                    for c in s.get("citations", []):
                        score = c.get("citation_precision_score")
                        if score is None:
                            continue
                        key = (s["text"], c.get("title", ""), c.get("text", ""))
                        if key in seen and seen[key]["human_score"] != score:
                            conflicts.add(key)
                        seen.setdefault(
                            key,
                            {
                                "source": f"ALCE-{dataset}",
                                "license": "MIT (princeton-nlp/ALCE)",
                                "qid": f"alce-{dataset}-{qid}",
                                "sentence": s["text"],
                                "title": c.get("title", ""),
                                "passage": c.get("text", ""),
                                "human_score": score,
                                "human_supported": score == 2,
                            },
                        )
    items = [v for k, v in seen.items() if k not in conflicts]
    return items, {"distinct_pairs": len(seen), "dropped_conflicting": len(conflicts)}


def attribution_bench_items(rows: list[dict]) -> tuple[list[dict], dict]:
    items, skipped = [], defaultdict(int)
    seen = set()
    for r in rows:
        src = r["src_dataset"]
        if src not in SOURCES:
            skipped[f"source {src}"] += 1
            continue
        refs = [x for x in r.get("references") or [] if x and x.strip()]
        passage = "\n\n".join(refs)
        if not refs:
            skipped["no evidence"] += 1
        elif len(passage) > MAX_PASSAGE:
            skipped["evidence longer than the judge window"] += 1
        elif len(r["claim"]) > MAX_CLAIM:
            skipped["claim longer than 600 characters"] += 1
        elif r["id"] in seen:
            skipped["duplicate id"] += 1
        else:
            seen.add(r["id"])
            items.append(
                {
                    "source": src,
                    "license": SOURCES[src],
                    "qid": r["id"],
                    "sentence": r["claim"],
                    "title": "",
                    "passage": passage,
                    "human_score": r["attribution_label"],
                    "human_supported": r["attribution_label"] == "attributable",
                }
            )
    return items, dict(skipped)


def export(path: Path, cache_dir: Path) -> dict:
    a = ALCE_HUMAN_EVAL
    alce_raw = _fetch(
        f"https://raw.githubusercontent.com/{a['repo']}/{a['revision']}/{a['file']}",
        a["sha256"],
        cache_dir / "alce_human_eval_citations.json",
    )
    alce, alce_info = alce_items(json.loads(alce_raw))
    b = ATTRIBUTION_BENCH
    rows = []
    for name, sha in sorted(b["files"].items()):
        url = f"https://huggingface.co/datasets/{b['repo']}/resolve/{b['revision']}/{name}"
        data = _fetch(url, sha, cache_dir / f"attributionbench_{name}")
        rows += [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    ab, ab_skipped = attribution_bench_items(rows)
    items = alce + ab
    for i, it in enumerate(items):
        it["id"] = f"v{i:05d}"
    frozen = {
        "about": "Public human attribution labels; none are ours. See bench/judge_validation.py.",
        "sources": {
            "ALCE": {k: a[k] for k in ("repo", "revision", "file", "sha256", "license")},
            "AttributionBench": {
                "repo": b["repo"],
                "revision": b["revision"],
                "files": b["files"],
                "license": b["license"],
                "sources_used": SOURCES,
                "sources_excluded": EXCLUDED,
            },
        },
        "selection": {
            "ALCE": alce_info,
            "AttributionBench_rows": len(rows),
            "AttributionBench_skipped": ab_skipped,
            "max_passage_chars": MAX_PASSAGE,
            "max_claim_chars": MAX_CLAIM,
        },
        "items": items,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(frozen, f, sort_keys=True)
    return frozen


def confusion(human: list[bool], judge: list[bool]) -> dict:
    """Judge verdicts against human labels: the judge's precision, recall
    (sensitivity), specificity and Cohen's kappa, with Wilson 95% intervals."""
    pairs = list(zip(human, judge, strict=True))
    tp = sum(h and j for h, j in pairs)
    fp = sum(j and not h for h, j in pairs)
    fn = sum(h and not j for h, j in pairs)
    tn = len(pairs) - tp - fp - fn
    n = len(pairs)

    def rate(k: int, m: int) -> dict:
        return {"value": k / m, "wilson95": list(wilson(k, m))} if m else {"value": None}

    po = (tp + tn) / n if n else math.nan
    ph, pj = (tp + fn) / n, (tp + fp) / n
    pe = ph * pj + (1 - ph) * (1 - pj)
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "human_supported_rate": ph,
        "judge_supported_rate": pj,
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, tp + fn),
        "specificity": rate(tn, tn + fp),
        "accuracy": po,
        "cohen_kappa": (po - pe) / (1 - pe) if pe < 1 else None,
    }


def run(items_path: Path, out: str, limit: int | None) -> None:
    with gzip.open(items_path, "rt") as f:
        frozen = json.load(f)
    items = frozen["items"][:limit] if limit else frozen["items"]
    llm = default_llm()
    t0 = time.perf_counter()
    for k, it in enumerate(items, 1):
        it["judge_supported"] = supports(
            llm, it["sentence"], Passage(it["id"], it["passage"], it.get("title", ""))
        )
        if k % 250 == 0:
            print(f"{k}/{len(items)} judged, {time.perf_counter() - t0:.0f} s", flush=True)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_source[it["source"]].append(it)
    groups = {"all": items, "ALCE": [i for i in items if i["source"].startswith("ALCE")]}
    groups["AttributionBench"] = [i for i in items if not i["source"].startswith("ALCE")]
    groups.update(by_source)
    payload = {
        "machine": machine(),
        "judge": llm.name,
        "judge_kind": "model",
        "labels": "public human labels (ALCE, AttributionBench); none are ours",
        "items_file": str(items_path),
        "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
        "sources": frozen["sources"],
        "selection": frozen["selection"],
        "seconds": time.perf_counter() - t0,
        "metrics": {
            g: confusion([i["human_supported"] for i in v], [i["judge_supported"] for i in v])
            for g, v in groups.items()
            if v
        },
        # ALCE with partial support counted as supported, for sensitivity.
        "metrics_alce_partial_as_supported": confusion(
            [i["human_score"] in (1, 2) for i in groups["ALCE"]],
            [i["judge_supported"] for i in groups["ALCE"]],
        )
        if groups["ALCE"]
        else None,
        "verdicts": [{"id": i["id"], "judge_supported": i["judge_supported"]} for i in items],
    }
    m = payload["metrics"]["all"]
    print(
        f"{llm.name}: {m['n']} items, precision {m['precision']['value']:.3f}, recall "
        f"{m['recall']['value']:.3f}, specificity {m['specificity']['value']:.3f}, "
        f"kappa {m['cohen_kappa']:.3f}"
    )
    print(f"wrote {save(out, payload)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", type=Path, help="write the frozen items (.json.gz) and exit")
    ap.add_argument("--cache", type=Path, default=Path("data/judge_validation"))
    ap.add_argument("--items", type=Path, default=Path("eval/judge_validation/items.json.gz"))
    ap.add_argument("--judge-model", help="SE_LLM_MODEL for the judge")
    ap.add_argument("--out", default="judge_validation")
    ap.add_argument("--limit", type=int, help="judge only the first N items (smoke test)")
    args = ap.parse_args()
    if args.export:
        frozen = export(args.export, args.cache)
        by = defaultdict(lambda: [0, 0])
        for it in frozen["items"]:
            by[it["source"]][0] += 1
            by[it["source"]][1] += it["human_supported"]
        for s, (n, pos) in sorted(by.items()):
            print(f"{s:22s} {n:5d} items, {pos / n:.0%} human-supported")
        print(f"wrote {args.export}: {len(frozen['items'])} items; {frozen['selection']}")
        return
    if args.judge_model:
        os.environ["SE_LLM_MODEL"] = args.judge_model
    run(args.items, args.out, args.limit)


if __name__ == "__main__":
    main()
