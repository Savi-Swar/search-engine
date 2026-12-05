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

Closer sources (``export_closer``). The pairs above come from other answer
systems with web and Wikipedia evidence, and the 7B judge's error rates there
do not carry over to our arXiv pairs (bench/corrected_precision.py). Two
sources closer to ours, fixed before any of them was judged:

* SciFact (Wadden et al., 2020, CC BY-NC 2.0): expert-written scientific
  claims against paper abstracts (title plus abstract as the passage), from the
  train and dev splits (test labels are hidden). SUPPORT counts as supported;
  CONTRADICT and no-information pairs (the cited abstract has no rationale) as
  not supported. Its text is never committed: the kernel downloads it.
* ExpertQA (Malaviya et al., 2024, MIT), the full round-2 file: each claim an
  expert judged against exactly one cited evidence passage. "Complete" counts
  as supported; "Partial", "Incomplete" and "Missing" as not; "N/A" and
  unlabelled claims are dropped. Citation markers like "[4]" are removed from
  the claim and the "[4] <url>" header from the evidence; claims whose
  evidence is only a URL (Bing Chat and GPT-4 answers) are dropped, since the
  judge would see no text. ``SCIENCE_FIELDS``
  is the subset by the question's field that is closest to arXiv CS.

The same 1,500 / 600 character windows apply, so the judge sees all of each
passage. Decision rule, fixed with this code: for each of SciFact, ExpertQA
and ExpertQA science, the 7B judge's correction is reported only where the
judge's accept rate on our pairs lies inside [1 - specificity, recall]
measured on that source; otherwise it is "not identifiable" again. No other
sources are tried after these.

    uv run python -m search_engine.bench.judge_validation \\
        --export-closer data/judge_validation/items_closer.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from search_engine.answer import Passage, default_llm, supports
from search_engine.bench.answer_stats import wilson
from search_engine.bench.util import machine, save
from search_engine.pins import ALCE_HUMAN_EVAL, ATTRIBUTION_BENCH, EXPERTQA, SCIFACT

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


# ExpertQA question fields closest to arXiv CS (natural sciences, mathematics,
# engineering), fixed before judging.
SCIENCE_FIELDS = (
    "Engineering and Technology",
    "Physics and Astronomy",
    "Mathematics",
    "Chemistry",
    "Biology",
    "Environmental Science",
    "Climate Science",
)
EXPERTQA_LABELS = {"Complete": True, "Partial": False, "Incomplete": False, "Missing": False}
_MARKER = re.compile(r"\s*\[\d+\]")
_EVIDENCE_HEADER = re.compile(r"^\[\d+\]\s+https?://\S*")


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


def scifact_items(claims: list[dict], corpus: dict[int, dict]) -> tuple[list[dict], dict]:
    """One item per (claim, cited abstract) pair with an expert label."""
    items, skipped = [], defaultdict(int)
    for c in claims:
        for doc in c["cited_doc_ids"]:
            ev = c["evidence"].get(str(doc))
            labels = {e["label"] for e in ev} if ev else {"NOINFO"}
            if len(labels) > 1:
                skipped["conflicting rationale labels"] += 1
                continue
            label = labels.pop()
            d = corpus[doc]
            passage = " ".join(s.strip() for s in d["abstract"])
            if len(passage) > MAX_PASSAGE:
                skipped["abstract longer than the judge window"] += 1
            elif len(c["claim"]) > MAX_CLAIM:
                skipped["claim longer than 600 characters"] += 1
            else:
                items.append(
                    {
                        "source": "SciFact",
                        "license": SCIFACT["license"],
                        "qid": f"scifact-{c['split']}-{c['id']}-{doc}",
                        "sentence": c["claim"],
                        "title": d["title"],
                        "passage": passage,
                        "human_score": label,
                        "human_supported": label == "SUPPORT",
                    }
                )
    return items, dict(skipped)


def expertqa_items(rows: list[dict]) -> tuple[list[dict], dict]:
    """One item per (claim, single cited evidence) pair with an expert label."""
    seen: dict[tuple[str, str], dict] = {}
    conflicts: set[tuple[str, str]] = set()
    skipped: dict[str, int] = defaultdict(int)
    for qi, r in enumerate(rows):
        field = r["metadata"].get("field", "")
        for system, a in sorted(r["answers"].items()):
            for ci, c in enumerate(a.get("claims") or []):
                label = c.get("support")
                evidence = [e for e in c.get("evidence") or [] if e and e.strip()]
                if label not in EXPERTQA_LABELS:
                    skipped[f"label {label}"] += 1
                    continue
                if len(evidence) != 1:
                    skipped["not exactly one cited evidence"] += 1
                    continue
                passage = _EVIDENCE_HEADER.sub("", evidence[0].strip(), count=1).strip()
                claim = _MARKER.sub("", c["claim_string"]).strip()
                if not passage:
                    skipped["empty evidence"] += 1
                elif len(passage) > MAX_PASSAGE:
                    skipped["evidence longer than the judge window"] += 1
                elif len(claim) > MAX_CLAIM:
                    skipped["claim longer than 600 characters"] += 1
                else:
                    key = (claim, passage)
                    item = {
                        "source": "ExpertQA-full",
                        "license": EXPERTQA["license"],
                        "qid": f"expertqa-{qi}-{system}-{ci}",
                        "field": field,
                        "system": system,
                        "science": field in SCIENCE_FIELDS,
                        "sentence": claim,
                        "title": "",
                        "passage": passage,
                        "human_score": label,
                        "human_supported": EXPERTQA_LABELS[label],
                    }
                    if key in seen:
                        skipped["duplicate pairs collapsed"] += 1
                        if seen[key]["human_supported"] != item["human_supported"]:
                            conflicts.add(key)
                    seen.setdefault(key, item)
    items = [v for k, v in seen.items() if k not in conflicts]
    skipped["conflicting duplicate pairs dropped"] = len(conflicts)
    return items, {k: v for k, v in skipped.items() if v}


def export_closer(path: Path, cache_dir: Path) -> dict:
    """Freeze the SciFact and full ExpertQA items (never committed: SciFact is
    CC BY-NC; the kernel builds this file from the pinned downloads)."""
    raw = _fetch(SCIFACT["url"], SCIFACT["sha256"], cache_dir / "scifact_data.tar.gz")
    files: dict[str, list[dict]] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for name in ("corpus", "claims_train", "claims_dev"):
            member = tar.extractfile(f"data/{name}.jsonl")
            assert member is not None
            files[name] = [json.loads(x) for x in member.read().decode().splitlines() if x]
    corpus = {d["doc_id"]: d for d in files["corpus"]}
    claims = [dict(c, split=s) for s in ("train", "dev") for c in files[f"claims_{s}"]]
    sf, sf_skipped = scifact_items(claims, corpus)
    e = EXPERTQA
    data = _fetch(
        f"https://raw.githubusercontent.com/{e['repo']}/{e['revision']}/{e['file']}",
        e["sha256"],
        cache_dir / "expertqa_r2_compiled_anon.jsonl",
    )
    rows = [json.loads(x) for x in data.decode().splitlines() if x.strip()]
    eq, eq_skipped = expertqa_items(rows)
    items = sf + eq
    for i, it in enumerate(items):
        it["id"] = f"c{i:05d}"
    frozen = {
        "about": "Public expert labels from SciFact and ExpertQA; none are ours. "
        "See bench/judge_validation.py.",
        "sources": {"SciFact": SCIFACT, "ExpertQA": e, "science_fields": list(SCIENCE_FIELDS)},
        "selection": {
            "SciFact_claims": len(claims),
            "SciFact_skipped": sf_skipped,
            "ExpertQA_questions": len(rows),
            "ExpertQA_skipped": eq_skipped,
            "max_passage_chars": MAX_PASSAGE,
            "max_claim_chars": MAX_CLAIM,
        },
        "items": items,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(frozen, f, sort_keys=True)
    return frozen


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
    alce = [i for i in items if i["source"].startswith("ALCE")]
    ab = [i for i in items if i["source"] in SOURCES]
    groups = {"all": items, "ALCE": alce, "AttributionBench": ab}
    groups.update(by_source)
    groups["ExpertQA-science"] = [i for i in items if i.get("science")]
    payload = {
        "machine": machine(),
        "judge": llm.name,
        "judge_kind": "model",
        "labels": frozen.get("about", "public human labels; none are ours"),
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
        # ExpertQA with partial support counted as supported, for sensitivity.
        "metrics_expertqa_partial_as_supported": confusion(
            [i["human_score"] in ("Complete", "Partial") for i in groups["ExpertQA-full"]],
            [i["judge_supported"] for i in groups["ExpertQA-full"]],
        )
        if groups.get("ExpertQA-full")
        else None,
        "verdicts": [
            {
                "id": i["id"],
                "source": i["source"],
                "science": bool(i.get("science")),
                "human_supported": i["human_supported"],
                "judge_supported": i["judge_supported"],
            }
            for i in items
        ],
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
    ap.add_argument("--export-closer", type=Path, help="write the SciFact + ExpertQA items")
    ap.add_argument("--cache", type=Path, default=Path("data/judge_validation"))
    ap.add_argument("--items", type=Path, default=Path("eval/judge_validation/items.json.gz"))
    ap.add_argument("--judge-model", help="SE_LLM_MODEL for the judge")
    ap.add_argument("--out", default="judge_validation")
    ap.add_argument("--limit", type=int, help="judge only the first N items (smoke test)")
    args = ap.parse_args()
    if args.export or args.export_closer:
        if args.export:
            frozen = export(args.export, args.cache)
        else:
            frozen = export_closer(args.export_closer, args.cache)
        by = defaultdict(lambda: [0, 0])
        for it in frozen["items"]:
            by[it["source"]][0] += 1
            by[it["source"]][1] += it["human_supported"]
        for s, (n, pos) in sorted(by.items()):
            print(f"{s:22s} {n:5d} items, {pos / n:.0%} human-supported")
        dest = args.export or args.export_closer
        print(f"wrote {dest}: {len(frozen['items'])} items; {frozen['selection']}")
        return
    if args.judge_model:
        os.environ["SE_LLM_MODEL"] = args.judge_model
    run(args.items, args.out, args.limit)


if __name__ == "__main__":
    main()
