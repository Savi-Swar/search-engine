"""The decision rule of the 1,000-question unsupported-claim evaluation.

DESIGN.md 2.6 ("The 1,000-question unsupported-claim evaluation", fixed
before running) defines it; this module is that text as code, written before
any v2 answer exists. In brief:

- The unit is a final sentence of an answer. For one judge, ``f`` is the share
  of final sentences it flags (no cited passage supports the sentence).
- Each final sentence has, per cited passage, at most one constructed negative
  in each of three families (``retrieved``, ``neighbour``, ``random``). A
  sentence counts as rejected in a family only if the judge rejects all of its
  negatives there; a sentence with no negative in a family counts as not
  rejected (this can only raise the bound). ``sp`` is the rejection rate in the
  family where it is lowest, chosen anew in every bootstrap resample.
- If the judge rejects a really unsupported sentence at least as often as a
  constructed negative, the true unsupported rate is at most ``f / sp``.
- ``B`` is the larger of two 95% upper ends for ``f / sp``: the 97.5th
  percentile over a bootstrap of questions (a question's sentences and their
  negatives move together), and a Clopper-Pearson upper end for ``f`` with the
  design effect ``d = sum(m^2) / sum(m)`` over questions with ``m`` final
  sentences, divided by the bootstrap's 2.5th percentile of ``sp``.
- The target is shown only if ``B < 0.02`` for llama3.1 8B (condition 1),
  ``B < 0.02`` for the 7B judge (condition 2) and v2 answers at most 10 points
  fewer of the 850 in-corpus questions than v1 (condition 3).

Input, per judge: ``{question_id: [sentence, ...]}`` where a sentence is
``{"flagged": bool, "negatives": {family: [accepted, ...]}}`` with one
``accepted`` per constructed negative (True = the judge accepted it).
"""

from __future__ import annotations

import math
import random
import re

FAMILIES = ("retrieved", "neighbour", "random")
LIMIT = 0.02
RESAMPLES = 10_000
SEED = 20261212
ANSWERED_MARGIN = 0.10


# -- the Beta quantile, without scipy ------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            return h
    raise ArithmeticError(f"incomplete beta did not converge (a={a}, b={b}, x={x})")


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b) for a, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """The q quantile of Beta(a, b), by bisection on the cdf (to 1e-12)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2


def design_effect(per_question: list[int]) -> float:
    """d = sum(m^2) / sum(m) over questions with m > 0 final sentences."""
    ms = [m for m in per_question if m > 0]
    return sum(m * m for m in ms) / sum(ms)


def clopper_pearson_upper(x: int, n: int, d: float = 1.0, level: float = 0.95) -> float:
    """Upper end of the (1 - level) two-sided interval for x of n, effective size n / d:
    the (1 + level) / 2 quantile of Beta(x / d + 1, (n - x) / d)."""
    if n <= 0 or x >= n:
        return 1.0
    return beta_ppf((1 + level) / 2, x / d + 1, (n - x) / d)


# -- f, sp and B ---------------------------------------------------------------


def _rejected(sentence: dict, family: str) -> bool:
    verdicts = sentence["negatives"].get(family, [])
    return bool(verdicts) and not any(verdicts)


def _rates(questions: list[list[dict]]) -> dict:
    sentences = [s for q in questions for s in q]
    n = len(sentences)
    flagged = sum(s["flagged"] for s in sentences)
    sp = {f: sum(_rejected(s, f) for s in sentences) / n for f in FAMILIES}
    family = min(FAMILIES, key=lambda f: (sp[f], FAMILIES.index(f)))
    return {"n": n, "flagged": flagged, "f": flagged / n, "sp": sp, "family": family}


def _percentile(xs: list[float], p: float) -> float:
    """The value at rank int(len * p) of the sorted list (p in (0, 1)), clamped:
    the same convention as bench/judge_negatives.py's intervals."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(len(xs) * p) - (1 if p > 0.5 else 0)))]


def bound(
    by_question: dict[str, list[dict]],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    """f, sp, the two upper ends and B for one judge, by DESIGN.md 2.6."""
    qids = sorted(q for q, s in by_question.items() if s)
    groups = [by_question[q] for q in qids]
    if not groups:
        raise ValueError("no final sentences")
    point = _rates(groups)
    rng = random.Random(seed)
    ratios, sps = [], []
    for _ in range(resamples):
        r = _rates([groups[rng.randrange(len(groups))] for _ in groups])
        sp_low = r["sp"][r["family"]]
        ratios.append(r["f"] / sp_low if sp_low > 0 else math.inf)
        sps.append(sp_low)
    boot_upper = _percentile(ratios, 0.975)
    sp_lo = _percentile(sps, 0.025)
    d = design_effect([len(g) for g in groups])
    cp = clopper_pearson_upper(point["flagged"], point["n"], d)
    cp_upper = cp / sp_lo if sp_lo > 0 else math.inf
    sp_low = point["sp"][point["family"]]
    return {
        "questions": len(groups),
        "final_sentences": point["n"],
        "flagged": point["flagged"],
        "f": point["f"],
        "sp_per_family": point["sp"],
        "lowest_family": point["family"],
        "sp": sp_low,
        "ratio": point["f"] / sp_low if sp_low > 0 else math.inf,
        "bootstrap_upper": boot_upper,
        "sp_bootstrap_2_5": sp_lo,
        "sp_bootstrap95": [sp_lo, _percentile(sps, 0.975)],
        "design_effect": d,
        "clopper_pearson_f_upper": cp,
        "clopper_pearson_upper": cp_upper,
        "B": max(boot_upper, cp_upper),
        "resamples": resamples,
        "seed": seed,
    }


def decide(
    llama_b: float,
    qwen_b: float,
    v1_answered: float,
    v2_answered: float,
    *,
    qwen_flagged: int,
) -> dict:
    """The three conditions and what may be reported (DESIGN.md 2.6, 'What is
    reported in each case'). Shares are of the 850 in-corpus questions.

    Condition 2 is the 7B judge's B below the limit, and the plan adds: "If the
    7B judge flags any v2 sentence, the cause is found and written up before any
    result is quoted." So any 7B flag (``qwen_flagged`` > 0) stops the decision,
    whatever its B."""
    c1 = llama_b < LIMIT
    c2 = qwen_b < LIMIT and qwen_flagged == 0
    # Inclusive: 'at most 10 points below'. Shares are counts over 850, so allow float rounding.
    c3 = v1_answered - v2_answered <= ANSWERED_MARGIN + 1e-9
    if not c2:
        decision = "no result quoted: the 7B judge flags v2 sentences; find the cause first"
    elif not c1:
        decision = "not shown"
    elif not c3:
        decision = "not met: reached by refusing"
    else:
        decision = "shown"
    return {
        "condition_1_llama_B_below_limit": c1,
        "condition_2_qwen_B_below_limit": c2,
        "condition_3_answers_enough": c3,
        "qwen_flagged": qwen_flagged,
        "limit": LIMIT,
        "answered_margin": ANSWERED_MARGIN,
        "decision": decision,
    }


# -- the ablation's bound -------------------------------------------------------
# Written after session 3's verdicts were committed and before any of them was
# scored (DESIGN.md addendum "after session 2": the ablation is reported "per
# judge: the answered share, the flag rate, and the bound B with that judge's
# rejection rate from v2's negatives"). bound() above is unchanged.


def _summaries(groups: list[list[dict]]) -> list[tuple[int, int, tuple[int, ...]]]:
    """Per question: (sentences, flagged, rejected per family)."""
    return [
        (
            len(g),
            sum(s["flagged"] for s in g),
            tuple(sum(_rejected(s, f) for s in g) for f in FAMILIES),
        )
        for g in groups
    ]


def bound_with_sp(
    f_by_question: dict[str, list[dict]],
    sp_by_question: dict[str, list[dict]],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    """B as bound() computes it, but f from one set of sentences (an arm with no
    negatives of its own) and sp from another (the judge's verdicts on v2's
    negatives). Each resample draws the f questions and then the sp questions,
    independently, from one generator with the fixed seed; the Clopper-Pearson
    end uses the f questions' design effect."""
    fg = _summaries([g for _, g in sorted(f_by_question.items()) if g])
    sg = _summaries([g for _, g in sorted(sp_by_question.items()) if g])
    if not fg or not sg:
        raise ValueError("no final sentences")

    def f_of(rows):
        return sum(r[1] for r in rows) / sum(r[0] for r in rows)

    def sp_of(rows):
        n = sum(r[0] for r in rows)
        sp = [sum(r[2][i] for r in rows) / n for i in range(len(FAMILIES))]
        i = min(range(len(FAMILIES)), key=lambda j: (sp[j], j))
        return sp[i], FAMILIES[i], dict(zip(FAMILIES, sp, strict=True))

    f = f_of(fg)
    sp, family, per_family = sp_of(sg)
    rng = random.Random(seed)
    ratios, sps = [], []
    for _ in range(resamples):
        rf = [fg[rng.randrange(len(fg))] for _ in fg]
        rs = [sg[rng.randrange(len(sg))] for _ in sg]
        s, _, _ = sp_of(rs)
        ratios.append(f_of(rf) / s if s > 0 else math.inf)
        sps.append(s)
    boot_upper = _percentile(ratios, 0.975)
    sp_lo = _percentile(sps, 0.025)
    n = sum(r[0] for r in fg)
    flagged = sum(r[1] for r in fg)
    d = design_effect([r[0] for r in fg])
    cp = clopper_pearson_upper(flagged, n, d)
    cp_upper = cp / sp_lo if sp_lo > 0 else math.inf
    return {
        "questions": len(fg),
        "final_sentences": n,
        "flagged": flagged,
        "f": f,
        "sp_from_questions": len(sg),
        "sp_per_family": per_family,
        "lowest_family": family,
        "sp": sp,
        "ratio": f / sp if sp > 0 else math.inf,
        "bootstrap_upper": boot_upper,
        "sp_bootstrap_2_5": sp_lo,
        "design_effect": d,
        "clopper_pearson_f_upper": cp,
        "clopper_pearson_upper": cp_upper,
        "B": max(boot_upper, cp_upper),
        "resamples": resamples,
        "seed": seed,
    }


# -- the outcome ----------------------------------------------------------------
# Session 3's verdicts in, results/answer_v2_1000_outcome.json out. Definitions
# the plan leaves open are in DESIGN.md's addendum "before scoring"; each is
# named where it is used.

IN_CORPUS = ("single", "single_new", "multihop")
SINGLE_HOP = ("single", "single_new")
LABEL_RE = re.compile(r"\babstract\s+[ab]\b", re.IGNORECASE)  # DESIGN addendum after session 1


def sets_of(answers: dict[str, dict]) -> dict[str, list[dict]]:
    """Set name -> records, over the answer files of one layer or arm."""
    out: dict[str, list[dict]] = {}
    for payload in answers.values():
        for kind, records in payload["answers"].items():
            if kind in out:
                raise ValueError(f"set {kind} is in two answer files")
            out[kind] = records
    return out


def sentence_flags(judged: dict, answers: dict[str, dict]) -> dict[tuple[str, str], list[bool]]:
    """(set, question id) -> one flag per final sentence, every set included. A
    sentence is flagged when the judge supports none of its cited passages (the
    same rule as answer_v2_judge.bound_input)."""
    support: dict[tuple, list[bool]] = {}
    for p in judged["pairs"]:
        support.setdefault((p["file"], p["set"], p["id"], p["sentence"]), []).append(p["supported"])
    out: dict[tuple[str, str], list[bool]] = {}
    for name, payload in answers.items():
        for kind, records in payload["answers"].items():
            for r in records:
                flags = []
                for i, s in enumerate(r["sentences"]):
                    got = support.get((name, kind, r["id"], i), [])
                    if len(got) != len(s["citations"]):
                        raise ValueError(f"{name} {kind}/{r['id']}#{i}: {len(got)} verdicts")
                    flags.append(not any(got))
                out[(kind, r["id"])] = flags
    return out


def share(num: int, den: int) -> float | None:
    return num / den if den else None


def abstained(r: dict) -> bool:
    """DESIGN.md 2.6, "Unit and metric": a question counts as abstained "when the
    layer refuses or no final sentence is left", so a v1 record that kept no
    sentence is abstained whatever its flag says."""
    return bool(r["abstained"]) or not r["sentences"]


def answered(records: list[dict]) -> dict:
    n = len(records)
    a = sum(not abstained(r) for r in records)
    return {
        "questions": n,
        "answered": a,
        "answered_share": share(a, n),
        "abstained_share": share(n - a, n),
    }


def flag_rate(flags: dict[tuple[str, str], list[bool]], keys) -> dict:
    fs = [f for k in keys for f in flags.get(k, [])]
    return {"final_sentences": len(fs), "flagged": sum(fs), "f": share(sum(fs), len(fs))}


def both_sources(rows: list[dict], records: list[dict]) -> dict:
    """answer_eval_v2.evaluate's definitions: over all records, abstentions
    count as neither retrieved nor cited."""
    if [x["id"] for x in rows] != [r["id"] for r in records]:
        raise ValueError("multi-hop records are not in the questions' order")
    ret = cit = 0
    for row, r in zip(rows, records, strict=True):
        src = set(row["source_docs"])
        ret += src <= set(r["retrieved"])
        cit += src <= {c for s in r["sentences"] for c in s["citations"]}
    return {
        "both_sources_retrieved": share(ret, len(records)),
        "both_sources_cited": share(cit, len(records)),
    }


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("kappa needs two equal, non-empty lists")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def pair_keys(judged: dict) -> list[tuple]:
    return [(p["file"], p["set"], p["id"], p["sentence"], p["doc_id"]) for p in judged["pairs"]]


def _within(x: float | None, band: list[float]) -> bool:
    return x is not None and band[0] <= x <= band[1]


def score_claims(prediction: dict, o: dict) -> list[dict]:
    """Each of the prediction's claims, held or missed by its held_if, from the
    outcome dict ``o``. Bands are inclusive."""
    llama = o["headline"]["llama"]
    d = o["decision"]
    mh, sh = o["v2_by_hop"]["multihop"], o["v2_by_hop"]["single_hop"]
    obs: dict[str, tuple] = {
        "decision": (
            d["decision"],
            d["decision"] == "not shown"
            and d["condition_2_qwen_B_below_limit"]
            and d["condition_3_answers_enough"],
        ),
        "llama_flag_v2": (llama["f"], None),
        "llama_sp": ({"sp": llama["sp"], "lowest_family": llama["lowest_family"]}, None),
        "llama_B": (llama["B"], None),
        "qwen_flag_v2": (d["qwen_flagged"], d["qwen_flagged"] == 0),
        "answered": (
            {
                "v1": o["answered_in_corpus"]["v1"]["answered_share"],
                "v2": o["answered_in_corpus"]["v2"]["answered_share"],
                "condition_3": d["condition_3_answers_enough"],
            },
            None,
        ),
        "multihop_harder": (
            {
                "flag_multihop": mh["llama"]["f"],
                "flag_single_hop": sh["llama"]["f"],
                "abstained_multihop": mh["abstained_share"],
                "abstained_single_hop": sh["abstained_share"],
            },
            None,
        ),
        "multihop_both_cited": (
            {
                "v1": o["multihop"]["v1"]["both_sources_cited"],
                "v2": o["multihop"]["v2"]["both_sources_cited"],
            },
            None,
        ),
        "ooc_refusal": (
            {
                "v1": o["out_of_corpus"]["v1"]["abstained_share"],
                "v2": o["out_of_corpus"]["v2"]["abstained_share"],
            },
            None,
        ),
        "v1_rates": (o["v1_in_corpus"], None),
        "llama_precision_v2": (o["citation_precision_v2_in_corpus"]["llama"], None),
        "fit_gap": (o["fit_gap"]["llama_f_new_minus_existing"], None),
    }
    out = []
    for c in prediction["claims"]:
        cid, band = c["id"], c["held_if"]
        observed, held = obs[cid]
        if held is None:
            if cid == "llama_sp":
                held = _within(observed["sp"], band) and observed["lowest_family"] == "retrieved"
            elif cid == "answered":
                held = (
                    _within(observed["v1"], band["v1"])
                    and _within(observed["v2"], band["v2"])
                    and observed["condition_3"] is band["condition_3"]
                )
            elif cid == "multihop_harder":
                f_m, f_s = observed["flag_multihop"], observed["flag_single_hop"]
                held = (
                    f_m is not None
                    and f_s is not None
                    and f_m > f_s
                    and observed["abstained_multihop"] > observed["abstained_single_hop"]
                )
            elif cid == "multihop_both_cited":
                held = observed["v2"] > observed["v1"]
            elif cid == "ooc_refusal":
                held = (
                    _within(observed["v1"], band["v1"])
                    and _within(observed["v2"], band["v2"])
                    and observed["v2"] > observed["v1"]
                )
            elif cid == "v1_rates":
                held = all(_within(observed[k], band[k]) for k in ("llama", "qwen7b", "kappa"))
            else:
                held = _within(observed, band)
        out.append(
            {"id": cid, "predicted": c["predicted"], "observed": observed, "held": bool(held)}
        )
    if [c["id"] for c in out] != list(obs):
        raise ValueError("the prediction's claims are not the twelve this scorer knows")
    return out


SAME_CALL = (
    "by code reading, not a re-query: answer_v2.verify and answer_v2_judge both call "
    "answer.supports (one prompt) on Passage(doc, texts[doc], titles[doc]) from "
    "load_corpus(100,000)"
)


def condition_2_cause(v2: dict[str, dict], qwen: dict, flagged: list[dict]) -> dict:
    """The cause check the plan asks for when the 7B judge flags v2 sentences
    (DESIGN.md addendum after session 3). answer_v2.verify keeps only citations
    the verifier accepted, so a flagged sentence that kept a citation, from a
    verifier that is the judge's model at the judge's digest, is a disagreement
    between two calls of the same model on the same pair: the target is not met."""
    verifiers = {p.get("verifier") for p in v2.values()}
    digests = {p.get("digests", {}).get(p.get("verifier")) for p in v2.values()}
    judge = qwen.get("judge")
    judge_digest = qwen.get("digests", {}).get(judge)
    # A missing record never confirms: every name and digest must be present and equal.
    same_model = (
        judge is not None
        and judge_digest is not None
        and verifiers == {judge}
        and digests == {judge_digest}
    )
    recs = {(k, r["id"]): r for k, rs in sets_of(v2).items() for r in rs}
    kept = all(recs[(f["set"], f["id"])]["sentences"][f["sentence"]]["citations"] for f in flagged)
    confirmed = bool(flagged) and same_model and kept
    return {
        "flagged": len(flagged),
        "verifier": sorted(map(str, verifiers)),
        "judge": judge,
        "same_model_and_digest": same_model,
        "every_flagged_sentence_kept_a_citation": kept,
        "same_prompt_and_passage_text": SAME_CALL,
        "same_model_disagreement": confirmed,
    }


def outcome(
    v1: dict[str, dict],
    v2: dict[str, dict],
    noplan: dict[str, dict],
    judged: dict[str, dict],
    multihop_rows: list[dict],
    drafts_equal: dict,
    resamples: int = RESAMPLES,
) -> dict:
    """Everything the plan reports, per judge. ``judged`` is {"llama": ..., "qwen": ...};
    v1, v2 and noplan are each {answer file name: payload}."""
    from search_engine.bench.answer_v2_judge import bound_input

    keys = [pair_keys(j) for j in judged.values()]
    if any(k != keys[0] for k in keys):
        raise ValueError("the judges' pair lists differ")
    files = {"v1": v1, "v2": v2, "v2_planner_off": noplan}
    sets = {layer: sets_of(f) for layer, f in files.items()}
    # One flag map per judge and layer: question ids repeat across layers, never within one.
    flags = {
        j: {layer: sentence_flags(d, f) for layer, f in files.items()} for j, d in judged.items()
    }

    def keys_of(layer: str, kinds) -> list[tuple[str, str]]:
        return [(k, r["id"]) for k in kinds for r in sets[layer][k]]

    def rate(j: str, layer: str, kinds) -> dict:
        return flag_rate(flags[j][layer], keys_of(layer, kinds))

    o: dict = {}
    # The headline: v2's pooled in-corpus final sentences, each judge's own f, sp and B.
    o["headline"] = {j: bound(bound_input(d, v2), resamples=resamples) for j, d in judged.items()}
    o["answered_in_corpus"] = {
        layer: answered([r for k in IN_CORPUS for r in sets[layer][k]]) for layer in ("v1", "v2")
    }
    # Condition 2 counts a 7B flag on any v2 final sentence, out-of-corpus included.
    flagged_list = [
        {"set": k[0], "id": k[1], "sentence": i}
        for k, fs in sorted(flags["qwen"]["v2"].items())
        for i, f in enumerate(fs)
        if f
    ]
    o["decision"] = decide(
        o["headline"]["llama"]["B"],
        o["headline"]["qwen"]["B"],
        o["answered_in_corpus"]["v1"]["answered_share"],
        o["answered_in_corpus"]["v2"]["answered_share"],
        qwen_flagged=len(flagged_list),
    )
    o["qwen_flagged_v2_sentences"] = flagged_list
    o["condition_2_cause"] = condition_2_cause(v2, judged["qwen"], flagged_list)
    # What is reported: decide()'s verdict, or, when condition 2 fails on 7B flags
    # whose cause is a same-model disagreement, the plan's "the target is not met".
    o["reported"] = (
        "not met: the 7B model disagrees with itself on v2 pairs it accepted (condition 2)"
        if o["condition_2_cause"]["same_model_disagreement"]
        else o["decision"]["decision"]
    )
    # v1: each judge's flag rate on its in-corpus final sentences, and kappa on its pairs.
    v1_idx = [
        i
        for i, p in enumerate(judged["llama"]["pairs"])
        if p["file"] in v1 and p["set"] in IN_CORPUS
    ]
    o["v1_in_corpus"] = {
        "llama": rate("llama", "v1", IN_CORPUS)["f"],
        "qwen7b": rate("qwen", "v1", IN_CORPUS)["f"],
        "kappa": cohen_kappa(
            [judged["llama"]["pairs"][i]["supported"] for i in v1_idx],
            [judged["qwen"]["pairs"][i]["supported"] for i in v1_idx],
        ),
        "pairs": len(v1_idx),
        "detail": {j: rate(j, "v1", IN_CORPUS) for j in judged},
    }
    # Citation precision on v2's cited pairs: in-corpus is the claim; out-of-corpus apart.
    for name, sel in (("in_corpus", IN_CORPUS), ("out_of_corpus", ("out_of_corpus",))):
        o[f"citation_precision_v2_{name}"] = {}
        for j, d in judged.items():
            ps = [p["supported"] for p in d["pairs"] if p["file"] in v2 and p["set"] in sel]
            o[f"citation_precision_v2_{name}"][j] = share(sum(ps), len(ps))
    o["v2_by_hop"] = {
        name: {
            **answered([r for k in kinds for r in sets["v2"][k]]),
            **{j: rate(j, "v2", kinds) for j in judged},
        }
        for name, kinds in (("single_hop", SINGLE_HOP), ("multihop", ("multihop",)))
    }
    o["multihop"] = {
        layer: {
            **answered(sets[layer]["multihop"]),
            **both_sources(multihop_rows, sets[layer]["multihop"]),
            **{j: rate(j, layer, ("multihop",)) for j in judged},
        }
        for layer in ("v1", "v2")
    }
    o["out_of_corpus"] = {layer: answered(sets[layer]["out_of_corpus"]) for layer in ("v1", "v2")}
    new, old = rate("llama", "v2", ("single_new",)), rate("llama", "v2", ("single",))
    o["fit_gap"] = {
        "llama_f_new": new["f"],
        "llama_f_existing": old["f"],
        "llama_f_new_minus_existing": (
            new["f"] - old["f"] if new["f"] is not None and old["f"] is not None else None
        ),
        "caveat": "the 200 come from qwen2.5 3B, the 400 from the 7B model (DESIGN.md 2.6)",
    }
    # Secondary, labelled as such: the multi-hop split by the labels regex. Decides nothing.
    match = {r["id"] for r in multihop_rows if LABEL_RE.search(r["question"])}
    split: dict = {}
    for part, keep in (("names_labels", True), ("no_labels", False)):
        rows = [r for r in multihop_rows if (r["id"] in match) is keep]
        ids = [r["id"] for r in rows]
        split[part] = {"questions": len(rows)}
        for layer in ("v1", "v2"):
            recs = [r for r in sets[layer]["multihop"] if r["id"] in set(ids)]
            split[part][layer] = {
                **answered(recs),
                **both_sources(rows, recs),
                **{j: flag_rate(flags[j][layer], [("multihop", i) for i in ids]) for j in judged},
            }
    o["secondary_multihop_label_split"] = split
    # The planner-off ablation, its own table: the existing 200 only; for the two v2 arms,
    # B takes f from the arm and sp from the judge's verdicts on v2's negatives.
    abl: dict = {"drafts_equal_to_v1": drafts_equal, "arms": {}}
    for arm in ("v1", "v2", "v2_planner_off"):
        row: dict = answered(sets[arm]["single"])
        for j, d in judged.items():
            row[j] = rate(j, arm, ("single",))
            if arm != "v1":
                f_in = {
                    k: v for k, v in bound_input(d, files[arm]).items() if k.startswith("single/")
                }
                b = bound_with_sp(f_in, bound_input(d, v2), resamples)
                row[j] = {**row[j], "B_with_v2_sp": b["B"], "sp_lowest_family": b["lowest_family"]}
        abl["arms"][arm] = row
    o["ablation_planner_off"] = abl
    return o


V1_FILES = ("answer_v2_1000_v1",)
V2_FILES = ("answer_v2_1000_v2_single", "answer_v2_1000_v2_rest")
NOPLAN_FILES = ("answer_v2_1000_v2_noplan_single",)
JUDGE_FILES = {"llama": "answer_v2_1000_judged_llama8b", "qwen": "answer_v2_1000_judged_qwen7b"}
JUDGE_MODELS = {"llama": "llama3.1:8b", "qwen": "qwen2.5:7b-instruct"}


def build_payload(resamples: int = RESAMPLES) -> dict:
    """The outcome file's content (without generated_at), from the committed files."""
    import hashlib
    import json

    from search_engine.bench.util import RESULTS_DIR

    read: dict[str, str] = {}

    def load(path) -> dict:
        raw = path.read_bytes()
        read[str(path.relative_to(RESULTS_DIR.parent))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def results(names) -> dict[str, dict]:
        return {n: load(RESULTS_DIR / f"{n}.json") for n in names}

    v1, v2, noplan = results(V1_FILES), results(V2_FILES), results(NOPLAN_FILES)
    judged = {j: load(RESULTS_DIR / f"{n}.json") for j, n in JUDGE_FILES.items()}
    for j, d in judged.items():
        if JUDGE_MODELS[j] not in d["judge"]:
            raise SystemExit(f"{JUDGE_FILES[j]} was judged by {d['judge']}")
        for name, sha in d["answers_files"].items():
            if read.get(f"results/{name}.json") != sha:
                raise SystemExit(f"{JUDGE_FILES[j]} judged other bytes of {name}")
    mh_path = RESULTS_DIR.parent / "eval" / "answers" / "questions_multihop.jsonl"
    raw = mh_path.read_bytes()
    read[str(mh_path.relative_to(RESULTS_DIR.parent))] = hashlib.sha256(raw).hexdigest()
    multihop_rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    drafts = load(RESULTS_DIR / "answer_v2_1000_v2_noplan_drafts.json")
    prediction = load(RESULTS_DIR / "answer_v2_1000_prediction.json")

    o = outcome(
        v1,
        v2,
        noplan,
        judged,
        multihop_rows,
        {"equal": drafts["equal"], "questions": drafts["questions"]},
        resamples,
    )
    claims = score_claims(prediction, o)
    return {
        "what": "answer layer v2's 1,000-question evaluation, scored (DESIGN.md 2.6)",
        "inputs_sha256": read,
        "judges": {j: judged[j]["judge"] for j in judged},
        "resamples": resamples,
        "seed": SEED,
        **o,
        "claims": claims,
        "claims_held": sum(c["held"] for c in claims),
    }


def main() -> None:
    """Score the committed session 3 verdicts:

    uv run python -m search_engine.bench.answer_v2_bound --out answer_v2_1000_outcome
    """
    import argparse

    from search_engine.bench.util import save

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="answer_v2_1000_outcome")
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    payload = build_payload(args.resamples)
    path = save(args.out, payload)
    d = payload["decision"]
    print(f"wrote {path}")
    print(f"decision: {d['decision']} (qwen flags on v2: {d['qwen_flagged']})")
    print(f"reported: {payload['reported']}")
    for j, h in payload["headline"].items():
        print(
            f"{j}: f {h['flagged']}/{h['final_sentences']} = {h['f']:.4f}, "
            f"sp {h['sp']:.3f} ({h['lowest_family']}), B {h['B']:.4f}"
        )
    print(f"claims held: {payload['claims_held']} of {len(payload['claims'])}")


if __name__ == "__main__":
    main()
