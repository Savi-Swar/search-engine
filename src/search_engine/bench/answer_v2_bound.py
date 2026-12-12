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
