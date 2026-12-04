import random

from search_engine import InvertedIndex
from search_engine.bench.wand_profile import bucket_of, grid, summarize


def _index(n=1500, seed=3):
    rng = random.Random(seed)
    ix = InvertedIndex()
    for d in range(n):
        words = [f"w{int(rng.random() ** 3 * 200)}x" for _ in range(3 + rng.randrange(40))]
        ix.add(f"d{d}", " ".join(words))
    ix.build()
    return ix, rng


def test_grid_and_buckets():
    g = grid()
    assert g[:3] == [(None, 10), (None, 100), (None, 1000)]
    assert (128, 100) in g and (32, 1000) in g and (32, 100) not in g
    assert [bucket_of(t) for t in (1, 2, 3, 8, 9, 16, 17, 400)] == [
        "1-2", "1-2", "3-4", "5-8", "9-16", "9-16", "17+", "17+",
    ]  # fmt: skip


def test_profile_batch_is_exact_and_counts_work():
    ix, rng = _index()

    def query():
        return " ".join(f"w{rng.randrange(60)}x" for _ in range(1 + rng.randrange(6)))

    qs = [query() for _ in range(30)]
    assert ix.maxscore and not ix.block_max  # MaxScore is the default evaluator
    ms = ix.profile_batch(qs, k=10)
    ix.maxscore = False  # exhaustive
    ex = ix.profile_batch(qs, k=10)
    assert [r[0] for r in ms] == [r[0] for r in ex]
    ix.block_max = True
    for size in (1, 16, 128, 4096):
        ix.block_size = size
        bm = ix.profile_batch(qs, k=10)
        assert [r[0] for r in bm] == [r[0] for r in ex]  # same docs, same score bits
    assert ix.block_size == 4096
    w = ex[0][2]
    assert w["postings_scored"] == w["postings_total"] and w["seeks"] == 0
    assert all(r[1] > 0 for r in ex)
    # summarize: exhaustive vs block-max at one k, two rounds
    runs = {
        (None, 10): {"ns": [[r[1] for r in ex]] * 2, "work": [r[2] for r in ex]},
        (128, 10): {"ns": [[r[1] for r in bm]] * 2, "work": [r[2] for r in bm], "mismatches": 0},
    }
    rows = {r["config"]: r for r in summarize(runs, 2)}
    assert rows["exhaustive k=10"]["scored_fraction"] == 1.0
    b = rows["block-max b=128 k=10"]
    assert 0 < b["scored_fraction"] <= 1.0
    assert sum(v["queries"] for v in b["by_query_terms"].values()) == len(qs)
