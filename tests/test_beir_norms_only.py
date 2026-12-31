"""``beir_bm25 --lucene-norms-only`` swaps in the norm columns and nothing else."""

import pytest

from search_engine.bench.beir_bm25 import NORM_KEYS, update_norms


def row(name: str, v: float) -> dict:
    return {
        "dataset": name,
        "ndcg@10": 0.5,
        "recall@100": 0.6,
        "ndcg@10_lucene_norms": v,
        "recall@100_lucene_norms": v,
        "build_seconds": {"median": 1.0},
        "machine": {"cpu": "old"},
    }


def test_only_the_norm_columns_change():
    old = [row("a", 0.1), row("b", 0.2)]
    new = [
        {
            "dataset": "b",
            "ndcg@10_lucene_norms": 0.9,
            "recall@100_lucene_norms": 0.8,
            "lucene_norms_run": {"commit": "c"},
            "ndcg@10": 0.0,
        }
    ]
    out = update_norms(old, new)
    assert out[0] == old[0]
    assert {k: out[1][k] for k in NORM_KEYS} == {
        "ndcg@10_lucene_norms": 0.9,
        "recall@100_lucene_norms": 0.8,
    }
    assert out[1]["lucene_norms_run"] == {"commit": "c"}
    rest = {k: v for k, v in out[1].items() if k not in (*NORM_KEYS, "lucene_norms_run")}
    assert rest == {k: v for k, v in old[1].items() if k not in NORM_KEYS}
    assert [r["dataset"] for r in out] == ["a", "b"]


def test_a_dataset_without_a_row_is_refused():
    with pytest.raises(SystemExit):
        update_norms([row("a", 0.1)], [{"dataset": "z", "lucene_norms_run": {}}])


def test_six_datasets_match_lucene_to_the_fourth_decimal():
    """README 'Where the gap comes from', item 1: with the fixed norms these
    datasets' nDCG@10 equals Pyserini's published value at four decimals."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results"
    rows = json.loads((root / "beir_bm25.json").read_text())["results"]
    ref = json.loads((root / "pyserini_bm25.json").read_text())
    same = {
        r["dataset"]
        for r in rows
        if f"{r['ndcg@10_lucene_norms']:.4f}" == f"{ref[r['dataset']]['ndcg@10']:.4f}"
    }
    assert same == {"scifact", "fiqa", "scidocs", "nq", "hotpotqa", "fever", "climate-fever"}
    # the README sentence names exactly these datasets
    readme = (root.parent / "README.md").read_text()
    names = {
        "scifact": "SciFact",
        "fiqa": "FiQA",
        "scidocs": "SciDocs",
        "nq": "NQ",
        "hotpotqa": "HotpotQA",
        "fever": "FEVER",
        "climate-fever": "Climate-FEVER",
    }
    # the names between "same index) " and " match Lucene's nDCG@10", parsed
    # whole, so a name added anywhere or one dropped fails
    head, tail = "same index) ", " match Lucene's nDCG@10 to the fourth decimal"
    assert readme.count(tail) == 1
    before = readme.split(tail, 1)[0]
    assert head in before
    listed = before.rsplit(head, 1)[1]
    parts = [x.strip() for x in listed.replace(" and ", ", ").split(",")]
    assert sorted(parts) == sorted(names[d] for d in same), listed
    for r in rows:
        assert r["lucene_norms_run"]["commit_dirty"] is False


def table_and_constant():
    """Lucene's decoded-length table and FREE as the Rust source pins them."""
    import re
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[1] / "crates/searchcore/src/inverted_index.rs"
    ).read_text()
    body = src.split("const LUCENE_BYTE4_TO_INT: [u32; 256] = [", 1)[1].split("];", 1)[0]
    table = [int(x.replace("_", "")) for x in re.findall(r"[0-9][0-9_]*", body)]
    free = int(re.search(r"const FREE: u32 = (\d+);", src).group(1))
    return table, free


def exact_up_to(table: list[int]) -> int:
    """The largest l with table[0..=l] == 0..=l."""
    n = 0
    while n + 1 < len(table) and table[n + 1] == n + 1:
        n += 1
    return n


def old_exact_up_to(old_free: int) -> int:
    """The largest length that round-trips unchanged when ``old_free`` is the
    free-value count, by encoding every length as SmallFloat.intToByte4 does
    (with 24 this must give the table's range)."""

    def enc(v: int) -> int:  # SmallFloat.longToInt4 with Lucene's shape
        nbits = v.bit_length()
        if nbits < 4:
            return v
        shift = nbits - 4
        return ((v >> shift) & 0x07) | ((shift + 1) << 3)

    def dec(b: int) -> int:
        bits, shift = b & 0x07, (b >> 3) - 1
        return bits if shift == -1 else (bits | 0x08) << shift

    def round_trip(n: int) -> int:
        if n < old_free:
            return n
        return old_free + dec(enc(n - old_free))

    n = 0
    while round_trip(n + 1) == n + 1:
        n += 1
    return n


def test_the_exact_ranges_in_the_readme_follow_the_table():
    from pathlib import Path

    table, free = table_and_constant()
    assert len(table) == 256 and free == 24
    lucene = exact_up_to(table)
    old = old_exact_up_to(40)
    assert (lucene, old) == (40, 56)
    assert old_exact_up_to(free) == lucene  # the same round trip with Lucene's constant
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert (
        readme.count(f"exact up to {lucene} tokens; above that {free} plus the top four bits") == 1
    )
    assert (
        readme.count(
            f"kept lengths up to {old} exact where Lucene keeps those up to {lucene} "
            f"(it used 40 for the constant Lucene sets to {free})"
        )
        == 1
    )
