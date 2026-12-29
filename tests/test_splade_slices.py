"""SPLADE scored slice by slice: the merged top k is one index's."""

from __future__ import annotations

import json

import numpy as np
import pytest

from search_engine.bench import splade_slices as sl
from search_engine.splade import SparseBatch, SparseIndex


def batch(rng, n: int, vocab: int = 40, ties: bool = True) -> SparseBatch:
    idx, val = [], []
    for _ in range(n):
        t = np.sort(rng.choice(vocab, size=rng.integers(1, 8), replace=False)).astype(np.int32)
        # a coarse grid of weights makes equal scores common
        v = (rng.integers(1, 4, size=len(t)) / 2 if ties else rng.random(len(t)) + 0.01).astype(
            np.float32
        )
        idx.append(t)
        val.append(v)
    return SparseBatch(idx, val)


def sliced(ids, docs, queries, k, size):
    cands = []
    for a, b in sl.slices(len(ids), size):
        part = SparseBatch(docs.indices[a:b], docs.values[a:b])
        index = SparseIndex([str(j) for j in range(b - a)], part, 40)
        cands.append(sl.top_candidates(index, queries, k, a))
    return [
        [(ids[p], float(s)) for p, s in zip(pp, ss, strict=True)] for pp, ss in sl.merge(cands, k)
    ]


@pytest.mark.parametrize("size", [1, 7, 50, 199, 200, 1000])
@pytest.mark.parametrize("ties", [True, False])
def test_merged_slices_give_one_index_top_k(size: int, ties: bool) -> None:
    pytest.importorskip("scipy")  # SparseIndex; in the bench group, not CI's
    rng = np.random.default_rng(size)
    ids = [f"d{i}" for i in range(200)]
    docs, queries = batch(rng, 200, ties=ties), batch(rng, 30, ties=ties)
    one = SparseIndex(ids, docs, 40).search(queries, k=10)
    got = sliced(ids, docs, queries, 10, size)
    assert all(sl.same_up_to_ties(a, b) for a, b in zip(got, one, strict=True))
    if not ties:  # no equal scores: the very same lists
        assert got == one
    # the merged lists are in score order, ties by corpus position
    for hits in got:
        keys = [(-s, ids.index(d)) for d, s in hits]
        assert keys == sorted(keys)


def test_own_candidates_skip_documents_the_set_lacks() -> None:
    pytest.importorskip("scipy")
    # slice at global positions 10..15; one term; scores 6, 5, 4, 3, 2, 1
    docs = SparseBatch(
        [np.array([0], np.int32)] * 6, [np.array([v], np.float32) for v in (6, 5, 4, 3, 2, 1)]
    )
    index = SparseIndex([str(j) for j in range(6)], docs, 4)
    q = SparseBatch([np.array([0], np.int32)], [np.array([1.0], np.float32)])
    mem = np.ones(20, dtype=bool)
    mem[[10, 11, 12, 14]] = False  # the set lacks the top three and the fifth
    ((pos, score),) = sl.own_candidates(index, q, 2, 10, mem)
    assert pos.tolist() == [13, 15] and score.tolist() == [3.0, 1.0]
    ((pos, score),) = sl.own_candidates(index, q, 1, 10, mem)
    assert pos.tolist() == [13]
    ((pos, _),) = sl.own_candidates(index, q, 2, 10, None)
    assert pos.tolist() == [10, 11]
    mem[:] = True
    ((pos, _),) = sl.own_candidates(index, q, 2, 10, mem)
    assert pos.tolist() == [10, 11]
    mem[15] = False  # lacks only the last: asks for three, keeps two
    ((pos, _),) = sl.own_candidates(index, q, 2, 10, mem)
    assert pos.tolist() == [10, 11]


def test_merge_keeps_the_best_k_across_slices_and_breaks_ties_by_position() -> None:
    a = [(np.array([0, 1]), np.array([5.0, 2.0], np.float32))]
    b = [(np.array([7, 3]), np.array([5.0, 4.0], np.float32))]
    pos, score = sl.merge([b, a], 3)[0]
    assert pos.tolist() == [0, 7, 3] and score.tolist() == [5.0, 5.0, 4.0]


def test_a_query_with_no_hits_in_a_slice_merges() -> None:
    empty = [(np.zeros(0, np.int64), np.zeros(0, np.float32))]
    one = [(np.array([4]), np.array([1.5], np.float32))]
    pos, score = sl.merge([empty, one, empty], 10)[0]
    assert pos.tolist() == [4] and score.tolist() == [1.5]


def test_same_up_to_ties() -> None:
    a = [("x", 3.0), ("y", 2.0), ("z", 2.0)]
    assert sl.same_up_to_ties(a, [("x", 3.0), ("y", 2.0), ("w", 2.0)])
    assert not sl.same_up_to_ties(a, [("w", 3.0), ("y", 2.0), ("z", 2.0)])
    assert not sl.same_up_to_ties(a, [("x", 3.0), ("y", 2.0), ("z", 1.0)])
    assert not sl.same_up_to_ties(a, a[:2])
    assert sl.same_up_to_ties([], [])


def test_slices_cover_the_corpus_once() -> None:
    assert sl.slices(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert sl.slices(8, 4) == [(0, 4), (4, 8)]
    assert sl.slices(3, 10) == [(0, 3)]


# --- with a tiny model on the CPU ---------------------------------------


@pytest.fixture
def tiny(tmp_path):
    pytest.importorskip("torch")
    from test_train_resume import tiny_base

    words = tiny_base(tmp_path / "model")
    d = tmp_path / "data" / "toy"
    (d / "qrels").mkdir(parents=True)
    rng = np.random.default_rng(0)
    with (d / "corpus.jsonl").open("w") as f:
        for i in range(90):
            n = int(rng.integers(1, 30))  # lengths vary, so batches vary
            text = " ".join(words[int(j)] for j in rng.integers(0, 55, n))
            f.write(json.dumps({"_id": f"d{i}", "title": "", "text": text}) + "\n")
    with (d / "queries.jsonl").open("w") as f:
        for i in range(12):
            f.write(json.dumps({"_id": f"q{i}", "text": f"{words[i]} {words[i + 3]}"}) + "\n")
    (d / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n" + "".join(f"q{i}\td{i * 7}\t1\n" for i in range(12))
    )
    return tmp_path


def settings(root, **kw) -> dict:
    return {
        "slice_docs": 25,
        "gpus": 1,
        "batch_tokens": 200,
        "doc_top_k": 16,
        "max_length": 24,
        "q_len": 8,
        "amp": False,
        "device": "cpu",
        "k": 100,
        "root": str(root / "data"),
        **kw,
    }


def test_pooled_is_forward_on_the_same_batch(tiny) -> None:
    import torch

    from search_engine.splade import Splade

    torch.set_num_threads(1)
    m = Splade(str(tiny / "model"), dev="cpu", max_length=24)
    m.model.eval()
    texts = ["w1 w2 w3", "w4", "w5 w6 w7 w8 w9 w10 w11 w1 w2", "w54 w53"]
    with torch.inference_mode():
        want = m.forward(texts)
    assert torch.equal(sl.pooled(m, texts, 24), want)


def test_encode_matches_splade_encode(tiny) -> None:
    import torch

    from search_engine.splade import Splade

    torch.set_num_threads(1)
    m = Splade(str(tiny / "model"), dev="cpu", max_length=24)
    texts = [" ".join(f"w{(i * j) % 55}" for j in range(i % 20 + 1)) for i in range(40)]
    for top_k in (None, 5, 59):  # 59: more terms than have weight, so zeros come up
        got = sl.encode(m, texts, 24, top_k, batch_tokens=100)
        want = m.encode(texts, batch_size=7, top_k=top_k)
        for gi, gv, wi, wv in zip(got.indices, got.values, want.indices, want.values, strict=True):
            # the same terms where weights are clearly apart; float rounding by batch
            a, b = (
                dict(zip(gi.tolist(), gv.tolist(), strict=True)),
                dict(zip(wi.tolist(), wv.tolist(), strict=True)),
            )
            for t in set(a) | set(b):
                assert abs(a.get(t, 0.0) - b.get(t, 0.0)) < 1e-4
            assert (gv > 0).all() and len(gi) <= (top_k or 60)


@pytest.mark.parametrize("gpus", [1, 2])
def test_a_sliced_run_is_exact_against_one_index(tiny, gpus: int) -> None:
    import torch

    torch.set_num_threads(1)
    row = sl.run_dataset("toy", str(tiny / "model"), settings(tiny, gpus=gpus), check=True)
    assert row["slices"] == 4 and row["num_docs"] == 90 and row["gpus"] == gpus
    assert row["slice_gpu"] == [i % gpus for i in range(4)]
    assert row["slice_check"]["mismatched_queries"] == 0
    assert row["slice_check"]["queries"] == 12
    assert 0 <= row["ndcg@10"] <= 1 and len(row["ndcg@10_by_query"]) == 12
    # the same run in one slice scores the same
    whole = sl.run_dataset("toy", str(tiny / "model"), settings(tiny, slice_docs=1000))
    assert whole["slices"] == 1
    assert whole["ndcg@10_by_query"] == row["ndcg@10_by_query"]


def test_main_writes_rows_and_the_check(tiny, monkeypatch) -> None:
    import sys

    import torch

    torch.set_num_threads(1)
    saved: dict = {}
    monkeypatch.setattr(sl, "save", lambda name, payload: saved.update(payload) or name)
    monkeypatch.setattr(sl, "RESULTS_DIR", tiny)
    (tiny / "beir_bm25.json").write_text(
        json.dumps({"results": [{"dataset": "toy", "ndcg@10": 0.25}]})
    )
    real = sl.run_dataset
    monkeypatch.setattr(
        sl,
        "run_dataset",
        lambda n, m, a, check=False: real(n, m, {**a, "root": str(tiny / "data")}, check),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "toy", "--model", str(tiny / "model"), "--slice-docs", "30", "--device", "cpu",
         "--max-length", "24", "--q-len", "8", "--check", "toy", "--out", "t",
         "--hits-out", str(tiny / "hits")],
    )  # fmt: skip
    sl.main()
    (r,) = saved["results"]
    kept = sl.load_hits(tiny / "hits" / "toy.hits.json.gz")
    assert r["hits_file"]["queries"] == len(kept) == r["num_queries"]
    assert all(len(h) <= 100 for h in kept.values())
    assert "hits_out" not in saved["settings"]
    assert r["dataset"] == "toy" and r["q_len"] == 8 and r["slices"] == 3
    assert r["delta_ndcg10_points"] == pytest.approx((r["ndcg@10"] - 0.25) * 100)
    assert saved["shard_check"] == {"datasets": ["toy"], "queries": 12, "mismatched_queries": 0}
    assert saved["doc_max_length"] == 24 and saved["amp_float16"] is False


def test_saved_hits_round_trip_without_the_query_itself(tmp_path) -> None:
    hits = [
        [("q1", 9.0), ("d1", 3.0), ("d2", 2.0), ("d3", 1.0)],  # q1 retrieves itself
        [("d2", 5.0), ("d1", 5.0)],
    ]
    info = sl.save_hits(tmp_path, "toy", ["q1", "q2"], hits, k=2)
    blob = (tmp_path / "toy.hits.json.gz").read_bytes()
    assert info["file"] == "toy.hits.json.gz" and info["queries"] == 2 and info["k"] == 2
    import hashlib

    assert info["sha256"] == hashlib.sha256(blob).hexdigest()
    got = sl.load_hits(tmp_path / "toy.hits.json.gz")
    assert got == {"q1": [("d1", 3.0), ("d2", 2.0)], "q2": [("d2", 5.0), ("d1", 5.0)]}
    # the same hits give the same bytes (no time in the gzip header)
    sl.save_hits(tmp_path / "again", "toy", ["q1", "q2"], hits, k=2)
    assert (tmp_path / "again" / "toy.hits.json.gz").read_bytes() == blob


def test_the_check_compares_the_whole_top_k() -> None:
    pytest.importorskip("scipy")  # SparseIndex; in the bench group, not CI's
    ids = [f"d{i}" for i in range(12)]
    docs = SparseBatch(
        [np.array([0], np.int32)] * 12, [np.array([12 - i], np.float32) for i in range(12)]
    )
    q = SparseBatch([np.array([0], np.int32)], [np.array([1.0], np.float32)])
    right = SparseIndex(ids, docs, 40).search(q, k=10)
    assert sl.check_one_index(ids, [docs], 40, q, ["q"], right, 10)["mismatched_queries"] == 0
    wrong = [[*right[0][:9], ("d11", 1.0)]]  # differs at rank 10 only
    got = sl.check_one_index(ids, [docs], 40, q, ["q"], wrong, 10)
    assert got["mismatched_queries"] == 1 and got["examples"] == ["q"]


def test_main_sums_the_check_over_datasets(tmp_path, monkeypatch) -> None:
    import sys

    saved: dict = {}

    def save(name, payload):  # as util.save: the file main reads back next time
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
        saved.clear()
        saved.update(payload)
        return name

    monkeypatch.setattr(sl, "save", save)
    monkeypatch.setattr(sl, "RESULTS_DIR", tmp_path)
    (tmp_path / "beir_bm25.json").write_text(json.dumps({"results": []}))
    monkeypatch.setattr("search_engine.bench.beir_splade._weights_sha256", lambda p: "abc")
    bad = {"a": 3, "b": 2}

    def fake(name, model, args, check=False):
        row = {"dataset": name, "q_len": 64, "ndcg@10": 0.5, "docs_per_s": 1.0, "slices": 1}
        if check:
            row["slice_check"] = {"queries": 10, "mismatched_queries": bad[name]}
        return row

    monkeypatch.setattr(sl, "run_dataset", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "a", "b", "c", "--model", "m", "--check", "a", "b", "--out", "t", "--device", "cpu"],
    )
    sl.main()
    assert saved["shard_check"] == {"datasets": ["a", "b"], "queries": 20, "mismatched_queries": 5}
    assert [r["dataset"] for r in saved["results"]] == ["a", "b", "c"]


def test_candidates_are_read_from_the_file_once(tmp_path, monkeypatch) -> None:
    counts = np.array([2, 0, 3])
    np.savez(
        tmp_path / "s.npz",
        pos=np.arange(5),
        score=np.arange(5, dtype=np.float32)[::-1],
        counts=counts,
        meta=np.array(json.dumps({"slice": 0})),
    )
    reads: list[str] = []
    real = np.lib.npyio.NpzFile.__getitem__

    def counted(self, key):
        reads.append(key)
        return real(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", counted)
    meta, c = sl.load_candidates(tmp_path / "s.npz")
    assert sorted(reads) == ["counts", "meta", "pos", "score"]
    assert meta == {"slice": 0}
    assert [p.tolist() for p, _ in c] == [[0, 1], [], [2, 3, 4]]
    assert [s.tolist() for _, s in c] == [[4.0, 3.0], [], [2.0, 1.0, 0.0]]


def test_token_lengths_in_chunks_equal_one_call(tiny) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tiny / "model"))
    texts = [" ".join(f"w{j % 55}" for j in range(i % 40)) for i in range(57)]
    want = [len(x) for x in tok(texts, truncation=True, max_length=24)["input_ids"]]
    assert sl.token_lengths(tok, texts, 24, chunk=10) == want
    assert sl.token_lengths(tok, texts, 24) == want


def test_a_shared_corpus_is_encoded_once_and_scores_each_query_set(tiny, monkeypatch) -> None:
    import shutil

    import torch

    torch.set_num_threads(1)
    data = tiny / "data"
    shutil.copytree(data / "toy", data / "toy2")
    with (data / "toy2" / "queries.jsonl").open("w") as f:
        for i in range(12):
            f.write(json.dumps({"_id": f"q{i}", "text": f"w{i + 20} w{i + 30}"}) + "\n")
    model = str(tiny / "model")
    apart = [sl.run_dataset(n, model, settings(tiny)) for n in ("toy", "toy2")]
    encodes = []
    real = sl.encode
    monkeypatch.setattr(sl, "encode", lambda *a, **k: encodes.append(1) or real(*a, **k))
    both = sl.run_group(["toy", "toy2"], model, settings(tiny), {"toy2"})
    assert len(encodes) == 4  # four slices, once each
    for one, shared in zip(apart, both, strict=True):
        assert shared["dataset"] == one["dataset"]
        assert shared["ndcg@10_by_query"] == one["ndcg@10_by_query"]
    assert both[0]["corpus_shared_with"] == ["toy2"] and "slice_check" not in both[0]
    assert both[1]["slice_check"]["mismatched_queries"] == 0


def _corpus_variant(tiny, name, drop=(), add=(), change=None):
    import shutil

    data = tiny / "data"
    shutil.copytree(data / "toy", data / name)
    lines = (data / "toy" / "corpus.jsonl").read_text().splitlines()
    with (data / name / "corpus.jsonl").open("w") as f:
        for line in lines:
            o = json.loads(line)
            if o["_id"] in drop:
                continue
            if change and o["_id"] in change:
                o["text"] = change[o["_id"]]
            f.write(json.dumps(o) + "\n")
        for i, text in add:
            f.write(json.dumps({"_id": i, "title": "", "text": text}) + "\n")


def test_union_corpus_keeps_the_first_order_then_the_others_extras(tiny) -> None:
    queries = [json.loads(x)["text"] for x in (tiny / "data/toy/queries.jsonl").open()]
    _corpus_variant(tiny, "toyb", drop={"d5", "d40"}, add=[("xa", queries[0]), ("xb", queries[1])])
    data = tiny / "data"
    ids, texts, members = sl.union_corpus([data / "toy", data / "toyb"])
    assert ids == [f"d{i}" for i in range(90)] + ["xa", "xb"]
    assert texts[-2:] == [queries[0], queries[1]] and len(texts) == 92
    assert members[0].tolist() == [True] * 90 + [False, False]
    want = [i not in (5, 40) for i in range(90)] + [True, True]
    assert members[1].tolist() == want
    one_ids, _, one_members = sl.union_corpus([data / "toy"])
    assert one_ids == ids[:90] and one_members[0].all()


def test_union_corpus_refuses_an_id_whose_text_differs(tiny) -> None:
    _corpus_variant(tiny, "toyc", change={"d3": "w1 w2"})
    data = tiny / "data"
    with pytest.raises(SystemExit, match="d3"):
        sl.union_corpus([data / "toy", data / "toyc"])


def _close_hits(a, b, tol=1e-4) -> bool:
    """Equal scores up to float rounding, equal documents clear of ties."""
    if len(a) != len(b) or not np.allclose([s for _, s in a], [s for _, s in b], rtol=1e-5):
        return False
    if not a:
        return True
    low = a[-1][1] + tol
    return {d for d, s in a if s > low} == {d for d, s in b if s > low}


def test_a_group_with_a_few_different_documents_scores_each_set_over_its_own(
    tiny, monkeypatch
) -> None:
    import torch

    torch.set_num_threads(1)
    queries = [json.loads(x)["text"] for x in (tiny / "data/toy/queries.jsonl").open()]
    # toyb lacks d50..d69 and has two documents of its own (toy's first two
    # queries word for word), so searched unfiltered each set's top hits
    # would take some of the other's documents
    lacks = {f"d{i}" for i in range(50, 70)}
    _corpus_variant(tiny, "toyb", drop=lacks, add=[("xa", queries[0]), ("xb", queries[1])])
    model = str(tiny / "model")
    hits = {}
    real_score = sl.score_row

    def keep(name, qids, h, qrels, k):
        hits[name] = h
        return real_score(name, qids, h, qrels, k)

    monkeypatch.setattr(sl, "score_row", keep)
    st = settings(tiny, k=10)
    apart = {}
    for n in ("toy", "toyb"):
        apart[n] = (sl.run_dataset(n, model, st), hits[n])
    encodes = []
    real = sl.encode
    monkeypatch.setattr(sl, "encode", lambda *a, **k: encodes.append(1) or real(*a, **k))
    both = sl.run_group(["toy", "toyb"], model, st, set())
    assert len(encodes) == 4  # 92 union documents in slices of 25, once each
    assert [r["num_docs"] for r in both] == [90, 72]
    assert [r["union_docs"] for r in both] == [92, 92]
    assert both[0]["corpus_shared_with"] == ["toyb"]
    for row in both:
        n = row["dataset"]
        one, one_hits = apart[n]
        assert all(_close_hits(a, b) for a, b in zip(hits[n], one_hits, strict=True))
        assert len(hits[n]) == 12 and all(len(h) == 11 for h in hits[n])
        other = {"xa", "xb"} if n == "toy" else lacks
        assert not other & {d for h in hits[n] for d, _ in h}
        assert row["ndcg@10_by_query"] == one["ndcg@10_by_query"]
    # the two sets have the same queries, so a document only toy has in
    # toy's hits would be in toyb's hits too if the union were not filtered
    assert lacks & {d for h in hits["toy"] for d, _ in h}


def test_a_check_on_a_group_whose_corpora_differ_is_refused(tiny) -> None:
    _corpus_variant(tiny, "toyd", add=[("extra", "w1")])
    with pytest.raises(SystemExit, match="--check"):
        sl.run_group(["toy", "toyd"], str(tiny / "model"), settings(tiny), {"toyd"})


def _part(datasets, mismatched=None, **over):
    rows = []
    for d in datasets:
        r = {"dataset": d, "q_len": 64, "ndcg@10": 0.5, "model_sha256": "m" * 64}
        if mismatched is not None and d == datasets[0]:
            r["slice_check"] = {"queries": 10, "mismatched_queries": mismatched}
        rows.append(r)
    p = {
        "model": "/kaggle/input/x",
        "model_sha256": "m" * 64,
        "commit": "c1",
        "doc_top_k": 256,
        "doc_max_length": 256,
        "amp_float16": True,
        "settings": {"slice_docs": 200_000, "gpus": 2},
        "results": rows,
    }
    p.update(over)
    return p


def test_merge_parts_joins_the_rows_and_sums_the_check() -> None:
    a = _part(["quora", "nq"], mismatched=0)
    b = _part(["fever", "climate-fever"], mismatched=2, commit="c2")
    m = sl.merge_parts({"a": a, "b": b})
    assert [r["dataset"] for r in m["results"]] == ["quora", "nq", "fever", "climate-fever"]
    assert m["shard_check"] == {
        "datasets": ["quora", "fever"],
        "queries": 20,
        "mismatched_queries": 2,
    }
    assert m["model_sha256"] == "m" * 64
    assert m["parts"]["b"] == {"commit": "c2", "datasets": ["fever", "climate-fever"]}
    assert "shard_check" not in sl.merge_parts({"a": _part(["nq"])})


@pytest.mark.parametrize(
    "over",
    [
        {"model_sha256": "n" * 64},
        {"doc_top_k": 128},
        {"doc_max_length": 512},
        {"amp_float16": False},
        {"settings": {"slice_docs": 400_000, "gpus": 2}},
    ],
)
def test_merge_parts_refuses_runs_that_differ(over) -> None:
    with pytest.raises(SystemExit, match="differs"):
        sl.merge_parts({"a": _part(["nq"]), "b": _part(["fever"], **over)})


def test_merge_parts_refuses_a_dataset_scored_twice() -> None:
    with pytest.raises(SystemExit, match="more than one part"):
        sl.merge_parts({"a": _part(["nq", "quora"]), "b": _part(["quora"])})
