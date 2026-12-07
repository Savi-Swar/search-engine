import numpy as np
import pytest

from search_engine.splade import SparseBatch, ramp


def test_ramp_is_quadratic_then_flat() -> None:
    assert ramp(0, 100) == 0 and ramp(50, 100) == 0.25 and ramp(100, 100) == 1 and ramp(5, 0) == 1


def test_sparse_index_is_an_exact_dot_product() -> None:
    pytest.importorskip("scipy")
    from search_engine.splade import SparseIndex

    rng = np.random.default_rng(0)
    vocab, n = 50, 40
    dense = rng.random((n, vocab)) * (rng.random((n, vocab)) < 0.2)
    docs = SparseBatch(
        [np.flatnonzero(r).astype(np.int32) for r in dense],
        [r[np.flatnonzero(r)].astype(np.float32) for r in dense],
    )
    ix = SparseIndex([f"d{i}" for i in range(n)], docs, vocab)
    assert ix.postings == int((dense > 0).sum())
    q = rng.random(vocab) * (rng.random(vocab) < 0.3)
    qb = SparseBatch(
        [np.flatnonzero(q).astype(np.int32)], [q[np.flatnonzero(q)].astype(np.float32)]
    )
    got = ix.search(qb, k=5)[0]
    want = np.argsort(-(dense @ q))[:5]
    assert [d for d, _ in got] == [f"d{i}" for i in want if (dense @ q)[i] > 0]
    assert got[0][1] == pytest.approx(float((dense @ q)[want[0]]), rel=1e-5)
    # a query sharing no term with any document finds nothing
    empty = SparseBatch([np.array([vocab - 1], np.int32)], [np.array([1.0], np.float32)])
    no_docs = SparseIndex(
        ["x"], SparseBatch([np.array([0], np.int32)], [np.array([1.0], np.float32)]), vocab
    )
    assert no_docs.search(empty)[0] == []


def test_contrastive_loss_and_flops() -> None:
    torch = pytest.importorskip("torch")
    from search_engine.splade import contrastive_loss, flops

    q = torch.eye(3)
    docs = torch.cat([torch.eye(3) * 10, torch.zeros(3, 3)])  # positives score high
    assert contrastive_loss(q, docs).item() < 1e-3
    assert contrastive_loss(q, torch.cat([torch.zeros(3, 3), torch.eye(3) * 10])).item() > 5
    act = torch.tensor([[1.0, 0.0], [1.0, 2.0]])
    assert flops(act).item() == pytest.approx(1.0**2 + 1.0**2)


def test_reference_checkpoint_and_distillation_data_are_pinned() -> None:
    from search_engine import pins

    ref = pins.SPLADE_REFERENCE
    assert pins.revision_for(ref["repo"]) == ref["revision"]
    assert pins.revision_for("data/models/splade-distilbert") is None  # local checkpoint
    files = pins.MSMARCO_MARGIN_MSE["files"]
    assert sum(f.startswith("bert-ensemble-margin-mse/") for f in files) == 4
    assert sum(f.startswith("corpus/") for f in files) == 7
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in files.values())


def test_margin_mse_loss_is_zero_when_student_matches_teacher() -> None:
    torch = pytest.importorskip("torch")
    from search_engine.splade import margin_mse_loss

    q = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    docs = torch.tensor([[3.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 4.0]])  # pos, pos, neg, neg
    # student margins: q0: 3 - 1 = 2; q1: 2 - 8 = -6
    assert margin_mse_loss(q, docs, torch.tensor([2.0, -6.0])).item() == 0.0
    assert margin_mse_loss(q, docs, torch.tensor([0.0, -6.0])).item() == pytest.approx(2.0)


def test_margin_triples_join_texts_and_read_only_named_passages(tmp_path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from search_engine.bench.train_splade import load_margin_triples
    from search_engine.pins import MSMARCO_MARGIN_MSE

    files = sorted(MSMARCO_MARGIN_MSE["files"])
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
    margin = [f for f in files if f.startswith("bert-ensemble-margin-mse/")]
    pq.write_table(
        pa.table(
            {"query_id": ["q1"], "positive_id": ["p1"], "negative_id": ["p2"], "score": [3.5]}
        ),
        tmp_path / margin[0],
    )
    empty = {"query_id": [], "positive_id": [], "negative_id": [], "score": []}
    for f in margin[1:]:
        pq.write_table(pa.table(empty, schema=pq.read_schema(tmp_path / margin[0])), tmp_path / f)
    pq.write_table(
        pa.table({"query_id": ["q1", "q9"], "query": ["what is x", "other"]}),
        tmp_path / "queries/train-00000-of-00001.parquet",
    )
    corpus = [f for f in files if f.startswith("corpus/")]
    pq.write_table(
        pa.table({"passage_id": ["p1", "p3"], "passage": ["x is y", "unused"]}),
        tmp_path / corpus[0],
    )
    pq.write_table(
        pa.table({"passage_id": ["p2"], "passage": ["x is not z"]}), tmp_path / corpus[1]
    )
    for f in corpus[2:]:
        pq.write_table(pa.table({"passage_id": ["p8"], "passage": ["more"]}), tmp_path / f)
    assert load_margin_triples(tmp_path, 10, seed=0) == [("what is x", "x is y", "x is not z", 3.5)]
    # a negative passage with no text stops the run instead of training on a hole
    pq.write_table(pa.table({"passage_id": ["p7"], "passage": ["other"]}), tmp_path / corpus[1])
    with pytest.raises(SystemExit, match="1 ids of the margin data have no text"):
        load_margin_triples(tmp_path, 10, seed=0)


def test_fetch_margin_data_stops_on_a_wrong_checksum(tmp_path, monkeypatch) -> None:
    import hashlib

    hub = pytest.importorskip("huggingface_hub")
    from search_engine.bench import train_splade
    from search_engine.pins import MSMARCO_MARGIN_MSE

    first = sorted(MSMARCO_MARGIN_MSE["files"])[0]
    pinned = dict(MSMARCO_MARGIN_MSE, files={first: hashlib.sha256(b"right").hexdigest()})
    monkeypatch.setattr(train_splade, "MSMARCO_MARGIN_MSE", pinned)
    body = {"data": b"right"}

    def fake_download(repo, name, revision, repo_type, local_dir):
        assert (repo, revision, repo_type) == (pinned["repo"], pinned["revision"], "dataset")
        path = local_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body["data"])
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", fake_download)
    train_splade.fetch_margin_data(tmp_path)  # matches: no error
    body["data"] = b"tampered"
    with pytest.raises(SystemExit, match="is not the pinned"):
        train_splade.fetch_margin_data(tmp_path)


def test_merge_rows_keys_by_dataset_and_query_length() -> None:
    from search_engine.bench.beir_splade import merge_rows

    old = [
        {"dataset": "scifact", "ndcg@10": 1},  # written before q_len was recorded
        {"dataset": "scifact", "q_len": 64, "ndcg@10": 2},
        {"dataset": "nfcorpus", "q_len": 64, "ndcg@10": 3},
    ]
    new = [
        {"dataset": "scifact", "q_len": 32, "ndcg@10": 4},
        {"dataset": "scifact", "q_len": 64, "ndcg@10": 5},
    ]
    assert [r["ndcg@10"] for r in merge_rows(old, new)] == [1, 3, 4, 5]


def _tiny_splade(tmp_path):
    """A random four-layer BERT and a 60-word vocabulary, saved and loaded
    the way a real checkpoint is: no download."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import torch

    from search_engine.splade import Splade

    words = [f"w{i}" for i in range(55)]
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "vocab.txt").write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]) + "\n"
    )
    transformers.BertTokenizerFast(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    torch.manual_seed(0)
    cfg = transformers.BertConfig(
        vocab_size=60,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    transformers.BertForMaskedLM(cfg).save_pretrained(tmp_path)
    return Splade(str(tmp_path), dev="cpu", max_length=48), words


def test_encode_returns_input_order_whatever_the_batching(tmp_path) -> None:
    model, words = _tiny_splade(tmp_path)
    rng = np.random.default_rng(3)
    # lengths from 1 to 60 words (past max_length, so some are cut), shuffled
    texts = [" ".join(rng.choice(words, size=n)) for n in rng.permutation(np.arange(1, 61))]
    one_by_one = [model.encode([t], batch_size=1, top_k=8) for t in texts]
    for batch in (4, 7, 64):
        got = model.encode(texts, batch_size=batch, top_k=8)
        for k, single in enumerate(one_by_one):
            assert set(got.indices[k]) == set(single.indices[0]), (batch, k)
            np.testing.assert_allclose(
                np.sort(got.values[k]), np.sort(single.values[0]), rtol=1e-4, atol=1e-6
            )


def _toy_beir(root, words, rng):
    """A 40-document BEIR directory with 6 judged queries."""
    import json

    root.mkdir()
    with (root / "corpus.jsonl").open("w") as f:
        for i in range(40):
            text = " ".join(rng.choice(words, size=int(rng.integers(3, 50))))
            f.write(json.dumps({"_id": f"d{i}", "title": "", "text": text}) + "\n")
    with (root / "queries.jsonl").open("w") as f:
        for i in range(6):
            f.write(json.dumps({"_id": f"q{i}", "text": " ".join(rng.choice(words, 4))}) + "\n")
    (root / "qrels").mkdir()
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n"
        + "".join(f"q{i}\td{j}\t1\n" for i in range(6) for j in rng.choice(40, 3, replace=False))
    )
    return root


def test_merged_shards_score_like_one_run(tmp_path, monkeypatch) -> None:
    model, words = _tiny_splade(tmp_path / "model")
    from search_engine.bench import beir_splade

    toy = _toy_beir(tmp_path / "toy", words, np.random.default_rng(5))
    monkeypatch.setattr(beir_splade, "download", lambda name: toy)
    whole = beir_splade.run_dataset("toy", model, 8, 4, (8, 16))
    paths = [tmp_path / f"s{i}.npz" for i in range(3)]
    for i, p in enumerate(paths):
        assert beir_splade.run_dataset("toy", model, 8, 4, (8, 16), shard=(i, 3), shard_out=p) == []
    merged, first = beir_splade.merge_shards(list(reversed(paths)))  # order does not matter
    assert first["max_length"] == 48 and [r["q_len"] for r in merged] == [8, 16]
    for a, b in zip(whole, merged, strict=True):
        assert b["num_docs"] == 40 and b["shards"] == 3 and a["postings"] == b["postings"]
        assert len(b["model_sha256"]) == 64
        assert b["ndcg@10"] == pytest.approx(a["ndcg@10"], abs=1e-9)
        assert b["ndcg@10_by_query"] == pytest.approx(a["ndcg@10_by_query"], abs=1e-9)
    with pytest.raises(SystemExit):
        beir_splade.merge_shards(paths[:2])  # a shard missing


def _rewrite_shard(src, dst, meta=None, drop=(), **arrays) -> None:
    """Copy a shard file, changing meta keys (or dropping them) and arrays."""
    import json

    z = dict(np.load(src))
    m = json.loads(str(z["meta"]))
    m.update(meta or {})
    for key in drop:
        m.pop(key, None)
    z["meta"] = np.array(json.dumps(m))
    z.update(arrays)
    np.savez(dst, **z)


def test_merge_refuses_shards_that_are_not_one_run(tmp_path, monkeypatch) -> None:
    model, words = _tiny_splade(tmp_path / "model")
    from search_engine.bench import beir_splade

    toy = _toy_beir(tmp_path / "toy", words, np.random.default_rng(5))
    monkeypatch.setattr(beir_splade, "download", lambda name: toy)
    good = [tmp_path / f"s{i}.npz" for i in range(3)]
    for i, p in enumerate(good):
        beir_splade.run_dataset("toy", model, 8, 4, (8,), shard=(i, 3), shard_out=p)
    narrow = tmp_path / "narrow1.npz"  # shard 1 again, with a smaller doc_top_k
    beir_splade.run_dataset("toy", model, 3, 4, (8,), shard=(1, 3), shard_out=narrow)
    rows, first = beir_splade.merge_shards(good)
    assert first["doc_top_k"] == 8 and rows[0]["doc_top_k"] == 8

    def refused(paths, why):
        with pytest.raises(SystemExit, match=why):
            beir_splade.merge_shards(paths)

    refused([good[0], good[0], good[2]], "need shards")  # a repeated shard
    refused([good[0], narrow, good[2]], "doc_top_k")
    # Shards written before doc_top_k was recorded: the widest vector differs.
    legacy = [tmp_path / f"legacy{i}.npz" for i in range(3)]
    for src, dst in zip([good[0], narrow, good[2]], legacy, strict=True):
        _rewrite_shard(src, dst, drop=("doc_top_k",))
    refused(legacy, "largest document vectors differ")
    for src, dst in zip(good, legacy, strict=True):
        _rewrite_shard(src, dst, drop=("doc_top_k",))
    assert beir_splade.merge_shards(legacy)[0][0]["doc_top_k"] is None  # still merges
    bad = tmp_path / "bad.npz"
    _rewrite_shard(good[1], bad, meta={"model_sha256": "0" * 64})
    refused([good[0], bad, good[2]], "model_sha256")
    _rewrite_shard(good[2], bad, qids=np.load(good[2])["qids"][::-1])
    refused([good[0], good[1], bad], "query ids")
    renamed = np.array(["x" + str(i) for i in np.load(good[1])["ids"]])
    _rewrite_shard(good[1], bad, ids=renamed)
    refused([good[0], bad, good[2]], "corpus")


def test_hybrid_splade_arm_fuses_three_lists_and_times_the_rerank(tmp_path, monkeypatch) -> None:
    model, words = _tiny_splade(tmp_path / "model")
    from search_engine.bench import beir_hybrid

    toy = _toy_beir(tmp_path / "toy", words, np.random.default_rng(5))
    monkeypatch.setattr(beir_hybrid, "download", lambda name: toy)
    monkeypatch.setattr(beir_hybrid, "DATA", tmp_path / "data")

    class Enc:  # a tiny dense encoder: bag of word ids
        def encode(self, texts, query=False):
            out = np.zeros((len(texts), len(words)), dtype=np.float32)
            for i, t in enumerate(texts):
                for w in t.split():
                    if w in words:
                        out[i, words.index(w)] += 1
            return out + 1e-3

    class Rerank:
        def predict(self, pairs, batch_size=64):
            return [float(len(set(q.split()) & set(d.split()))) for q, d in pairs]

    monkeypatch.setattr(
        beir_hybrid, "encode_corpus_cached", lambda enc, docs, path: enc.encode(list(docs.values()))
    )
    row = beir_hybrid.run_dataset("toy", Enc(), Rerank(), k=10, splade=model, q_len=8, top_k=8)
    for run in ("bm25", "splade", "dense", "rrf3", "rrf3+rerank"):
        assert 0.0 <= row["ndcg@10"][run] <= 1.0
        assert set(row["ndcg@10_by_query"][run]) == set(row["ndcg@10_by_query"]["bm25"])
    assert row["rerank_latency_ms"]["n"] == len(row["ndcg@10_by_query"]["bm25"])
    again = beir_hybrid.run_dataset("toy", Enc(), Rerank(), k=10, splade=model, q_len=8, top_k=8)
    assert again["ndcg@10"]["splade"] == row["ndcg@10"]["splade"]  # from the vector cache
    out = beir_hybrid.comparisons([row, {**again, "dataset": "toy2"}])
    assert out["best_single"] in ("bm25", "splade", "dense")
    assert len(out["rrf3+rerank_vs_rrf3"]["datasets"]) == 2


def test_hybrid_resume_keeps_rows_only_from_the_same_settings(tmp_path) -> None:
    from search_engine.bench import beir_hybrid

    calls: list[str] = []

    def run_one(n: str) -> dict:
        calls.append(n)
        return {"dataset": n, "value": len(calls)}

    partial = tmp_path / "out.partial.json"
    first = beir_hybrid.run_resumable(partial, {"code_commit": "a"}, ["x", "y"], run_one)
    assert calls == ["x", "y"]
    # same settings: nothing recomputed, rows come back in the asked order
    again = beir_hybrid.run_resumable(partial, {"code_commit": "a"}, ["y", "x"], run_one)
    assert calls == ["x", "y"]
    assert again == [first[1], first[0]]
    # a new dataset under the same settings runs alone
    beir_hybrid.run_resumable(partial, {"code_commit": "a"}, ["x", "z"], run_one)
    assert calls == ["x", "y", "z"]
    # any settings change (here the code commit) recomputes everything
    beir_hybrid.run_resumable(partial, {"code_commit": "b"}, ["x"], run_one)
    assert calls == ["x", "y", "z", "x"]
    assert beir_hybrid.code_commit()
