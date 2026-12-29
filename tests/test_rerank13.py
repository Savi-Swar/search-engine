"""Our cross-encoder: trained on (fake) MarginMSE data, then reranking saved top-k lists."""

from __future__ import annotations

import json
import sys

import pytest

from search_engine.bench import rerank13 as rr
from search_engine.bench.train_reranker import lr_at


def test_rerank_sorts_by_score_and_keeps_first_stage_order_on_ties():
    hits = [("a", 9.0), ("b", 8.0), ("c", 7.0), ("d", 6.0)]
    got = rr.rerank(hits, [0.1, 0.5, 0.5, -1.0])
    assert [d for d, _ in got] == ["b", "c", "a", "d"]
    assert got[0] == ("b", 0.5)


def test_batches_cover_every_pair_once_in_length_order():
    lengths = [5, 1, 4, 2, 3]
    got = rr.batches(list(range(5)), lengths, 2)
    assert got == [[1, 3], [4, 2], [0]]


def test_lr_warms_up_then_decays_to_zero_at_the_last_step():
    assert lr_at(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert lr_at(9, 100, 10, 1.0) == pytest.approx(1.0)
    assert lr_at(10, 100, 10, 1.0) == pytest.approx(1.0)
    assert lr_at(55, 100, 10, 1.0) == pytest.approx(0.5)
    assert lr_at(99, 100, 10, 1.0) == pytest.approx(1 / 90)


def fake_margin_data(root, words, n=320):
    """The pinned file layout with tiny shards: rows whose positive repeats the
    query's words and whose negative does not, with a margin of 4."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from search_engine.pins import MSMARCO_MARGIN_MSE

    files = sorted(MSMARCO_MARGIN_MSE["files"])
    margin_files = [f for f in files if f.startswith("bert-ensemble-margin-mse/")]
    corpus_files = [f for f in files if f.startswith("corpus/")]
    for f in files:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
    qs = {i: f"{words[i % 50]} {words[(i * 3) % 50]}" for i in range(n)}
    rows = []
    passages = {}
    for i in range(n):
        p, ng = 2 * i, 2 * i + 1
        passages[p] = f"{qs[i]} {words[(i + 7) % 50]}"
        passages[ng] = " ".join(words[(i * 11 + j) % 50] for j in range(3))
        rows.append((i, p, ng, 4.0))
    for j, f in enumerate(margin_files):
        part = rows[j :: len(margin_files)]
        pq.write_table(
            pa.table(
                {
                    "query_id": [r[0] for r in part],
                    "positive_id": [r[1] for r in part],
                    "negative_id": [r[2] for r in part],
                    "score": [r[3] for r in part],
                }
            ),
            root / f,
        )
    pq.write_table(
        pa.table({"query_id": list(qs), "query": list(qs.values())}),
        root / "queries/train-00000-of-00001.parquet",
    )
    items = sorted(passages.items())
    for j, f in enumerate(corpus_files):
        part = items[j :: len(corpus_files)]
        pq.write_table(
            pa.table({"passage_id": [k for k, _ in part], "passage": [v for _, v in part]}),
            root / f,
        )


@pytest.fixture
def trained(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import torch
    from test_train_resume import tiny_base

    from search_engine.bench import train_reranker

    torch.set_num_threads(1)
    words = tiny_base(tmp_path / "base")
    fake_margin_data(tmp_path / "margin", words)
    saved: dict = {}
    monkeypatch.setattr(train_reranker, "save", lambda name, payload: saved.update(payload) or name)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--distil", str(tmp_path / "margin"), "--base", str(tmp_path / "base"),
         "--steps", "40", "--batch", "8", "--max-len", "32", "--lr", "1e-3",
         "--device", "cpu", "--log-every", "10", "--save-every", "20",
         "--out", str(tmp_path / "model")],
    )  # fmt: skip
    train_reranker.main()
    return tmp_path, words, saved


def test_training_logs_and_saves_a_model_that_learned_the_margin(trained):
    tmp_path, _, saved = trained
    assert saved["steps_done"] == 40 and saved["settings"]["pairs_per_step"] == 16
    assert [r["step"] for r in saved["log"]] == [10, 20, 30, 40]
    assert saved["log"][-1]["loss"] < saved["log"][0]["loss"]
    assert saved["checkpoint_step"] == 20 and len(saved["model_sha256"]) == 64
    assert saved["base_revision"] == "local directory"
    assert (tmp_path / "model" / "config.json").exists()


def test_rerank13_reorders_the_saved_lists_and_writes_rows(trained, monkeypatch):
    from search_engine.bench import splade_slices as sl

    tmp_path, words, _ = trained
    d = tmp_path / "data" / "toy"
    (d / "qrels").mkdir(parents=True)
    docs = {f"d{i}": " ".join(words[(i * 5 + j) % 50] for j in range(6)) for i in range(30)}
    with (d / "corpus.jsonl").open("w") as f:
        for k, v in docs.items():
            f.write(json.dumps({"_id": k, "title": "", "text": v}) + "\n")
    qs = {f"q{i}": " ".join(docs[f"d{i}"].split()[:2]) for i in range(6)}
    # a query that alone is longer than --max-len (ArguAna's are whole
    # arguments): cut, not an error
    qs["q5"] = " ".join(words[j % 50] for j in range(80))
    with (d / "queries.jsonl").open("w") as f:
        for k, v in qs.items():
            f.write(json.dumps({"_id": k, "text": v}) + "\n")
    (d / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n" + "".join(f"q{i}\td{i}\t1\n" for i in range(6))
    )
    # first stage: the relevant document last of 8
    hits = [
        [(f"d{(i + j + 1) % 30}", 10.0 - j) for j in range(7)] + [(f"d{i}", 1.0)] for i in range(6)
    ]
    sl.save_hits(tmp_path / "hits", "toy", list(qs), hits, k=100)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "beir_bm25.json").write_text(
        json.dumps({"results": [{"dataset": "toy", "ndcg@10": 0.2}]})
    )
    monkeypatch.setattr(rr, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(rr, "split_for", lambda name: "test")
    saved: dict = {}
    monkeypatch.setattr(rr, "save", lambda name, payload: saved.update(payload) or name)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "toy", "--hits", str(tmp_path / "hits"), "--model", str(tmp_path / "model"),
         "--depth", "5", "--max-len", "32", "--batch", "3", "--device", "cpu",
         "--root", str(tmp_path / "data"), "--out", "t"],
    )  # fmt: skip
    rr.main()
    (row,) = saved["results"]
    assert row["dataset"] == "toy" and row["depth"] == 5 and row["pairs"] == 30
    # depth 5 leaves the relevant document out of every list
    assert row["first_stage_ndcg@10"] == 0.0 and row["ndcg@10"] == 0.0
    assert row["delta_ndcg10_points"] == pytest.approx(-20.0)
    assert len(row["model_sha256"]) == 64 and len(row["hits_sha256"]) == 64
    raw = json.loads(
        __import__("gzip").decompress((tmp_path / "results" / "t_raw.json.gz").read_bytes())
    )
    assert set(raw["toy"]) == set(qs) and all(len(v) == 5 for v in raw["toy"].values())
