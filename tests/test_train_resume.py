"""A resumed SPLADE training run ends where one run straight through does."""

from __future__ import annotations

import sys

import pytest


def tiny_base(path):
    """A random two-layer BERT with a 60-word vocabulary, saved like a real
    checkpoint (no download)."""
    transformers = pytest.importorskip("transformers")
    import torch

    words = [f"w{i}" for i in range(55)]
    path.mkdir(parents=True, exist_ok=True)
    (path / "vocab.txt").write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]) + "\n"
    )
    transformers.BertTokenizerFast(str(path / "vocab.txt")).save_pretrained(path)
    torch.manual_seed(0)
    cfg = transformers.BertConfig(
        vocab_size=60,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    transformers.BertForMaskedLM(cfg).save_pretrained(path)
    return words


def triples(path, words, n: int = 64) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [
        (
            " ".join(words[(i + j) % 55] for j in range(3)),
            " ".join(words[(i + j) % 55] for j in range(8)),
            " ".join(words[(i * 7 + j) % 55] for j in range(8)),
        )
        for i in range(n)
    ]
    q, p, ng = zip(*rows, strict=True)
    pq.write_table(pa.table({"query": list(q), "positive": list(p), "negative": list(ng)}), path)


def run(monkeypatch, *args: str) -> dict:
    import torch

    from search_engine.bench import train_splade

    # one thread: a multi-threaded CPU backward adds floats in a varying order,
    # so two runs straight through would differ in the last bits
    torch.set_num_threads(1)

    saved: dict = {}
    monkeypatch.setattr(train_splade, "save", lambda name, payload: saved.update(payload) or name)
    monkeypatch.setattr(train_splade, "machine", lambda: {})
    monkeypatch.setattr(sys, "argv", ["train_splade", *args])
    train_splade.main()
    return saved


def weights(path):
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


def common(base, data, out) -> list[str]:
    return [
        "--base", str(base), "--triples", str(data), "--out", str(out),
        "--steps", "6", "--batch", "4", "--warmup", "2", "--reg-warmup", "3",
        "--q-len", "8", "--d-len", "16", "--save-every", "2", "--log-every", "1",
        "--device", "cpu",  # MPS and CUDA kernels need not repeat to the bit
    ]  # fmt: skip


def test_a_resumed_run_ends_with_the_same_weights_and_log(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    import torch

    words = tiny_base(tmp_path / "base")
    triples(tmp_path / "t.parquet", words)
    straight = run(monkeypatch, *common(tmp_path / "base", tmp_path / "t.parquet", tmp_path / "a"))
    first = run(
        monkeypatch,
        *common(tmp_path / "base", tmp_path / "t.parquet", tmp_path / "b"),
        "--stop-at", "3",
    )  # fmt: skip
    assert first["steps"] == 3 and first["steps_planned"] == 6
    second = run(
        monkeypatch,
        *common(tmp_path / "base", tmp_path / "t.parquet", tmp_path / "b"),
        "--resume", str(tmp_path / "b"),
    )  # fmt: skip
    assert second["steps"] == 6 and second["resumed_from"] == str(tmp_path / "b")
    assert [(s["from_step"], s["to_step"]) for s in second["sessions"]] == [(0, 3), (3, 6)]
    wa, wb = weights(tmp_path / "a"), weights(tmp_path / "b")
    assert wa.keys() == wb.keys()
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
    drop = ("elapsed_s",)
    strip = lambda log: [{k: v for k, v in r.items() if k not in drop} for r in log]  # noqa: E731
    assert strip(second["log"]) == strip(straight["log"])
    assert [r["step"] for r in second["log"]] == [1, 2, 3, 4, 5, 6]


def test_a_resume_with_other_settings_is_refused(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    words = tiny_base(tmp_path / "base")
    triples(tmp_path / "t.parquet", words)
    run(
        monkeypatch,
        *common(tmp_path / "base", tmp_path / "t.parquet", tmp_path / "b"),
        "--stop-at", "2",
    )  # fmt: skip
    args = common(tmp_path / "base", tmp_path / "t.parquet", tmp_path / "b")
    args[args.index("--d-len") + 1] = "12"
    with pytest.raises(SystemExit, match=r"settings differ.*d_len"):
        run(monkeypatch, *args, "--resume", str(tmp_path / "b"))


def test_the_state_on_disk_is_the_last_saved_step(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    import torch

    from search_engine.bench.train_splade import STATE_FILE

    words = tiny_base(tmp_path / "base")
    triples(tmp_path / "t.parquet", words)
    run(
        monkeypatch,
        *common(tmp_path / "base", tmp_path / "t.parquet", tmp_path / "b"),
        "--stop-at", "5",
    )  # fmt: skip
    state = torch.load(tmp_path / "b" / STATE_FILE, weights_only=False)
    assert state["step"] == 5 and not (tmp_path / "b" / (STATE_FILE + ".tmp")).exists()
    assert state["sched"]["last_epoch"] == 5
