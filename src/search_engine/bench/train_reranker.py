"""Train our own cross-encoder reranker on MS MARCO by distillation.

    uv run python -m search_engine.bench.train_reranker --fetch-distil --distil data/msmarco-margin
    uv run python -m search_engine.bench.train_reranker --distil data/msmarco-margin \\
        --steps 30000 --amp --out data/models/reranker --name reranker_train

The model is a pinned base checkpoint (``--base``, MiniLM-L12-H384 by
default, which has no relevance training) with a one-logit head. Each step
takes ``--batch`` rows of the pinned ``MSMARCO_MARGIN_MSE`` data (a query, a
positive and a negative passage, and a BERT cross-encoder ensemble's score
margin between the two), scores both pairs ``[CLS] query [SEP] passage``
truncated to ``--max-len`` tokens, and fits the margin with MarginMSE
(Hofstaetter et al.): the loss is ``(s(q, p) - s(q, n) - margin)^2``. AdamW,
linear warmup over ``--warmup`` of the steps, then linear decay to zero at
the last step, so the schedule always ends where it should; float16 autocast
with ``--amp``.

``--probe N`` times N steps and exits: ``results/<name>.json`` then holds the
measured steps per second, which the Kaggle kernel uses to size the real run.

``results/<name>.json`` is rewritten every ``--log-every`` steps (loss curve,
steps per second, settings, pins) and at the end, with the saved weights'
sha256; the model is saved every ``--save-every`` steps and at the end. MS
MARCO text never leaves the run: the results hold settings, losses and times.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import time
from pathlib import Path
from typing import Any

from search_engine.bench.train_splade import fetch_margin_data, load_margin_triples
from search_engine.bench.util import machine, save
from search_engine.pins import MINILM_L12, MSMARCO_MARGIN_MSE, revision_for


def lr_at(step: int, steps: int, warmup: int, peak: float) -> float:
    """Linear warmup to ``peak`` over ``warmup`` steps, then linear decay to
    zero at ``steps`` (step counted from 0)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * max(0.0, (steps - step) / max(1, steps - warmup))


def margin_mse(pos: Any, neg: Any, margin: Any) -> Any:
    """MarginMSE: mean of ``(pos - neg - margin)^2``."""
    return ((pos - neg - margin) ** 2).mean()


def weights_sha256(model_dir: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(model_dir.glob("*.safetensors")) or sorted(model_dir.glob("*.bin")):
        h.update(f.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--distil", type=Path, required=True, help="pinned margin data directory")
    ap.add_argument("--fetch-distil", action="store_true", help="download and check it, then stop")
    ap.add_argument("--base", default=MINILM_L12["repo"])
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--probe", type=int, default=0, help="time this many steps and stop")
    ap.add_argument("--batch", type=int, default=32, help="margin rows per step (2x pairs)")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of the steps")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--out", type=Path, default=Path("data/models/reranker"))
    ap.add_argument("--name", default="reranker_train")
    a = ap.parse_args()
    if a.fetch_distil:
        fetch_margin_data(a.distil)
        return
    # a pinned repo id, or a local checkpoint directory (tests); the results
    # record which
    rev = revision_for(a.base)
    if rev is None and not Path(a.base).is_dir():
        raise SystemExit(f"--base {a.base} is not a pinned repo (search_engine/pins.py)")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from search_engine.splade import device

    dev = a.device or device()
    amp = a.amp and dev == "cuda"
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    steps = a.probe or a.steps
    t_load = time.perf_counter()
    rows = load_margin_triples(a.distil, steps * a.batch, a.seed)
    if len(rows) < steps * a.batch:
        raise SystemExit(f"{len(rows)} rows for {steps} steps of {a.batch}")
    load_s = time.perf_counter() - t_load
    tok = AutoTokenizer.from_pretrained(a.base, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, revision=rev, num_labels=1)
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    warmup = max(1, int(a.warmup * steps))
    log: list[dict[str, float]] = []
    payload: dict[str, Any] = {
        "base": a.base,
        "base_revision": rev or "local directory",
        "data": {"repo": MSMARCO_MARGIN_MSE["repo"], "revision": MSMARCO_MARGIN_MSE["revision"]},
        "loss": "margin_mse",
        "settings": {
            "steps": steps,
            "probe": bool(a.probe),
            "batch": a.batch,
            "pairs_per_step": 2 * a.batch,
            "max_len": a.max_len,
            "lr": a.lr,
            "warmup_steps": warmup,
            "seed": a.seed,
            "amp_float16": amp,
            "device": dev,
        },
        "rows_sampled": len(rows),
        "data_load_s": load_s,
        "machine": machine(),
        "log": log,
    }
    if dev == "cuda":
        payload["gpu"] = torch.cuda.get_device_name(0)

    def write(done: int, elapsed: float) -> None:
        payload["steps_done"] = done
        payload["train_s"] = elapsed
        payload["steps_per_s"] = done / elapsed if elapsed > 0 else None
        if dev == "cuda":
            payload["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        save(a.name, payload)

    def checkpoint() -> str:
        a.out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(a.out)
        tok.save_pretrained(a.out)
        return weights_sha256(a.out)

    t0 = time.perf_counter()
    window: list[float] = []
    for step in range(steps):
        batch = rows[step * a.batch : (step + 1) * a.batch]
        qs = [r[0] for r in batch]
        enc = tok(
            qs + qs,
            [r[1] for r in batch] + [r[2] for r in batch],
            truncation="only_second",
            max_length=a.max_len,
            padding=True,
            return_tensors="pt",
        ).to(dev)
        margin = torch.tensor([r[3] for r in batch], device=dev, dtype=torch.float32)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, warmup, a.lr)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(**enc).logits.squeeze(-1)
        s = logits.float()
        loss = margin_mse(s[: len(batch)], s[len(batch) :], margin)
        if not math.isfinite(loss.item()):
            raise SystemExit(f"loss is {loss.item()} at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        window.append(loss.item())
        done = step + 1
        if done % a.log_every == 0 or done == steps:
            elapsed = time.perf_counter() - t0
            log.append(
                {
                    "step": done,
                    "loss": sum(window) / len(window),
                    "lr": opt.param_groups[0]["lr"],
                    "elapsed_s": elapsed,
                }
            )
            window.clear()
            print(f"step {done}/{steps} loss {log[-1]['loss']:.3f} {done / elapsed:.2f} steps/s",
                  flush=True)  # fmt: skip
            write(done, elapsed)
        if not a.probe and done % a.save_every == 0 and done < steps:
            payload["checkpoint_step"] = done
            payload["checkpoint_sha256"] = checkpoint()
            write(done, time.perf_counter() - t0)
    elapsed = time.perf_counter() - t0
    if not a.probe:
        payload["model_sha256"] = checkpoint()
        payload["model_dir"] = str(a.out)
    write(steps, elapsed)


if __name__ == "__main__":
    main()
