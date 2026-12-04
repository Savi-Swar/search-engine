"""Train a SPLADE model on MS MARCO triples (on this Mac or a Kaggle T4).

    uv run python -m search_engine.bench.train_splade \\
        --triples data/msmarco/triplet.parquet --base distilbert/distilbert-base-uncased \\
        --steps 20000 --batch 32 --out data/models/splade-distilbert

``--triples`` is a parquet of ``(query, positive, negative)`` texts (the
``triplet`` subset of ``sentence-transformers/msmarco-bm25``: BM25 hard
negatives). Each step encodes ``batch`` queries and ``2 * batch`` passages,
scores every query against every passage in the batch (InfoNCE), and adds the
FLOPS regulariser on both sides with weights that ramp up quadratically over
``--reg-warmup`` steps. Checkpoints go to ``--out`` every ``--save-every``
steps and at the end; ``results/splade_train.json`` records the loss curve,
mean non-zero terms per query and per passage, and throughput.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from search_engine.bench.util import machine, save
from search_engine.pins import DISTILBERT, MSMARCO_TRIPLETS
from search_engine.splade import Splade, contrastive_loss, flops, ramp


def load_triples(path: Path, limit: int | None, seed: int) -> list[tuple[str, str, str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    cols = table.column_names
    q, p, n = (cols.index(c) for c in ("query", "positive", "negative"))
    rows = list(
        zip(
            table.column(q).to_pylist(),
            table.column(p).to_pylist(),
            table.column(n).to_pylist(),
            strict=True,
        )
    )
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", type=Path, default=Path(MSMARCO_TRIPLETS["local"]))
    ap.add_argument("--base", default=DISTILBERT["repo"])
    ap.add_argument("--out", type=Path, default=Path("data/models/splade-distilbert"))
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=1000, help="learning-rate warmup steps")
    ap.add_argument("--lambda-q", type=float, default=5e-4)
    ap.add_argument("--lambda-d", type=float, default=3e-4)
    ap.add_argument("--reg-warmup", type=int, default=5000)
    ap.add_argument("--q-len", type=int, default=32)
    ap.add_argument("--d-len", type=int, default=128)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-hours", type=float, default=None, help="stop (and save) after this")
    ap.add_argument("--amp", action="store_true", help="float16 autocast + loss scaling (CUDA)")
    args = ap.parse_args()

    import torch

    torch.manual_seed(args.seed)
    info = machine()
    triples = load_triples(args.triples, args.steps * args.batch, args.seed)
    model = Splade(args.base, max_length=args.d_len, amp=args.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp)
    model.model.train()
    opt = torch.optim.AdamW(model.model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        frac = (step - args.warmup) / max(1, args.steps - args.warmup)
        return max(0.0, 1.0 - frac)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log: list[dict] = []
    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    step = 0
    window: list[float] = []
    for step in range(args.steps):
        chunk = triples[step * args.batch : (step + 1) * args.batch]
        if len(chunk) < args.batch:
            break
        qs, ps, ns = zip(*chunk, strict=True)
        q = model.forward(qs, args.q_len)
        d = model.forward(list(ps) + list(ns), args.d_len)
        rank_loss = contrastive_loss(q, d)
        w = ramp(step, args.reg_warmup)
        reg = w * (args.lambda_q * flops(q) + args.lambda_d * flops(d))
        loss = rank_loss + reg
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
        scaler.step(opt)  # skipped if loss scaling overflowed
        scaler.update()
        sched.step()
        window.append(rank_loss.item())
        if (step + 1) % args.log_every == 0:
            with torch.no_grad():
                row = {
                    "step": step + 1,
                    "rank_loss": sum(window) / len(window),
                    "flops_q": flops(q).item(),
                    "flops_d": flops(d).item(),
                    "nnz_q": (q > 0).sum(dim=1).float().mean().item(),
                    "nnz_d": (d > 0).sum(dim=1).float().mean().item(),
                    "lr": sched.get_last_lr()[0],
                    "elapsed_s": time.perf_counter() - t0,
                }
            window = []
            log.append(row)
            print(json.dumps(row), flush=True)
            if not math.isfinite(row["rank_loss"]):
                raise SystemExit("loss is not finite; stopping")
        if (step + 1) % args.save_every == 0:
            model.model.save_pretrained(args.out)
            model.tokenizer.save_pretrained(args.out)
        if args.max_hours and time.perf_counter() - t0 > args.max_hours * 3600:
            print(f"time limit reached at step {step + 1}", flush=True)
            break
    model.model.save_pretrained(args.out)
    model.tokenizer.save_pretrained(args.out)
    elapsed = time.perf_counter() - t0
    steps_done = step + 1
    payload = {
        "machine": info,
        "device": model.device,
        "amp_float16": model.amp,
        "base": args.base,
        "base_revision": DISTILBERT["revision"] if args.base == DISTILBERT["repo"] else None,
        "triples": str(args.triples),
        "triples_source": MSMARCO_TRIPLETS
        if args.triples == Path(MSMARCO_TRIPLETS["local"])
        else None,
        "steps": steps_done,
        "batch": args.batch,
        "lr": args.lr,
        "lambda_q": args.lambda_q,
        "lambda_d": args.lambda_d,
        "reg_warmup": args.reg_warmup,
        "q_len": args.q_len,
        "d_len": args.d_len,
        "seconds": elapsed,
        "triples_per_s": steps_done * args.batch / elapsed,
        "checkpoint": str(args.out),
        "log": log,
    }
    print(f"wrote {save('splade_train', payload)}")


if __name__ == "__main__":
    main()
