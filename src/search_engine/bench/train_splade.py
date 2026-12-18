"""Train a SPLADE model on MS MARCO triples (on this Mac or a Kaggle T4).

    uv run python -m search_engine.bench.train_splade \\
        --triples data/msmarco/triplet.parquet --base distilbert/distilbert-base-uncased \\
        --steps 20000 --batch 32 --out data/models/splade-distilbert

A checkpoint also holds ``train_state.pt``: the step reached, the optimiser,
learning-rate schedule and loss scaler states, the random number generators'
states and the loss log. ``--resume DIR`` continues from such a checkpoint with
the same settings (refused otherwise, ``RESUME_KEYS``): the same sample of
training rows in the same order, the schedule where it stopped, so a session
that was stopped or killed loses at most ``--save-every`` steps. On a CPU a
resumed run ends with the same weights as one run straight through (tested).
``--stop-at N`` saves and stops after step N, to end a session cleanly.

``--triples`` is a parquet of ``(query, positive, negative)`` texts (the
``triplet`` subset of ``sentence-transformers/msmarco-bm25``: BM25 hard
negatives). Each step encodes ``batch`` queries and ``2 * batch`` passages,
scores every query against every passage in the batch (InfoNCE), and adds the
FLOPS regulariser on both sides with weights that ramp up quadratically over
``--reg-warmup`` steps. Checkpoints go to ``--out`` every ``--save-every``
steps and at the end.

``--distil DIR`` trains by distillation instead: rows of the pinned
``MSMARCO_MARGIN_MSE`` data (query and passage ids with a cross-encoder
ensemble's score margin) are sampled, only the passages they name are read from
the corpus shards, and the loss is MarginMSE plus ``--inbatch-weight`` times
the in-batch InfoNCE above.

``results/splade_train.json`` records the loss used, the loss curve, mean
non-zero terms per query and per passage, and throughput. A run that has less
data than ``steps * batch`` stops before training, so the learning-rate
schedule always decays to zero at the last step.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from search_engine.bench.util import machine, save
from search_engine.pins import DISTILBERT, MSMARCO_MARGIN_MSE, MSMARCO_TRIPLETS, revision_for
from search_engine.splade import Splade, contrastive_loss, flops, margin_mse_loss, ramp

STATE_FILE = "train_state.pt"
# settings a resumed run must share with the run it continues
RESUME_KEYS = (
    "base",
    "steps",
    "batch",
    "lr",
    "warmup",
    "lambda_q",
    "lambda_d",
    "reg_warmup",
    "q_len",
    "d_len",
    "seed",
    "distil",
    "triples",
    "inbatch_weight",
    "amp",
    "grad_checkpoint",
)


def resume_config(args) -> dict:
    return {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k in RESUME_KEYS
    }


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


def fetch_margin_data(root: Path) -> None:
    """Download the pinned ``MSMARCO_MARGIN_MSE`` files into ``root`` and check
    each against its pinned sha256; a mismatch stops before any training."""
    import hashlib

    from huggingface_hub import hf_hub_download

    for name, want in sorted(MSMARCO_MARGIN_MSE["files"].items()):
        path = Path(
            hf_hub_download(
                MSMARCO_MARGIN_MSE["repo"],
                name,
                revision=MSMARCO_MARGIN_MSE["revision"],
                repo_type="dataset",
                local_dir=root,
            )
        )
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != want:
            raise SystemExit(f"{name}: sha256 {h.hexdigest()} is not the pinned {want}")
        print(f"ok {name}", flush=True)


def load_margin_triples(root: Path, n: int, seed: int) -> list[tuple[str, str, str, float]]:
    """``n`` random ``(query, positive, negative, teacher margin)`` rows of the
    MarginMSE data under ``root`` (the pinned file layout), with texts joined in
    from the query and corpus shards. Only the passages the sample names are
    kept in memory."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    files = sorted(MSMARCO_MARGIN_MSE["files"])
    margins = pa.concat_tables(
        [pq.read_table(root / f) for f in files if f.startswith("bert-ensemble-margin-mse/")]
    )
    pick = np.random.default_rng(seed).choice(
        margins.num_rows, size=min(n, margins.num_rows), replace=False
    )
    rows = margins.take(pa.array(pick))
    qids = rows.column("query_id").to_pylist()
    pids = rows.column("positive_id").to_pylist()
    nids = rows.column("negative_id").to_pylist()
    scores = rows.column("score").to_pylist()

    def texts(prefix: str, id_col: str, text_col: str, wanted: set[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        keep = pa.array(sorted(wanted))
        for f in (f for f in files if f.startswith(prefix)):
            t = pq.read_table(root / f, columns=[id_col, text_col])
            t = t.filter(pc.is_in(t.column(id_col), value_set=keep))
            out.update(
                zip(t.column(id_col).to_pylist(), t.column(text_col).to_pylist(), strict=True)
            )
        return out

    queries = texts("queries/", "query_id", "query", set(qids))
    passages = texts("corpus/", "passage_id", "passage", set(pids) | set(nids))
    missing = (set(qids) - queries.keys()) | ((set(pids) | set(nids)) - passages.keys())
    if missing:
        raise SystemExit(
            f"{len(missing)} ids of the margin data have no text, e.g. {sorted(missing)[:3]}"
        )
    return [
        (queries[q], passages[p], passages[ng], s)
        for q, p, ng, s in zip(qids, pids, nids, scores, strict=True)
    ]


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
    ap.add_argument("--resume", type=Path, default=None, help="a checkpoint with train_state.pt")
    ap.add_argument("--stop-at", type=int, default=None, help="save and stop after this step")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best there is)")
    ap.add_argument("--amp", action="store_true", help="float16 autocast + loss scaling (CUDA)")
    ap.add_argument("--distil", type=Path, default=None, help="MarginMSE data root (see doc)")
    ap.add_argument("--inbatch-weight", type=float, default=0.0, help="with --distil")
    ap.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="recompute encoder activations in the backward pass: same maths, less memory",
    )
    ap.add_argument(
        "--fetch-distil", action="store_true", help="download and check the --distil data, exit"
    )
    args = ap.parse_args()
    if args.fetch_distil:
        if not args.distil:
            ap.error("--fetch-distil needs --distil DIR")
        fetch_margin_data(args.distil)
        return

    import torch

    torch.manual_seed(args.seed)
    info = machine()
    if args.distil:
        triples = load_margin_triples(args.distil, args.steps * args.batch, args.seed)
    else:
        triples = [
            (*t, 0.0) for t in load_triples(args.triples, args.steps * args.batch, args.seed)
        ]
    if len(triples) < args.steps * args.batch:
        # the schedule decays to zero at --steps; with less data it would be cut off
        raise SystemExit(f"{len(triples)} training rows for {args.steps} x {args.batch}")
    state = None
    if args.resume:
        state = torch.load(args.resume / STATE_FILE, map_location="cpu", weights_only=False)
        want = resume_config(args)
        if state["config"] != want:
            diff = {
                k: (state["config"].get(k), v)
                for k, v in want.items()
                if state["config"].get(k) != v
            }
            raise SystemExit(f"--resume {args.resume}: settings differ {diff}")
    model = Splade(
        str(args.resume or args.base), dev=args.device, max_length=args.d_len, amp=args.amp
    )
    scaler = torch.amp.GradScaler("cuda", enabled=model.amp)
    if args.grad_checkpoint:
        # non-reentrant checkpointing replays dropout with the saved RNG state
        model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.model.train()
    opt = torch.optim.AdamW(model.model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        frac = (step - args.warmup) / max(1, args.steps - args.warmup)
        return max(0.0, 1.0 - frac)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log: list[dict] = []
    start, before_s, sessions = 0, 0.0, []
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") is not None and model.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if state.get("mps_rng") is not None and model.device == "mps":
            torch.mps.set_rng_state(state["mps_rng"])
        start, before_s = state["step"], state["seconds"]
        log, sessions = state["log"], state["sessions"]
        print(f"resumed at step {start} from {args.resume}", flush=True)
    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)

    def checkpoint(done: int) -> None:
        model.model.save_pretrained(args.out)
        model.tokenizer.save_pretrained(args.out)
        now = time.perf_counter() - t0
        tmp = args.out / (STATE_FILE + ".tmp")
        torch.save(
            {
                "config": resume_config(args),
                "step": done,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if model.device == "cuda" else None,
                "mps_rng": torch.mps.get_rng_state() if model.device == "mps" else None,
                "seconds": before_s + now,
                "log": log,
                "sessions": [*sessions, {"from_step": start, "to_step": done, "seconds": now}],
            },
            tmp,
        )
        tmp.replace(args.out / STATE_FILE)  # a kill mid-write leaves the last good state

    step = start - 1
    window: list[float] = []
    for step in range(start, args.steps):
        chunk = triples[step * args.batch : (step + 1) * args.batch]
        if len(chunk) < args.batch:
            break
        qs, ps, ns, ms = zip(*chunk, strict=True)
        q = model.forward(qs, args.q_len)
        d = model.forward(list(ps) + list(ns), args.d_len)
        if args.distil:
            teacher = torch.tensor(ms, device=q.device)
            rank_loss = margin_mse_loss(q.float(), d.float(), teacher)
            if args.inbatch_weight:
                rank_loss = rank_loss + args.inbatch_weight * contrastive_loss(q, d)
        else:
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
            checkpoint(step + 1)
        if args.stop_at and step + 1 >= args.stop_at:
            print(f"stopped at step {step + 1} (--stop-at)", flush=True)
            break
        if args.max_hours and time.perf_counter() - t0 > args.max_hours * 3600:
            print(f"time limit reached at step {step + 1}", flush=True)
            break
    steps_done = step + 1
    checkpoint(steps_done)
    session_s = time.perf_counter() - t0
    elapsed = before_s + session_s
    payload = {
        "machine": info,
        "device": model.device,
        "amp_float16": model.amp,
        "base": args.base,
        "base_revision": revision_for(args.base),
        "loss": "margin_mse" if args.distil else "infonce",
        "inbatch_weight": args.inbatch_weight if args.distil else None,
        "triples": str(args.distil or args.triples),
        "triples_source": (
            {k: MSMARCO_MARGIN_MSE[k] for k in ("repo", "revision")}
            if args.distil
            else MSMARCO_TRIPLETS
            if args.triples == Path(MSMARCO_TRIPLETS["local"])
            else None
        ),
        "steps": steps_done,
        "batch": args.batch,
        "lr": args.lr,
        "lambda_q": args.lambda_q,
        "lambda_d": args.lambda_d,
        "reg_warmup": args.reg_warmup,
        "q_len": args.q_len,
        "d_len": args.d_len,
        "warmup": args.warmup,
        "grad_checkpoint": args.grad_checkpoint,
        "seconds": elapsed,
        "triples_per_s": steps_done * args.batch / elapsed,
        "steps_planned": args.steps,
        "resumed_from": str(args.resume) if args.resume else None,
        "sessions": [*sessions, {"from_step": start, "to_step": steps_done, "seconds": session_s}],
        "checkpoint": str(args.out),
        "log": log,
    }
    print(f"wrote {save('splade_train', payload)}")


if __name__ == "__main__":
    main()
