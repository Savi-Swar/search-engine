"""Learned sparse retrieval (SPLADE-style), trained here.

A masked-language-model head maps every input token to a score per vocabulary
term; SPLADE turns those into one sparse vector per text with
``w_j = max_i log(1 + relu(logit_ij))`` (max pooling over tokens ``i``), so a
document is expanded with terms it does not contain and a query is weighted
term by term. Relevance is the dot product of two such vectors, which an
inverted index over vocabulary terms evaluates exactly: an impact index rather
than BM25's term-frequency formula.

Training (``bench/train_splade.py``) uses MS MARCO triples: an InfoNCE loss
over the positive, a BM25 hard negative and every other passage in the batch,
plus the FLOPS regulariser (Paria et al., 2020) on queries and documents,
which pushes the expected number of shared non-zero terms down so the index
stays sparse. The weights ramp up quadratically over the first steps, as in
the SPLADE papers.

Everything here runs on MPS, CPU or a CUDA GPU (the free Kaggle T4, where
``amp=True`` runs the encoder in float16); no paid service is involved.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass
class SparseBatch:
    """Row ``i`` holds the non-zero (term id, weight) pairs of text ``i``."""

    indices: list[np.ndarray]  # int32 term ids
    values: list[np.ndarray]  # float32 weights


def device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Splade:
    def __init__(
        self, name_or_path: str, dev: str | None = None, max_length: int = 256, amp: bool = False
    ) -> None:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.device = dev or device()
        from search_engine.pins import revision_for

        rev = revision_for(name_or_path)  # None for a local checkpoint directory
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path, revision=rev)
        self.model = AutoModelForMaskedLM.from_pretrained(name_or_path, revision=rev).to(
            self.device
        )
        self.max_length = max_length
        # float16 autocast, on CUDA only (MPS and CPU keep float32)
        self.amp = amp and self.device == "cuda"
        self.vocab = {i: t for t, i in self.tokenizer.get_vocab().items()}

    def forward(self, texts: Sequence[str], max_length: int | None = None):
        """Dense (batch, vocab) SPLADE activations, with gradients."""
        torch = self.torch
        enc = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length or self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            logits = self.model(**enc).logits  # (batch, seq, vocab)
        act = torch.log1p(torch.relu(logits.float())) * enc["attention_mask"].unsqueeze(-1)
        return act.max(dim=1).values

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        max_length: int | None = None,
        top_k: int | None = None,
    ) -> SparseBatch:
        """Sparse vectors without gradients, in the order of ``texts``.
        ``top_k`` keeps the largest weights per text (a document-side pruning
        knob; None keeps all).

        Texts are batched by token length, so a batch pads to a length close
        to its own texts' rather than to the longest text among 32 or 64 taken
        in corpus order; padded positions are masked, so each text's vector
        does not depend on its batch beyond float rounding."""
        torch = self.torch
        self.model.eval()
        texts = list(texts)
        lengths = [
            len(x)
            for x in self.tokenizer(
                texts, truncation=True, max_length=max_length or self.max_length
            )["input_ids"]
        ]
        order = sorted(range(len(texts)), key=lambda i: lengths[i])
        texts = [texts[i] for i in order]
        idx_out: list[np.ndarray] = []
        val_out: list[np.ndarray] = []
        with torch.inference_mode():
            for s in range(0, len(texts), batch_size):
                dense = self.forward(texts[s : s + batch_size], max_length).float()
                if top_k:
                    vals, ids = dense.topk(min(top_k, dense.shape[1]), dim=1)
                    vals, ids = vals.cpu().numpy(), ids.cpu().numpy()
                    for v, i in zip(vals, ids, strict=True):
                        keep = v > 0
                        idx_out.append(i[keep].astype(np.int32))
                        val_out.append(v[keep].astype(np.float32))
                else:
                    d = dense.cpu().numpy()
                    for row in d:
                        nz = np.flatnonzero(row)
                        idx_out.append(nz.astype(np.int32))
                        val_out.append(row[nz].astype(np.float32))
        back = [0] * len(order)
        for pos, i in enumerate(order):
            back[i] = pos
        return SparseBatch([idx_out[p] for p in back], [val_out[p] for p in back])

    def terms(self, vec: tuple[np.ndarray, np.ndarray], n: int = 20) -> list[tuple[str, float]]:
        """The ``n`` heaviest terms of one encoded text, for inspection."""
        ids, vals = vec
        order = np.argsort(-vals)[:n]
        return [(self.vocab[int(ids[o])], float(vals[o])) for o in order]


def flops(act) -> object:
    """FLOPS regulariser: sum over terms of the squared mean activation."""
    return (act.abs().mean(dim=0) ** 2).sum()


def ramp(step: int, warmup: int) -> float:
    """Quadratic ramp from 0 to 1 over ``warmup`` steps."""
    return 1.0 if warmup <= 0 or step >= warmup else (step / warmup) ** 2


def contrastive_loss(q, docs, temperature: float = 1.0):
    """InfoNCE with in-batch negatives. ``docs`` stacks the positives
    (rows 0..B-1) and the hard negatives (rows B..2B-1); query ``i``'s target
    is row ``i``."""
    import torch

    scores = q @ docs.T / temperature  # (B, 2B)
    target = torch.arange(q.shape[0], device=q.device)
    return torch.nn.functional.cross_entropy(scores, target)


def margin_mse_loss(q, docs, margins):
    """MarginMSE distillation (Hofstaetter et al. 2020): the student's score
    margin ``q.pos - q.neg`` regressed onto the teacher's. ``docs`` stacks the
    positives (rows 0..B-1) and the negatives (rows B..2B-1), as for
    ``contrastive_loss``; ``margins`` is the teacher's margin per query."""
    import torch

    b = q.shape[0]
    student = (q * docs[:b]).sum(dim=1) - (q * docs[b:]).sum(dim=1)
    return torch.nn.functional.mse_loss(student, margins.to(student.dtype))


class SparseIndex:
    """Exact dot-product search over sparse vectors (an impact-ordered
    inverted index is the serving form; for evaluation a CSR matrix product is
    exact and fast enough)."""

    def __init__(self, ids: list[str], batch: SparseBatch, vocab_size: int) -> None:
        from scipy.sparse import csr_matrix

        self.ids = ids
        indptr = np.zeros(len(batch.indices) + 1, dtype=np.int64)
        indptr[1:] = np.cumsum([len(x) for x in batch.indices])
        data = np.concatenate(batch.values) if batch.values else np.zeros(0, np.float32)
        cols = np.concatenate(batch.indices) if batch.indices else np.zeros(0, np.int32)
        self.matrix = csr_matrix((data, cols, indptr), shape=(len(ids), vocab_size))
        self.matrix_t = self.matrix.T.tocsr()  # term -> docs: the inverted index

    @property
    def postings(self) -> int:
        return int(self.matrix.nnz)

    def search(self, queries: SparseBatch, k: int = 100) -> list[list[tuple[str, float]]]:
        from scipy.sparse import csr_matrix

        n = len(queries.indices)
        indptr = np.zeros(n + 1, dtype=np.int64)
        indptr[1:] = np.cumsum([len(x) for x in queries.indices])
        qm = csr_matrix(
            (np.concatenate(queries.values), np.concatenate(queries.indices), indptr),
            shape=(n, self.matrix.shape[1]),
        )
        out = []
        for r in range(n):
            scores = (qm[r] @ self.matrix_t).toarray().ravel()
            if not scores.any():
                out.append([])
                continue
            top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
            top = top[np.argsort(-scores[top])]
            out.append([(self.ids[i], float(scores[i])) for i in top if scores[i] > 0])
        return out
