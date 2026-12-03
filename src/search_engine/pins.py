"""Pinned revisions of every downloaded dataset and model, so runs can be
reproduced. Results files record the pin they used. Weights and data stay in
the Hugging Face cache, the Ollama store or gitignored ``data/``."""

MSMARCO_TRIPLETS = {
    "repo": "sentence-transformers/msmarco-bm25",
    "revision": "ce8a493a65af5e872c3c92f72a89e2e99e175f02",
    "file": "triplet/train-00000-of-00001.parquet",
    "local": "data/msmarco/triplet/train-00000-of-00001.parquet",
}
DISTILBERT = {
    "repo": "distilbert/distilbert-base-uncased",
    "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
}
CROSS_ENCODER = {
    "repo": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}
# Ollama models by tag; the manifest digest is recorded once pulled.
OLLAMA_JUDGE = {"model": "llama3.1:8b", "digest": None}


def revision_for(name: str) -> str | None:
    """The pinned revision of a Hugging Face repo id, if it is one we pin."""
    for pin in (DISTILBERT, CROSS_ENCODER):
        if pin["repo"] == name:
            return pin["revision"]
    return None
