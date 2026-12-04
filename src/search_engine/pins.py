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
# The arXiv abstracts every arXiv benchmark reads (data/arxiv/train-<i>.parquet
# locally): Hugging Face's parquet conversion of gfissore/arxiv-abstracts-2021,
# by commit, with each shard's sha256 (its LFS oid on the Hub). Sizes match
# the local copies byte for byte.
ARXIV_ABSTRACTS = {
    "repo": "gfissore/arxiv-abstracts-2021",
    "revision": "10df401955c2ddb44d20d6cf8f707d95a6a3218f",  # refs/convert/parquet
    "files": {
        "default/train/0000.parquet": (
            "4856e74b949a04ca105078faff9bb8fcb6e6e85a9fb8709f39d66edacec1238d"
        ),
        "default/train/0001.parquet": (
            "af91f8cf7081c7d29873fdf3b1d9e394db089d4b5575a542341ddd88a9bc233c"
        ),
        "default/train/0002.parquet": (
            "45b6fd86aed49f956bae18be5f590dc2d4485d6ad4489cd654e7bd916da14b20"
        ),
        "default/train/0003.parquet": (
            "abf5cebdd8191119157ed3f6f3a0435a121cd92743824dc5c2b658ee9b935405"
        ),
        "default/train/0004.parquet": (
            "6d7647fe99a152f060afe483ed181f645c4e6358a1f0005c2a599c987b566560"
        ),
    },
}

# The answer model of the 200-question eval, by the digest of the copy the
# local runs used; the Kaggle kernel refuses to run if its pull differs.
OLLAMA_ANSWER = {
    "model": "qwen2.5:7b-instruct",
    "digest": "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",
}
# The second judge (a different model family), by the digest the Kaggle run
# pulled (results/answer_eval_7b_judge_llama8b.json, machine.run_env).
OLLAMA_JUDGE = {
    "model": "llama3.1:8b",
    "digest": "46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e",
}


def revision_for(name: str) -> str | None:
    """The pinned revision of a Hugging Face repo id, if it is one we pin."""
    for pin in (DISTILBERT, CROSS_ENCODER):
        if pin["repo"] == name:
            return pin["revision"]
    return None
