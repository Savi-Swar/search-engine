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
# The base of our own cross-encoder reranker (bench/train_reranker.py):
# MiniLM-L12-H384 (Wang et al., 2020), a distilled BERT with no relevance
# training, the base the published MS MARCO MiniLM cross-encoders started from.
MINILM_L12 = {
    "repo": "microsoft/MiniLM-L12-H384-uncased",
    "revision": "44acabbec0ef496f6dbc93adadea57f376b7c0ec",
}
# A base-size model for the larger cross-encoder (the rerank13 row's fallback):
# ELECTRA-base's discriminator (Clark et al., 2020), no relevance training; the
# shape of BERT-base (12 layers, 768 wide, 3,072 feed-forward), three to four
# times MiniLM-L12-H384's compute a token. Ships only pytorch_model.bin.
ELECTRA_BASE = {
    "repo": "google/electra-base-discriminator",
    "revision": "1ae76a97c7e84a4e640876a07453fccd636f0667",
}
# A published SPLADE checkpoint, evaluated through our own pipeline to check
# the pipeline against its published BEIR numbers and to give a ceiling.
# coCondenser (Gao and Callan, 2022): BERT-base further pretrained on the MS MARCO
# passages, no relevance labels; the starting point of naver's SPLADE++ models.
# Ships only pytorch_model.bin (torch >= 2.6 loads it with weights_only).
COCONDENSER = {
    "repo": "Luyu/co-condenser-marco",
    "revision": "e0cef0ab2410aae0f0994366ddefb5649a266709",
}
SPLADE_REFERENCE = {
    "repo": "naver/splade-cocondenser-ensembledistil",
    "revision": "49cf4c7b0db5b870a401ddf5e2669993ef3699c7",
}
# MS MARCO distillation data: margins from a BERT cross-encoder ensemble
# (Hofstaetter et al., MarginMSE) over (query, positive, negative) id triples,
# plus the queries and passages they point to. Values are LFS sha256 oids.
MSMARCO_MARGIN_MSE = {
    "repo": "sentence-transformers/msmarco",
    "revision": "2a16a97b87802876f28636ca673e872248336951",
    "files": {
        "bert-ensemble-margin-mse/train-00000-of-00004.parquet": (
            "382162e76d09ac4651458026babd06de605dc897a73f814e5a895213ecdfb15a"
        ),
        "bert-ensemble-margin-mse/train-00001-of-00004.parquet": (
            "c5310d7481bdf027fc552a6ebc4b86ca1ad5c0b4d7be2327da934e49807789e5"
        ),
        "bert-ensemble-margin-mse/train-00002-of-00004.parquet": (
            "e94e15d939fc002ac59541399a1e2459eb599e6f0aa1d1753a23bc7212c26b92"
        ),
        "bert-ensemble-margin-mse/train-00003-of-00004.parquet": (
            "a8d49f1203d4321b5ca3ae4baa0a96fabef7c140451957979cc8ad4512b9548c"
        ),
        "queries/train-00000-of-00001.parquet": (
            "6e2078407a5a4766056f2104a36773861679987a55ed2210ea74f0ade36ce267"
        ),
        "corpus/train-00000-of-00007.parquet": (
            "fe08f97565b012921ab13ab6a9d6c27e13ce4743804fca631ee94ef3322ec9e2"
        ),
        "corpus/train-00001-of-00007.parquet": (
            "95e97e79bab6d9c40cfcb3bf9f1d21a1326860149a5a2b545afe81f33648f008"
        ),
        "corpus/train-00002-of-00007.parquet": (
            "8f90f06a6bb1f008817308d7142fb2cd7420955511606b488c461ba623402087"
        ),
        "corpus/train-00003-of-00007.parquet": (
            "cef033c167eab2e93c6d98af816e283460cdf01bfce3dfd235cd5f88a29150d5"
        ),
        "corpus/train-00004-of-00007.parquet": (
            "a061b8e6192a331dff59e09355236d365171408767b716c6b4b3a97d7fd3512a"
        ),
        "corpus/train-00005-of-00007.parquet": (
            "81fe99942d14f202453259a638be78ecb4ee2aa1b044a58fca25a1131975d16e"
        ),
        "corpus/train-00006-of-00007.parquet": (
            "0f1998bc1e9f302f4a5c0c82dda3db7f680bb2793b6ad15da5bbf4b429edc61a"
        ),
    },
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

# Public human-labelled attribution data the answer judge is validated on
# (bench/judge_validation.py). None of these labels are ours.
#
# ALCE (Gao et al., 2023): human scores of whether a cited passage fully (2),
# partially (1) or not (0) supports a generated sentence. MIT licence.
ALCE_HUMAN_EVAL = {
    "repo": "princeton-nlp/ALCE",
    "revision": "246c476a4edfc564266b7346b6e29ef4861ae937",
    "file": "human_eval/human_eval_citations_completed.json",
    "sha256": "cfed9293752413d7c7631f36524dd4ee9ef58b209cdf9c63f6fc1e280b43cca6",
    "license": "MIT",
}
# AttributionBench (Li et al., 2024): claim, evidence and a human
# attributable / not attributable label, gathered from seven earlier datasets.
# Apache-2.0 on the Hub; each source's own licence is checked in
# judge_validation.SOURCES, and only permissively licensed sources are used.
ATTRIBUTION_BENCH = {
    "repo": "osunlp/AttributionBench",
    "revision": "62569e644f4186606f54f742178a4517431b42e1",
    "files": {
        "test_all_subset_balanced.jsonl": (
            "c2ff75dd4ea5cf12d86166ead66a96b42d5001a36daf02ff71303ef3317715a8"
        ),
        "test_ood_all_subset_balanced.jsonl": (
            "90d8f5363cec90197f80b3e896dad17e091a108a5bf282c3d515d48c9a01a934"
        ),
    },
    "license": "Apache-2.0",
}
# Two sources closer to our arXiv pairs (judge_validation.export_closer):
# SciFact (Wadden et al., 2020): expert-written scientific claims checked by
# experts against paper abstracts: SUPPORT, CONTRADICT, or no information.
# CC BY-NC 2.0, so its text is never committed here; the kernel downloads it.
SCIFACT = {
    "url": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
    "sha256": "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be",
    "license": "CC BY-NC 2.0",
}
# ExpertQA (Malaviya et al., 2024): experts in 32 fields judged whether the
# evidence an answer system cited supports each claim (Complete, Partial,
# Incomplete, Missing). The full round-2 file, not AttributionBench's subset.
EXPERTQA = {
    "repo": "chaitanyamalaviya/ExpertQA",
    "revision": "1aa7ba81bd4c083c12ef1aa2fee338f6cb60fa87",
    "file": "data/r2_compiled_anon.jsonl",
    "sha256": "b5e3070acb1f1df36bd404db720c3961ccd661531886ecc79d416da85d748ac5",
    "license": "MIT",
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
    for pin in (
        DISTILBERT,
        COCONDENSER,
        CROSS_ENCODER,
        SPLADE_REFERENCE,
        MINILM_L12,
        ELECTRA_BASE,
    ):
        if pin["repo"] == name:
            return pin["revision"]
    return None
