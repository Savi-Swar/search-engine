"""Load BEIR datasets in their native layout.

A dataset directory holds ``corpus.jsonl`` (``_id``, ``title``, ``text``),
``queries.jsonl`` (``_id``, ``text``) and ``qrels/<split>.tsv``
(``query-id``, ``corpus-id``, ``score``). Datasets are downloaded from the
public BEIR mirror into a gitignored ``data/beir`` directory.
"""

from __future__ import annotations

import csv
import json
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "beir"

Qrels = dict[str, dict[str, int]]

# The 13 public BEIR datasets used in the roadmap, with their test splits and
# approximate corpus sizes. MS MARCO (dev split) and CQADupStack (12 forums)
# are the two that need special handling and are listed separately.
DATASETS: dict[str, tuple[str, int]] = {
    "scifact": ("test", 5_183),
    "nfcorpus": ("test", 3_633),
    "arguana": ("test", 8_674),
    "scidocs": ("test", 25_657),
    "fiqa": ("test", 57_638),
    "trec-covid": ("test", 171_332),
    "touche2020": ("test", 382_545),
    "quora": ("test", 522_931),
    "nq": ("test", 2_681_468),
    "dbpedia-entity": ("test", 4_635_922),
    "hotpotqa": ("test", 5_233_329),
    "fever": ("test", 5_416_568),
    "climate-fever": ("test", 5_416_593),
}
EXTRA_DATASETS: dict[str, tuple[str, int]] = {"msmarco": ("dev", 8_841_823)}


# BEIR's archive names where they differ from the dataset name.
ZIP_NAMES = {"touche2020": "webis-touche2020"}


def dataset_dir(name: str, root: Path = DATA_DIR) -> Path:
    return root / ZIP_NAMES.get(name, name)


def download(name: str, root: Path = DATA_DIR) -> Path:
    """Download and unzip a BEIR dataset if it is not already present."""
    d = dataset_dir(name, root)
    if (d / "corpus.jsonl").exists():
        return d
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / f"{ZIP_NAMES.get(name, name)}.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(BEIR_URL.format(name=ZIP_NAMES.get(name, name)), zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    return d


def iter_corpus(d: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(doc_id, title + " " + text)``, the same field join Pyserini's
    "flat" BEIR indexes use."""
    with (d / "corpus.jsonl").open() as f:
        for line in f:
            doc = json.loads(line)
            title = doc.get("title") or ""
            text = doc.get("text") or ""
            yield doc["_id"], f"{title} {text}".strip() if title else text


def load_queries(d: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with (d / "queries.jsonl").open() as f:
        for line in f:
            q = json.loads(line)
            out[q["_id"]] = q["text"]
    return out


def load_qrels(d: Path, split: str = "test") -> Qrels:
    qrels: Qrels = {}
    with (d / "qrels" / f"{split}.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        if header[0] != "query-id":  # no header row
            qid, did, score = header
            qrels.setdefault(qid, {})[did] = int(score)
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def split_for(name: str) -> str:
    return (DATASETS | EXTRA_DATASETS).get(name, ("test", 0))[0]


def judged_queries(d: Path, split: str = "test") -> tuple[dict[str, str], Qrels]:
    """Queries restricted to those with judgements in ``split``, plus the qrels."""
    qrels = load_qrels(d, split)
    queries = {qid: q for qid, q in load_queries(d).items() if qid in qrels}
    return queries, qrels
