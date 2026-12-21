import gzip
import io
import json
import tarfile

from search_engine.bench.marco_v2_order import adjacency, stream


def test_adjacency_counts_pairs_runs_and_missing() -> None:
    ids = ["a", "a", "b", None, None, "a", "a", "a"]
    assert adjacency(ids) == {
        "passages": 8,
        "adjacent_same_doc": 3,
        "runs": 5,
        "documents": 2,
        "no_docid": 2,
    }
    assert adjacency(ids, limit=3) == {
        "passages": 3,
        "adjacent_same_doc": 1,
        "runs": 2,
        "documents": 2,
        "no_docid": 0,
    }


def test_stream_reads_members_in_order_and_deletes_them(tmp_path) -> None:
    tar_path = tmp_path / "v2.tar"
    with tarfile.open(tar_path, "w") as tar:
        for name, docs in (("p_00.gz", ["d0", "d0", "d1"]), ("p_01.gz", ["d1", "d2"])):
            body = "".join(
                json.dumps({"pid": "x", "passage": "t", "docid": d}) + "\n" for d in docs
            )
            data = gzip.compress(body.encode())
            info = tarfile.TarInfo(f"msmarco_v2_passage/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    work = tmp_path / "work"
    counts: dict[str, int] = {}
    got = adjacency(stream(tar_path, work, counts))
    assert got["passages"] == 5 and got["adjacent_same_doc"] == 2 and got["documents"] == 3
    assert counts == {"p_00.gz": 3, "p_01.gz": 2}
    assert not any(work.glob("*.gz"))
