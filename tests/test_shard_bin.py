"""The compiled shard server (`se-shard`) against serve.py on the same index
files: the same statistics, the same hits and scores digit for digit, the same
refusals, and the same merged answers through either coordinator."""

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest
from test_xproc_scale import DOCS

from search_engine.bench import coord_rs, loadgen
from search_engine.bench.coord_rs import start_coordinator
from search_engine.bench.xproc_scale import Procs, build_indexes, wait_healthy

SHARD = loadgen.REPO / "target" / "release" / "se-shard"

built = pytest.mark.skipif(
    not SHARD.is_file(), reason="se-shard is not built: cargo build --release -p shard"
)

QUERIES = [
    "search engine",
    "alpha shard",
    "replica number",
    "gamma delta",
    "epsilon 7",
    "Searching engines'  ENGINE",
    "naïve c++ & more",
    "zzzz nothing",
    "the a of",
    "",
]


def start_shard(procs: Procs, index: Path, env: dict[str, str] | None = None) -> str:
    return procs.start(
        "se-shard", {"SE_LEXICAL_INDEX": str(index), **(env or {})}, command=[str(SHARD)]
    )


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    """Per index file, a serve process and an se-shard process over it; the
    third pair runs the evaluator switches (and three search threads)."""
    work = tmp_path_factory.mktemp("shard_bin")
    build_indexes(DOCS, [2], work)
    files = [work / "s2_0.idx", work / "s2_1.idx", work / "whole.idx"]
    switches = {"SE_NORM_TABLE": "1", "SE_PREFETCH": "8"}
    with Procs() as procs:
        out = []
        for i, f in enumerate(files):
            env = switches if i == 2 else {}
            py = procs.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(f), **env})
            rs = start_shard(procs, f, {**env, "SE_SHARD_THREADS": "3" if i == 2 else "1"})
            out.append((py, rs))
        for py, rs in out:
            wait_healthy(py, timeout=120)
            wait_healthy(rs, timeout=120)
        yield out, procs


def gen_of(url: str) -> str:
    g = httpx.get(f"{url}/stats", params={"q": ""}, timeout=30).json()["generation"]
    assert re.fullmatch(r"[0-9a-f]{16}", g), g
    return g


def same_text(a: httpx.Response, b: httpx.Response, ga: str, gb: str) -> None:
    """The two bodies byte for byte, apart from each server's generation and
    each search's own ``took_ms``."""

    def norm(text: str, g: str) -> str:
        text = text.replace(g, "<gen>")
        return re.sub(r'"took_ms":[0-9.e+-]+,', '"took_ms":<t>,', text)

    assert norm(b.text, gb) == norm(a.text, ga)


@built
def test_health_has_serves_keys_and_says_which_server(pairs) -> None:
    out, _ = pairs
    for i, (py, rs) in enumerate(out):
        a, b = (httpx.get(f"{u}/health", timeout=30) for u in (py, rs))
        assert a.status_code == b.status_code == 200
        ha, hb = a.json(), b.json()
        assert hb["server"] == "se-shard" and "server" not in ha
        assert hb["search_threads"] == (3 if i == 2 else 1)
        assert {k: hb[k] for k in ha} == ha
        assert set(hb) == set(ha) | {"server", "search_threads"}
        assert hb["evaluator"] == (
            {"norm_table": True, "prefetch": 8} if i == 2 else {"norm_table": False, "prefetch": 0}
        )


@built
def test_stats_in_both_forms_match_apart_from_the_generation(pairs) -> None:
    out, _ = pairs
    for py, rs in out:
        ga, gb = gen_of(py), gen_of(rs)
        assert ga != gb
        for q in QUERIES:
            a, b = (httpx.get(f"{u}/stats", params={"q": q}, timeout=30) for u in (py, rs))
            assert a.status_code == b.status_code == 200
            same_text(a, b, ga, gb)
            terms = [*a.json()["df"], "zzzz", *a.json()["df"]][:7]
            a, b = (
                httpx.get(f"{u}/stats", params={"terms": json.dumps(terms)}, timeout=30)
                for u in (py, rs)
            )
            assert a.status_code == b.status_code == 200
            same_text(a, b, ga, gb)
            assert b.json()["generation"] == gb


def summed_stats(urls: list[str], q: str) -> dict:
    """What a coordinator sends: documents, length and frequencies summed."""
    st = {"num_docs": 0, "total_len": 0, "df": {}}
    for u in urls:
        s = httpx.get(f"{u}/stats", params={"q": q}, timeout=30).json()
        st["num_docs"] += s["num_docs"]
        st["total_len"] += s["total_len"]
        for t, n in s["df"].items():
            st["df"][t] = st["df"].get(t, 0) + n
    return st


@built
def test_searches_match_digit_for_digit_with_and_without_global_stats(pairs) -> None:
    out, _ = pairs
    shards = [p for p, _ in out[:2]]
    for py, rs in out:
        ga, gb = gen_of(py), gen_of(rs)
        for q in QUERIES:
            stats = json.dumps(summed_stats(shards, q))
            for k in (1, 3, 10, 1000):
                for extra in ({}, {"stats": stats}):
                    p = {"q": q, "k": k, **extra}
                    a, b = (httpx.get(f"{u}/search", params=p, timeout=30) for u in (py, rs))
                    assert a.status_code == b.status_code == 200, p
                    ja, jb = a.json(), b.json()
                    assert ja.pop("took_ms") >= 0 and jb.pop("took_ms") >= 0
                    assert jb == ja, p
                    same_text(a, b, ga, gb)
                # with each server's own generation, then with the other's
                pa, pb = ({"q": q, "k": k, "stats": stats, "gen": g} for g in (ga, gb))
                a = httpx.get(f"{py}/search", params=pa, timeout=30)
                b = httpx.get(f"{rs}/search", params=pb, timeout=30)
                assert a.status_code == b.status_code == 200
                same_text(a, b, ga, gb)
                a = httpx.get(f"{py}/search", params=pb, timeout=30)
                b = httpx.get(f"{rs}/search", params=pa, timeout=30)
                assert a.status_code == b.status_code == 409
                assert a.json()["detail"] == f"stale statistics: generation {gb}, now {ga}"
                assert b.json()["detail"] == f"stale statistics: generation {ga}, now {gb}"


def enc(s: str) -> str:
    return quote(s, safe="")


# Requests both servers refuse (or answer oddly); everything but the message
# after "bad stats: " / "bad terms: " for a value that is not JSON must match.
STRANGE = [
    "/search?k=3",
    "/search?q=x&k=abc",
    "/search?q=x&k=1.5",
    "/search?q=x&k=1.0",
    "/search?q=x&k=",
    "/search?q=x&k=%D9%A3",
    "/search?q=x&k=0",
    "/search?q=x&k=1001",
    "/search?q=x&k=-1",
    "/search?q=x&k=99999999999999999999",
    "/search?q=x&k=%205%20",
    "/search?q=x&k=%2B5",
    "/search?q=x&k=1_0",
    "/search?q=x&mode=foo",
    "/search?q=x&mode=BM25",
    "/search?q=x&mode=dense",
    "/search?q=x&mode=hybrid&k=0",
    "/search?mode=foo&k=x&correct=maybe",
    *[
        f"/search?q=search&correct={v}"
        for v in ["true", "TRUE", "%20true", "yes", "on", "1", "0", "2", "", "t", "Off", "No"]
    ],
    "/search?q=x&interleave=bm25,bm25",
    "/search?q=x&interleave=",
    "/search?q=x&k=0&interleave=a",
    "/search?q=x&gen=",
    "/search?q=x&gen=abc",
    "/search?q=x&q=search&k=3&k=2",
    "/search?q=na%C3%AFve%20%22quoted%22%5C&k=2",
    *[
        f"/search?q=search&stats={enc(s)}"
        for s in [
            "",
            "[]",
            '"s"',
            "5",
            "5.5",
            "null",
            "true",
            "{}",
            '{"num_docs":3}',
            '{"num_docs":null,"total_len":1,"df":{}}',
            '{"num_docs":[1],"total_len":1,"df":{}}',
            '{"num_docs":{},"total_len":1,"df":{}}',
            '{"num_docs":"abc","total_len":1,"df":{}}',
            '{"num_docs":"it\'s","total_len":1,"df":{}}',
            '{"num_docs":" 1_0 ","total_len":1,"df":{}}',
            '{"num_docs":10.7,"total_len":100,"df":{}}',
            '{"num_docs":-1,"total_len":100,"df":{}}',
            '{"num_docs":true,"total_len":100,"df":{}}',
            '{"num_docs":10,"total_len":100,"df":5}',
            '{"num_docs":10,"total_len":100,"df":"ab"}',
            '{"num_docs":10,"total_len":100,"df":""}',
            '{"num_docs":10,"total_len":100,"df":[]}',
            '{"num_docs":10,"total_len":100,"df":[["search",2]]}',
            '{"num_docs":10,"total_len":100,"df":[["search",2,3]]}',
            '{"num_docs":10,"total_len":100,"df":[5]}',
            '{"num_docs":10,"total_len":100,"df":[[[1],2]]}',
            '{"num_docs":10,"total_len":100,"df":["abc"]}',
            '{"num_docs":10,"total_len":100,"df":["ab"]}',
            '{"num_docs":10,"total_len":100,"df":{"search":1.5}}',
            '{"num_docs":10,"total_len":100,"df":{"search":true}}',
            '{"num_docs":10,"total_len":100,"df":{"search":-1}}',
            '{"num_docs":0,"total_len":0,"df":{}}',
            # extreme statistics that are accepted; with a df far above
            # num_docs and no length every score is -inf, which both servers
            # write as null
            '{"num_docs":0,"total_len":0,"df":{"search":5}}',
            '{"num_docs":0,"total_len":18446744073709551615,"df":{"search":0}}',
            '{"num_docs":1,"total_len":0,"df":{"search":18446744073709551615}}',
            '{"num_docs":1,"total_len":18446744073709551615,"df":{"search":1}}',
            '{"num_docs":18446744073709551615,"total_len":0,"df":{"search":1}}',
            '{"num_docs":18446744073709551616,"total_len":1,"df":{}}',
            '{"num_docs":18446744073709551615,"total_len":1,"df":{"search":3}}',
        ]
    ],
    "/search?q=search&stats=%7B%7D&gen=zz",
    "/stats",
    "/stats?q=a&terms=[]",
    "/stats?terms=[1]",
    "/stats?terms=%7B%7D",
    "/stats?q=",
    "/nope",
    "/",
    "//",
    "/searc/",
]

NOT_JSON = ["/search?q=search&stats=x", "/stats?terms=x", "/stats?terms=%5B1%2C%5D"]


@built
def test_refusals_match_status_headers_and_body(pairs) -> None:
    out, _ = pairs
    py, rs = out[0]
    ga, gb = gen_of(py), gen_of(rs)
    nulls: list[str] = []
    for path in STRANGE:
        a, b = (httpx.get(u + path, timeout=30) for u in (py, rs))
        assert (b.status_code, b.headers.get("content-type")) == (
            a.status_code,
            a.headers.get("content-type"),
        ), path
        same_text(a, b, ga, gb)
        if a.status_code == 200 and path.startswith("/search"):
            scores = [h["score"] for h in a.json()["hits"]]
            if None in scores:
                nulls.append(path)
    # the null branch is reached, and only by the statistics that give -inf
    assert nulls == [
        f"/search?q=search&stats={enc(s)}"
        for s in ['{"num_docs":1,"total_len":0,"df":{"search":18446744073709551615}}']
    ]
    for path in NOT_JSON:
        a, b = (httpx.get(u + path, timeout=30) for u in (py, rs))
        assert a.status_code == b.status_code == 400, path
        prefix = a.json()["detail"].split(": ")[0] + ": "
        assert prefix in ("bad stats: ", "bad terms: ")
        assert b.json()["detail"].startswith(prefix), (path, b.text)
    for method in ("POST", "HEAD", "PUT", "OPTIONS", "DELETE"):
        for path in ("/search?q=x", "/stats?q=x", "/health", "/nope"):
            a, b = (httpx.request(method, u + path, timeout=30) for u in (py, rs))
            assert b.status_code == a.status_code, (method, path)
            assert b.headers.get("allow") == a.headers.get("allow"), (method, path)
            assert b.content == a.content, (method, path)
    for method, path, to in [
        ("GET", "/search/?q=a+b&k=2", "/search?q=a+b&k=2"),
        ("POST", "/search/?q=x", "/search?q=x"),
        ("GET", "/stats///", "/stats"),
        ("GET", "/health/", "/health"),
    ]:
        a, b = (
            httpx.request(method, u + path, timeout=30, follow_redirects=False) for u in (py, rs)
        )
        assert a.status_code == b.status_code == 307, path
        for r, u in ((a, py), (b, rs)):
            assert r.headers["location"] == u + to
        assert a.content == b.content == b""


@built
def test_the_coordinators_merge_the_same_answers_over_either_server(pairs) -> None:
    out, _ = pairs
    serve_env = {"SE_SHARDS": ";".join(py for py, _ in out[:2])}
    shard_env = {"SE_SHARDS": ";".join(rs for _, rs in out[:2])}
    keys = ("query", "k", "hits", "shards", "corpus_docs", "round_trips")
    with Procs() as cp:
        over_py = [start_coordinator(cp, kind, serve_env) for kind in ("python", "rust")]
        over_rs = [start_coordinator(cp, kind, shard_env) for kind in ("python", "rust")]
        two = start_coordinator(cp, "rust", {**shard_env, "SE_COORD_ONE_TRIP": "0"})
        for u in [*over_py, *over_rs, two]:
            wait_healthy(u, timeout=120)
        for q in QUERIES:
            for k in (1, 3, 10):
                # twice: the first call fetches statistics, the second is cached
                for _ in range(2):
                    rs = [
                        httpx.get(f"{u}/search", params={"q": q, "k": k}, timeout=30)
                        for u in [*over_py, *over_rs, two]
                    ]
                    assert [r.status_code for r in rs] == [200] * 5, q
                    want = {x: rs[0].json()[x] for x in keys}
                    for r in rs[1:4]:
                        assert {x: r.json()[x] for x in keys} == want, q
                    # the merged scores as the shards wrote them
                    scores = [h["score"] for h in json.loads(rs[0].text)["hits"]]
                    for r in rs[1:]:
                        assert [h["score"] for h in json.loads(r.text)["hits"]] == scores
                    assert rs[4].json()["hits"] == want["hits"]
                    assert rs[4].json()["round_trips"] == 2
        # every query took the one-trip path over se-shard: no 409, no fallback
        h = httpx.get(f"{over_rs[1]}/health", timeout=30).json()
        assert h["queries"]["two_phase"] == 0 and h["queries"]["one_trip"] > 0
        assert all(r["up"] and r["docs"] == 30 for r in h["replicas"])
        hp = httpx.get(f"{over_rs[0]}/health", timeout=30).json()
        assert [r["docs"] for r in hp["replicas"]] == [30, 30]


@built
def test_two_rounds_merge_the_same_answers_as_one(tmp_path) -> None:
    """se-coordinator with SE_COORD_LEAD=1 over se-shard shards (which take
    floor=) and over serve shards (which ignore it): the same hits and scores
    as one round, one more round trip, and the second round floored whenever
    shard 0 returned k hits. The test corpus is full of ties."""
    build_indexes(DOCS, [2, 4], tmp_path)
    keys = ("query", "k", "hits", "shards", "corpus_docs")
    queries = [*QUERIES, "replica", "shard replica number", "alpha beta gamma", "number 7"]
    with Procs() as procs:
        layouts = {}
        for s in (2, 4):
            files = [tmp_path / f"s{s}_{j}.idx" for j in range(s)]
            layouts[s] = [start_shard(procs, f) for f in files]
        serve = [
            procs.start("search_engine.serve:app", {"SE_LEXICAL_INDEX": str(tmp_path / f)})
            for f in ("s2_0.idx", "s2_1.idx")
        ]
        for u in [*serve, *(u for us in layouts.values() for u in us)]:
            wait_healthy(u, timeout=120)
        cases = []
        with Procs() as cp:
            for name, shards in (("rs2", layouts[2]), ("rs4", layouts[4]), ("py2", serve)):
                env = {"SE_SHARDS": ";".join(shards)}
                one = start_coordinator(cp, "rust", env)
                two = start_coordinator(cp, "rust", {**env, "SE_COORD_LEAD": "1"})
                cases.append((name, one, two))
            for _, one, two in cases:
                wait_healthy(one, timeout=120)
                wait_healthy(two, timeout=120)
            for name, one, two in cases:
                for q in queries:
                    for k in (1, 2, 3, 5, 10, 30):
                        # twice: the first call fetches statistics, the second is cached
                        for _ in range(2):
                            a, b = (
                                httpx.get(f"{u}/search", params={"q": q, "k": k}, timeout=30)
                                for u in (one, two)
                            )
                            assert a.status_code == b.status_code == 200, (name, q, k)
                            ja, jb = a.json(), b.json()
                            assert {x: jb[x] for x in keys} == {x: ja[x] for x in keys}, (
                                name,
                                q,
                                k,
                            )
                            sa = [h["score"] for h in json.loads(a.text)["hits"]]
                            assert [h["score"] for h in json.loads(b.text)["hits"]] == sa
                            assert jb["round_trips"] == ja["round_trips"] + 1, (name, q, k)
                h1 = httpx.get(f"{one}/health", timeout=30).json()
                h2 = httpx.get(f"{two}/health", timeout=30).json()
                assert (h1["lead"], h2["lead"]) == (False, True)
                n = len(queries) * 6 * 2
                assert h1["queries"]["lead"] == h1["queries"]["floored"] == 0
                assert h2["queries"]["two_phase"] == h2["queries"]["stale"] == 0
                assert h2["queries"]["one_trip"] == h2["queries"]["lead"] == n
                # most searches here fill k hits on shard 0, so most are floored
                assert n // 2 < h2["queries"]["floored"] < n, name


@built
def test_se_shard_refuses_what_it_cannot_serve(tmp_path) -> None:
    def run(env: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(SHARD), "--port", "1"],
            env={"PATH": "/usr/bin:/bin", **env},
            capture_output=True,
            text=True,
            timeout=30,
        )

    idx = str(tmp_path / "none.idx")
    for env, said in [
        ({}, "SE_LEXICAL_INDEX is not set"),
        ({"SE_LEXICAL_INDEX": idx}, f"cannot load {idx}"),
        ({"SE_LEXICAL_INDEX": idx, "SE_DOCS": "d.jsonl"}, "SE_DOCS is set"),
        ({"SE_LEXICAL_INDEX": idx, "SE_CLICK_LOG": "c"}, "SE_CLICK_LOG is set"),
        ({"SE_LEXICAL_INDEX": idx, "SE_PREFETCH": "999"}, "SE_PREFETCH"),
    ]:
        r = run(env)
        assert r.returncode == 2 and said in r.stderr, (env, r.stderr)
    r = subprocess.run([str(SHARD)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and r.stderr.startswith("usage: ")
    assert coord_rs.BINARY.name == "se-coordinator"
