"""The rkv client: storage-engine's golden frames, then the client's retry rules
against an in-process fake node (tests/fake_rkv.py)."""

import io
import json
import time
from pathlib import Path

import pytest
from fake_rkv import FakeRkv

from search_engine import rkv

VECTORS = json.loads((Path(__file__).parent / "fixtures" / "rkv-protocol-vectors.json").read_text())
REQUESTS = {"put": rkv.PUT, "delete": rkv.DELETE, "get": rkv.GET, "scan": rkv.SCAN}
RESPONSES = {
    "ok": rkv.OK,
    "kvs": rkv.KVS,
    "not_leader": rkv.NOT_LEADER,
    "timeout": rkv.TIMEOUT,
    "error": rkv.ERROR,
    "wrong_shard": rkv.WRONG_SHARD,
    "frozen": rkv.FROZEN,
}


def plain(v):
    """A vector's fields with ``{"hex": ...}`` turned into bytes."""
    if isinstance(v, dict) and set(v) == {"hex"}:
        return bytes.fromhex(v["hex"])
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [plain(x) for x in v]
    return v


def frame_type(vector: dict) -> str:
    name = vector["name"]
    for prefix in ("not leader", "wrong shard"):
        if name.startswith(prefix):
            return prefix.replace(" ", "_")
    return name.replace(",", " ").split()[0]


def encode(kind: str, f: dict) -> bytes:
    if kind == "hello":
        return rkv.encode_hello(f["cluster"])
    if kind in REQUESTS:
        f = dict(f)
        session = f.pop("session", None)
        id = f.pop("id")
        return rkv.encode_request(id, REQUESTS[kind], session=session and tuple(session), **f)
    if kind == "value":
        if f["value"] is None:
            return rkv.encode_response(f["id"], rkv.VALUE_ABSENT)
        return rkv.encode_response(f["id"], rkv.VALUE, value=f["value"])
    f = dict(f)
    return rkv.encode_response(f.pop("id"), RESPONSES[kind], **f)


@pytest.mark.parametrize("vector", VECTORS["frames"], ids=lambda v: v["name"])
def test_golden_frames_encode_and_decode(vector: dict):
    kind, fields, want = (
        frame_type(vector),
        plain(vector["fields"]),
        bytes.fromhex(vector["frame_hex"]),
    )
    assert encode(kind, fields) == want
    got = rkv.decode_frame(want)
    assert got.pop("type") == kind
    if "session" in got:
        got["session"] = list(got["session"])
    if "kvs" in got:
        got["kvs"] = [list(row) for row in got["kvs"]]
    assert got == fields


def test_the_golden_file_covers_every_frame_this_client_knows():
    kinds = {frame_type(v) for v in VECTORS["frames"]}
    assert kinds == {"hello", "value", *REQUESTS, *RESPONSES}


def test_varints_and_damaged_frames():
    assert rkv.varint(0) == b"\x00" and rkv.varint(127) == b"\x7f"
    assert rkv.varint(128) == b"\x80\x01" and rkv.varint(2**64 - 1) == b"\xff" * 9 + b"\x01"
    good = rkv.encode_request(1, rkv.PUT, key=b"k", value=b"v", session=(9, 1))
    assert rkv.decode_frame(good)["session"] == (9, 1)
    for bad in (good[:-1], good + b"\x00", good[:4] + b"\x09" + good[5:], b"\x01\x00"):
        with pytest.raises(ValueError):
            rkv.decode_frame(bad)
    with pytest.raises(ValueError):
        rkv.varint(-1)
    with pytest.raises(ValueError):
        rkv.encode_request(1, rkv.GET, key=b"k", session=(1, 1))


def client(*nodes: FakeRkv, timeout: float = 3.0) -> rkv.Client:
    return rkv.Client([n.addr for n in nodes], timeout=timeout, rpc_timeout=0.5)


def test_put_get_delete_and_scan():
    with FakeRkv() as node:
        c = client(node)
        assert c.get(b"k") is None
        c.put(b"k", b"v1")
        c.put(b"k", b"v2")
        c.put(b"empty", b"")
        assert c.get(b"k") == b"v2" and c.get(b"empty") == b""
        c.delete(b"k")
        assert c.get(b"k") is None
        for i in range(10):
            c.put(b"row/%02d" % i, b"%d" % i)
        assert c.scan(b"row/", b"row0") == [(b"row/%02d" % i, b"%d" % i) for i in range(10)]
        assert [k for k, _ in c.scan(b"row/03", b"row/06")] == [b"row/03", b"row/04", b"row/05"]
        assert len(c.scan(b"row/", None, limit=4)) == 4
        assert c.scan(b"zzz") == []
        # scan_all pages through a range larger than one page, in order.
        assert [v for _, v in c.scan_all(b"row/", b"row0", page=3)] == [
            b"%d" % i for i in range(10)
        ]
        big = bytes(range(256)) * 4096  # 1 MiB
        c.put(b"big", big)
        assert c.get(b"big") == big


def test_writes_carry_one_session_and_increasing_numbers():
    with FakeRkv() as node:
        c = client(node)
        c.put(b"a", b"1")
        c.delete(b"a")
        c.get(b"a")
        puts = [r["session"] for r in node.requests if r["type"] in ("put", "delete")]
        assert puts[0][0] == puts[1][0] and [s[1] for s in puts] == [1, 2]
        assert "session" not in node.requests[-1]


def test_not_leader_hint_is_followed():
    rows: dict[bytes, bytes] = {}
    with FakeRkv(rows) as follower, FakeRkv(rows) as leader:
        follower.leader = leader.addr
        c = client(follower)  # knows only the follower
        c.put(b"k", b"v")
        assert c.get(b"k") == b"v"
        assert len(follower.requests) == 1  # redirected once, then stayed on the leader


def test_no_hint_and_dead_nodes_move_to_the_next_replica():
    with FakeRkv() as lost, FakeRkv() as leader, FakeRkv() as dead:
        lost.leader = ""
        dead.close()
        c = client(dead, lost, leader)
        c.put(b"k", b"v")
        assert leader.rows == {b"k": b"v"}


def test_an_error_is_rejected_at_once_not_retried():
    with FakeRkv() as node:
        c = client(node, timeout=5.0)
        t0 = time.monotonic()
        with pytest.raises(rkv.Rejected, match="00 00"):
            c.put(b"a\x00\x00b", b"v")
        assert time.monotonic() - t0 < 1.0 and len(node.requests) == 1


def test_unavailable_near_the_timeout_when_nothing_listens():
    with FakeRkv() as node:
        addr = node.addr
    c = rkv.Client([addr], timeout=0.6)
    t0 = time.monotonic()
    with pytest.raises(rkv.Unavailable):
        c.get(b"k")
    assert 0.5 < time.monotonic() - t0 < 2.0


def test_timeout_answers_are_retried_with_a_new_id_and_the_same_write_number():
    with FakeRkv() as node:
        node.timeouts = 2
        c = client(node)
        c.put(b"k", b"v")
        tries = [r for r in node.requests if r["type"] == "put"]
        assert len(tries) == 3 and len({r["id"] for r in tries}) == 3
        assert len({r["session"] for r in tries}) == 1
        assert node.rows == {b"k": b"v"}


def test_a_timeout_retries_the_same_replica_not_the_next():
    """Two nodes, so a client that moved on after a Timeout would be seen
    asking the second one."""
    rows: dict[bytes, bytes] = {}
    with FakeRkv(rows) as a, FakeRkv(rows) as b:
        a.timeouts = 2
        c = client(a, b)
        c.put(b"k", b"v")
        assert len([r for r in a.requests if r["type"] == "put"]) == 3
        assert b.requests == [] and rows == {b"k": b"v"}


def test_a_request_that_cannot_be_encoded_fails_at_once_and_sends_nothing():
    with FakeRkv() as node:
        c = client(node, timeout=5.0)
        t0 = time.monotonic()
        with pytest.raises(ValueError, match="unsigned"):
            c.scan(b"a", None, limit=-1)
        assert time.monotonic() - t0 < 1.0 and node.requests == []
        for page in (0, -1):
            with pytest.raises(ValueError, match="page"):
                c.scan_all(b"a", None, page=page)  # at the call, before any row
        c.put(b"k", b"v")  # the client still works afterwards
        assert c.get(b"k") == b"v"


def test_the_fake_refuses_an_empty_key_like_the_server():
    with FakeRkv() as node:
        c = client(node)
        for call in (lambda: c.put(b"", b"v"), lambda: c.get(b""), lambda: c.delete(b"")):
            with pytest.raises(rkv.Rejected, match="invalid key"):
                call()
        assert node.rows == {}


def test_a_retry_after_a_lost_reply_does_not_undo_a_newer_write():
    """The kit's ``retry`` case: the put commits, its reply is lost, another
    client overwrites the key, then the retry arrives. Applied twice, the
    retry would bring the old value back."""
    with FakeRkv() as node:
        original_apply = node._apply

        def apply_then_overwrite(req: dict) -> bytes:
            reply = original_apply(req)
            if req["type"] == "put" and node.drop_replies > 0:
                node.rows[req["key"]] = b"newer"  # the other client, before the retry
            return reply

        node._apply = apply_then_overwrite  # type: ignore[method-assign]
        node.drop_replies = 1
        c = client(node)
        c.put(b"k", b"old")
        assert [r["type"] for r in node.requests] == ["put", "put"]
        assert node.rows[b"k"] == b"newer"


def test_answers_to_earlier_attempts_are_skipped():
    with FakeRkv() as node:
        node.stale_first = True
        c = client(node)
        c.put(b"k", b"v")
        assert c.get(b"k") == b"v"
        assert c.scan(b"") == [(b"k", b"v")]


def test_hello_checks_the_cluster_id():
    with FakeRkv() as node:  # the fake answers Hello with cluster 7
        ok = rkv.Client([node.addr], timeout=1.0, cluster=7)
        ok.put(b"k", b"v")
        wrong = rkv.Client([node.addr], timeout=0.5, cluster=8)
        with pytest.raises(rkv.Unavailable, match="not in cluster"):
            wrong.get(b"k")


def test_conformance_driver_speaks_json_lines(monkeypatch: pytest.MonkeyPatch, capsys):
    with FakeRkv() as node:
        lines = [
            {"op": "put", "key": "6b", "value": "76"},
            {"op": "get", "key": "6b"},
            {"op": "get", "key": "00"},
            {"op": "scan", "start": "", "end": None, "limit": 5},
            {"op": "put", "key": "610000", "value": ""},
            {"op": "delete", "key": "6b"},
            {"op": "scan", "start": "61", "end": "7a", "limit": 5},
        ]
        bad = ["not json", json.dumps({"op": "put"}), json.dumps({"op": "fly"})]
        monkeypatch.setattr("sys.argv", ["rkv", "--addrs", node.addr, "--timeout-ms", "2000"])
        text = "".join(json.dumps(x) + "\n" for x in lines) + "".join(b + "\n" for b in bad)
        monkeypatch.setattr("sys.stdin", io.StringIO(text))
        rkv.main()
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out[:4] == [
        {"ok": True},
        {"ok": True, "value": "76"},
        {"ok": True, "value": None},
        {"ok": True, "kvs": [["6b", "76"]]},
    ]
    assert out[4]["ok"] is False and out[4]["error"] == "rejected"
    assert out[5:7] == [{"ok": True}, {"ok": True, "kvs": []}]
    # A line the driver cannot read is answered, and the driver keeps going.
    assert [(x["ok"], x["error"]) for x in out[7:]] == [(False, "bad_request")] * 3


def test_ci_pins_the_storage_engine_action_and_its_source_to_one_commit():
    """The action's version and the source it builds are two fields; a bump
    that moves one and not the other would build one commit's cluster with
    another commit's scripts."""
    import re

    ci = (Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml").read_text()
    uses = re.findall(r"uses: Savi-Swar/storage-engine/\.github/actions/rkv-cluster@(\S+)", ci)
    refs = re.findall(r"rkv-cluster@\S+\n\s+with:\n\s+ref: (\S+)", ci)
    assert len(uses) == 1 and uses == refs
    assert re.fullmatch(r"[0-9a-f]{40}", uses[0]), "a full commit SHA, not a branch"
