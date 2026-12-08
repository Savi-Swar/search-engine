"""A client for rkv, the replicated key-value store in Savi-Swar/storage-engine.

The wire protocol is storage-engine's ``docs/protocol.md``; this module follows
its reference client (``src/replicated/client.rs``) for one shard, which is
what a fresh cluster serves:

- a frame is ``len u32 LE (tag + payload) | tag u8 | payload``; integers are
  LEB128 varints and byte strings are a varint length plus the bytes;
- one request is in flight per connection, and frames are read until the
  response with the request's id arrives (answers to earlier attempts are
  skipped);
- ``NotLeader`` with a hint moves to the hint; with no hint, or after a
  connection error, the next replica is tried after a backoff (10 ms doubling
  to 200 ms); ``Timeout`` retries the same replica after the same backoff. All
  of it until the call's deadline;
- every Put and Delete carries a session trailer (a random session id and a
  write number that a retry reuses), so a retried write is applied once;
- ``Error`` is a refusal and is not retried, and neither is a request this
  module cannot encode (a negative scan limit, say): that is a ``ValueError``
  at once;
- ``WrongShard`` and ``Frozen`` are refusals too (``Rejected``): this client
  speaks to one unsharded cluster, like the reference client, so on a split
  cluster every key outside the first shard fails.

``tests/test_rkv.py`` checks the encoder and decoder against storage-engine's
golden frames (``tests/fixtures/rkv-protocol-vectors.json``). Run as a program it
is the driver for storage-engine's conformance kit
(``scripts/rkv_conformance.py --driver "python -m search_engine.rkv"``): one
JSON request per stdin line, one JSON reply per stdout line, byte strings in
hex.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import secrets
import socket
import struct
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

TAG_REQUEST, TAG_RESPONSE, TAG_HELLO = 2, 3, 4
PUT, DELETE, GET, SCAN = 1, 2, 3, 4
OK, VALUE_ABSENT, VALUE, KVS, NOT_LEADER, TIMEOUT, ERROR, WRONG_SHARD, FROZEN = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    9,
)
MAX_FRAME = 256 << 20
REQUEST_NAMES = {PUT: "put", DELETE: "delete", GET: "get", SCAN: "scan"}


class RkvError(Exception):
    """A call that did not succeed."""


class Rejected(RkvError):
    """The server refused the request (an ``Error`` response); not retried."""


class Unavailable(RkvError):
    """No node answered before the client's timeout."""


# -- encoding ---------------------------------------------------------------


def varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("varints are unsigned")
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _bytes(b: bytes) -> bytes:
    return varint(len(b)) + b


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def u8(self) -> int:
        if self.pos >= len(self.data):
            raise ValueError("truncated frame")
        self.pos += 1
        return self.data[self.pos - 1]

    def varint(self) -> int:
        n = shift = 0
        while True:
            byte = self.u8()
            n |= (byte & 0x7F) << shift
            if byte < 0x80:
                return n
            shift += 7
            if shift > 63:
                raise ValueError("varint longer than 64 bits")

    def bytes(self) -> bytes:
        n = self.varint()
        if self.pos + n > len(self.data):
            raise ValueError("truncated frame")
        self.pos += n
        return self.data[self.pos - n : self.pos]

    def done(self) -> bool:
        return self.pos == len(self.data)


def frame(tag: int, payload: bytes) -> bytes:
    return struct.pack("<I", len(payload) + 1) + bytes([tag]) + payload


def encode_hello(cluster: int) -> bytes:
    return frame(TAG_HELLO, varint(cluster))


def encode_request(
    id: int,
    kind: int,
    *,
    key: bytes = b"",
    value: bytes = b"",
    start: bytes = b"",
    end: bytes = b"",
    limit: int = 0,
    session: tuple[int, int] | None = None,
) -> bytes:
    """One Request frame. ``session`` is ``(session_id, seq)`` on a write."""
    body = varint(id) + bytes([kind])
    if kind == PUT:
        body += _bytes(key) + _bytes(value)
    elif kind in (DELETE, GET):
        body += _bytes(key)
    elif kind == SCAN:
        body += _bytes(start) + _bytes(end) + varint(limit)
    else:
        raise ValueError(f"unknown request kind {kind}")
    if session is not None:
        if kind not in (PUT, DELETE):
            raise ValueError("only writes take a session")
        body += varint(session[0]) + varint(session[1])
    return frame(TAG_REQUEST, body)


def encode_response(id: int, body: int, **f: Any) -> bytes:
    """One Response frame (what a server sends; the tests' fake server uses it)."""
    out = varint(id) + bytes([body])
    if body == VALUE:
        out += _bytes(f["value"])
    elif body == KVS:
        out += varint(len(f["kvs"])) + b"".join(_bytes(k) + _bytes(v) for k, v in f["kvs"])
    elif body == NOT_LEADER:
        out += _bytes((f.get("hint") or "").encode())
    elif body == ERROR:
        out += _bytes(f["message"].encode())
    elif body == WRONG_SHARD:
        out += varint(f["shard"]) + _bytes(f["start"]) + _bytes(f["end"])
        out += varint(len(f["addrs"])) + b"".join(_bytes(a.encode()) for a in f["addrs"])
    elif body == FROZEN:
        out += varint(f["into"])
    elif body not in (OK, VALUE_ABSENT, TIMEOUT):
        raise ValueError(f"unknown response body {body}")
    return frame(TAG_RESPONSE, out)


def decode_frame(data: bytes) -> dict[str, Any]:
    """A whole frame as a dict: ``type`` plus that frame's fields.

    Types: ``hello``; the requests ``put``, ``delete``, ``get``, ``scan``; the
    responses ``ok``, ``value``, ``kvs``, ``not_leader``, ``timeout``,
    ``error``, ``wrong_shard``, ``frozen``. Raises ``ValueError`` on bytes
    that are not one well-formed frame.
    """
    if len(data) < 5:
        raise ValueError("truncated frame")
    (n,) = struct.unpack("<I", data[:4])
    if n != len(data) - 4:
        raise ValueError("frame length does not match")
    return decode_payload(data[4], data[5:])


def decode_payload(tag: int, payload: bytes) -> dict[str, Any]:
    r = _Reader(payload)
    out: dict[str, Any]
    if tag == TAG_HELLO:
        out = {"type": "hello", "cluster": r.varint()}
    elif tag == TAG_REQUEST:
        out = _decode_request(r)
    elif tag == TAG_RESPONSE:
        out = _decode_response(r)
    else:
        raise ValueError(f"unknown frame tag {tag}")
    if not r.done():
        raise ValueError("bytes after the end of the frame")
    return out


def _decode_request(r: _Reader) -> dict[str, Any]:
    id, kind = r.varint(), r.u8()
    if kind not in REQUEST_NAMES:
        raise ValueError(f"unknown request kind {kind}")
    out: dict[str, Any] = {"type": REQUEST_NAMES[kind], "id": id}
    if kind == SCAN:
        out |= {"start": r.bytes(), "end": r.bytes(), "limit": r.varint()}
        return out
    out["key"] = r.bytes()
    if kind == PUT:
        out["value"] = r.bytes()
    if kind in (PUT, DELETE) and not r.done():
        out["session"] = (r.varint(), r.varint())
    return out


def _decode_response(r: _Reader) -> dict[str, Any]:
    id, body = r.varint(), r.u8()
    if body == OK:
        return {"type": "ok", "id": id}
    if body == VALUE_ABSENT:
        return {"type": "value", "id": id, "value": None}
    if body == VALUE:
        return {"type": "value", "id": id, "value": r.bytes()}
    if body == KVS:
        return {"type": "kvs", "id": id, "kvs": [(r.bytes(), r.bytes()) for _ in range(r.varint())]}
    if body == NOT_LEADER:
        return {"type": "not_leader", "id": id, "hint": r.bytes().decode() or None}
    if body == TIMEOUT:
        return {"type": "timeout", "id": id}
    if body == ERROR:
        return {"type": "error", "id": id, "message": r.bytes().decode(errors="replace")}
    if body == WRONG_SHARD:
        shard, start, end = r.varint(), r.bytes(), r.bytes()
        addrs = [r.bytes().decode() for _ in range(r.varint())]
        return {
            "type": "wrong_shard",
            "id": id,
            "shard": shard,
            "start": start,
            "end": end,
            "addrs": addrs,
        }
    if body == FROZEN:
        return {"type": "frozen", "id": id, "into": r.varint()}
    raise ValueError(f"unknown response body {body}")


# -- client -----------------------------------------------------------------


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("connection closed")
        buf += chunk
    return bytes(buf)


def read_frame(s: socket.socket) -> tuple[int, bytes]:
    (n,) = struct.unpack("<I", _recv_exact(s, 4))
    if n < 1 or n > MAX_FRAME:
        raise ConnectionError(f"bad frame length {n}")
    data = _recv_exact(s, n)
    return data[0], data[1:]


def _split_addr(addr: str) -> tuple[str, int]:
    host, _, port = addr.rpartition(":")
    return host.strip("[]"), int(port)


class Client:
    """A blocking client for one rkv shard. Safe to share between threads
    (calls run one at a time, as one session allows one write in flight).

    Not safe to share across ``fork()``: both processes would send writes with
    the same session id and write numbers, and the cluster answers the second
    one Ok as a retry without applying it. Make a new client in the child."""

    def __init__(
        self,
        addrs: list[str],
        timeout: float = 10.0,
        rpc_timeout: float = 2.0,
        connect_timeout: float = 0.3,
        cluster: int = 0,
    ) -> None:
        if not addrs:
            raise ValueError("a client needs at least one address")
        self.addrs = list(addrs)
        self.timeout = timeout
        self.rpc_timeout = rpc_timeout
        self.connect_timeout = connect_timeout
        self.cluster = cluster
        self._cur = 0
        self._conn: socket.socket | None = None
        self._next_id = 1
        self._session_id = secrets.randbits(64)
        self._seq = 0
        self._lock = threading.Lock()

    # The four operations.

    def put(self, key: bytes, value: bytes) -> None:
        self._call(PUT, key=key, value=value)

    def delete(self, key: bytes) -> None:
        self._call(DELETE, key=key)

    def get(self, key: bytes) -> bytes | None:
        return self._call(GET, key=key)["value"]

    def scan(
        self, start: bytes, end: bytes | None = None, limit: int = 1000
    ) -> list[tuple[bytes, bytes]]:
        """At most ``limit`` rows with keys in ``[start, end)``, in key order;
        ``end=None`` is unbounded."""
        return self._call(SCAN, start=start, end=end or b"", limit=limit)["kvs"]

    def scan_all(
        self, start: bytes, end: bytes | None = None, page: int = 256
    ) -> Iterator[tuple[bytes, bytes]]:
        """Every row in ``[start, end)``, fetched ``page`` rows at a time (each
        page is its own read, not one snapshot of the range). A ``page``
        below 1 is a ``ValueError`` here, not at the first row."""
        if page < 1:
            raise ValueError(f"page must be 1 or more, got {page}")
        return self._pages(start, end, page)

    def _pages(self, start: bytes, end: bytes | None, page: int) -> Iterator[tuple[bytes, bytes]]:
        while True:
            rows = self.scan(start, end, page)
            yield from rows
            if len(rows) < page:
                return
            start = rows[-1][0] + b"\x00"

    def close(self) -> None:
        with self._lock:
            self._drop()

    # The retry loop.

    def _drop(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(OSError):
                self._conn.close()
            self._conn = None

    def _rotate(self) -> None:
        self._drop()
        self._cur = (self._cur + 1) % len(self.addrs)

    def _switch_to(self, addr: str) -> None:
        self._drop()
        if addr not in self.addrs:
            self.addrs.append(addr)
        self._cur = self.addrs.index(addr)

    def _connect(self) -> socket.socket:
        if self._conn is None:
            s = socket.create_connection(_split_addr(self.addrs[self._cur]), self.connect_timeout)
            try:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(self.rpc_timeout)
                if self.cluster:
                    s.sendall(encode_hello(self.cluster))
                    tag, payload = read_frame(s)
                    theirs = decode_payload(tag, payload)
                    if theirs.get("type") != "hello" or theirs["cluster"] != self.cluster:
                        raise ConnectionError(
                            f"{self.addrs[self._cur]} is not in cluster {self.cluster:x}"
                        )
            except BaseException:
                s.close()
                raise
            self._conn = s
        return self._conn

    def _attempt(self, id: int, request: bytes) -> dict[str, Any]:
        s = self._connect()
        s.sendall(request)
        while True:
            tag, payload = read_frame(s)
            if tag != TAG_RESPONSE:
                raise ConnectionError(f"unexpected frame tag {tag}")
            resp = decode_payload(tag, payload)
            if resp["id"] == id:
                return resp
            # Otherwise: the answer to an earlier attempt; keep reading.

    def _call(self, kind: int, **fields: Any) -> dict[str, Any]:
        with self._lock:
            session = None
            if kind in (PUT, DELETE):
                self._seq += 1
                session = (self._session_id, self._seq)
            return self._call_session(kind, session, fields)

    def _call_session(
        self, kind: int, session: tuple[int, int] | None, fields: dict[str, Any]
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout
        last = "no attempt"
        backoff = 0.010
        while time.monotonic() < deadline:
            id = self._next_id
            self._next_id += 1
            wait = backoff
            # Outside the try: a request that cannot be encoded is the
            # caller's mistake, not something a retry can fix.
            request = encode_request(id, kind, session=session, **fields)
            try:
                resp = self._attempt(id, request)
            except (OSError, ValueError) as e:
                last = f"{self.addrs[self._cur]}: {e}"
                self._rotate()
            else:
                t = resp["type"]
                if t == "not_leader" and resp["hint"]:
                    last = f"redirected to {resp['hint']}"
                    self._switch_to(resp["hint"])
                    time.sleep(0.005)
                    continue
                if t == "not_leader":
                    last = f"{self.addrs[self._cur]} has no leader"
                    self._rotate()
                elif t == "timeout":
                    last = f"{self.addrs[self._cur]} timed out"
                elif t == "error":
                    raise Rejected(resp["message"])
                elif t in ("wrong_shard", "frozen"):
                    raise Rejected(f"{t}: this client speaks to one unsharded cluster")
                else:
                    return resp
            time.sleep(max(0.0, min(wait, deadline - time.monotonic())))
            backoff = min(backoff * 2, 0.200)
        raise Unavailable(last)


# -- conformance driver -----------------------------------------------------


def _drive(client: Client, req: dict[str, Any]) -> dict[str, Any]:
    op = req["op"]
    if op == "put":
        client.put(bytes.fromhex(req["key"]), bytes.fromhex(req["value"]))
        return {"ok": True}
    if op == "delete":
        client.delete(bytes.fromhex(req["key"]))
        return {"ok": True}
    if op == "get":
        v = client.get(bytes.fromhex(req["key"]))
        return {"ok": True, "value": None if v is None else v.hex()}
    if op == "scan":
        end = None if req.get("end") is None else bytes.fromhex(req["end"])
        rows = client.scan(bytes.fromhex(req["start"]), end, int(req["limit"]))
        return {"ok": True, "kvs": [[k.hex(), v.hex()] for k, v in rows]}
    raise ValueError(f"unknown op {op!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="rkv conformance driver (JSON lines)")
    ap.add_argument("--addrs", required=True, help="comma-separated client addresses")
    ap.add_argument("--timeout-ms", type=int, default=10_000)
    ap.add_argument("--rpc-timeout-ms", type=int, default=2_000)
    args = ap.parse_args()
    client = Client(
        args.addrs.split(","),
        timeout=args.timeout_ms / 1000,
        rpc_timeout=args.rpc_timeout_ms / 1000,
    )
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = _drive(client, json.loads(line))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            # As the reference driver: a line it cannot read gets an answer,
            # not an exit.
            reply = {"ok": False, "error": "bad_request", "message": str(e)}
        except Rejected as e:
            reply = {"ok": False, "error": "rejected", "message": str(e)}
        except Unavailable as e:
            reply = {"ok": False, "error": "unavailable", "message": str(e)}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
