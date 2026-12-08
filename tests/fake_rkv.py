"""An in-process stand-in for one rkv node, for tests of the client.

It speaks the client protocol (frames from :mod:`search_engine.rkv`) over a
real TCP socket and keeps its rows in a dict. It follows the rules a client
depends on: writes with a session are applied once per ``(session, seq)``,
a key containing ``00 00`` is refused, scans return rows in key order. Knobs
make it misbehave on purpose:

- ``leader``: answer every request with ``NotLeader`` and this hint
  (``""`` for no hint);
- ``timeouts``: answer the next N requests with ``Timeout`` without applying;
- ``drop_replies``: apply the next N requests, then close the connection
  without answering (a reply lost on the way back);
- ``stale_first``: before every answer, send an answer with another id.

It is not rkv: no replication, no durability. The real thing runs in CI
(``store: rkv``) from storage-engine's ``rkv-cluster`` action.
"""

from __future__ import annotations

import contextlib
import socket
import threading

from search_engine import rkv


class FakeRkv:
    def __init__(self, rows: dict[bytes, bytes] | None = None) -> None:
        self.rows: dict[bytes, bytes] = {} if rows is None else rows
        self.applied: dict[int, int] = {}  # session id -> last seq applied
        self.requests: list[dict] = []
        self.leader: str | None = None
        self.timeouts = 0
        self.drop_replies = 0
        self.stale_first = False
        self._lock = threading.Lock()
        self._sock = socket.create_server(("127.0.0.1", 0))
        self.addr = f"127.0.0.1:{self._sock.getsockname()[1]}"
        self._closed = False
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self._closed = True
        # Wakes a blocked accept on Linux; macOS refuses it on a listener.
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()

    def __enter__(self) -> FakeRkv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _accept(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            if self._closed:
                conn.close()
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        with conn:
            try:
                while True:
                    tag, payload = rkv.read_frame(conn)
                    if tag == rkv.TAG_HELLO:
                        conn.sendall(rkv.encode_hello(7))
                        continue
                    reply = self._handle(rkv.decode_payload(tag, payload))
                    if reply is None:
                        return
                    conn.sendall(reply)
            except (OSError, ValueError):
                return

    def _handle(self, req: dict) -> bytes | None:
        with self._lock:
            self.requests.append(req)
            id = req["id"]
            stale = rkv.encode_response(id + 1_000_000, rkv.OK) if self.stale_first else b""
            if self.leader is not None:
                return stale + rkv.encode_response(id, rkv.NOT_LEADER, hint=self.leader)
            if self.timeouts > 0:
                self.timeouts -= 1
                return stale + rkv.encode_response(id, rkv.TIMEOUT)
            reply = self._apply(req)
            if self.drop_replies > 0:
                self.drop_replies -= 1
                return None
            return stale + reply

    def _apply(self, req: dict) -> bytes:
        id, t = req["id"], req["type"]
        if t == "scan":
            rows = sorted(
                (k, v)
                for k, v in self.rows.items()
                if k >= req["start"] and (not req["end"] or k < req["end"])
            )
            return rkv.encode_response(id, rkv.KVS, kvs=rows[: req["limit"]])
        key = req["key"]
        if not key:
            return rkv.encode_response(id, rkv.ERROR, message="invalid key")
        if b"\x00\x00" in key:
            return rkv.encode_response(id, rkv.ERROR, message="key contains 00 00")
        if t == "get":
            if key not in self.rows:
                return rkv.encode_response(id, rkv.VALUE_ABSENT)
            return rkv.encode_response(id, rkv.VALUE, value=self.rows[key])
        session = req.get("session")
        if session is not None:
            if session[1] <= self.applied.get(session[0], 0):
                return rkv.encode_response(id, rkv.OK)  # a retry: already applied
            self.applied[session[0]] = session[1]
        if t == "put":
            self.rows[key] = req["value"]
        else:
            self.rows.pop(key, None)
        return rkv.encode_response(id, rkv.OK)
