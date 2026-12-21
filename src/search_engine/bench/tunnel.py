"""A WireGuard star between GitHub runners: the hub and its shard runners.

Ported from exchange-engine's ``scripts/multihost_probe.py`` (PR 136), which
showed two hosted runners can reach each other with no account, no spend and
no relay: a UDP hole punch through each runner's NAT, then kernel WireGuard on
the punched port. Here one hub holds a peer per shard runner on its one port.
Standard library only, so it runs (``python3 -I .../tunnel.py``) before the
package is built.

Each runner:
  1. makes a WireGuard key as root into a root-only file (``KEY_FILE``); this
     process only ever reads the public key, since the logs are public;
  2. binds one UDP port and asks two STUN servers for its public mapping
     (the same address from both: the NAT maps per source port, the case where
     a punch can work), and writes its address card to ``--addr-out``;
  3. waits for its peers' cards in ``--peer-dir`` (``<role>.json``; the
     workflow moves them between jobs as run artifacts), refreshing its
     mapping with STUN every ``KEEPALIVE_S`` so it does not idle out;
  4. pings every peer's mapping from the socket and answers their pings;
  5. closes the socket and brings up ``wg0`` on the same port with a peer for
     every card, then pings each peer's tunnel address.

``down`` removes the interface and shreds the key.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

MAGIC = 0x2112A442
STUN_SERVERS = (("stun.l.google.com", 19302), ("stun.cloudflare.com", 3478))
KEY_FILE = "/etc/wireguard/shard-hosts.key"
KEEPALIVE_S = 20.0
ECHO_PORT, MSG = 40100, 48


def tunnel_ip(role: str) -> str:
    """hub: 10.99.0.1; shardJ: 10.99.0.(11 + J)."""
    if role == "hub":
        return "10.99.0.1"
    if role.startswith("shard") and role[5:].isdigit() and int(role[5:]) < 200:
        return f"10.99.0.{11 + int(role[5:])}"
    raise ValueError(f"unknown role {role!r}")


# ------------------------------------------------------------------- STUN


def stun_request(txid: bytes) -> bytes:
    return struct.pack("!HHI", 0x0001, 0, MAGIC) + txid


def parse_mapped(data: bytes, txid: bytes) -> tuple[str, int] | None:
    """XOR-MAPPED-ADDRESS (or MAPPED-ADDRESS) of a STUN binding success."""
    if len(data) < 20 or data[8:20] != txid:
        return None
    mtype, length, cookie = struct.unpack("!HHI", data[:8])
    if mtype != 0x0101 or cookie != MAGIC:
        return None
    i, end, plain = 20, 20 + length, None
    while i + 4 <= min(end, len(data)):
        atype, alen = struct.unpack("!HH", data[i : i + 4])
        v = data[i + 4 : i + 4 + alen]
        if atype in (0x0020, 0x8020) and len(v) >= 8 and v[1] == 1:
            port = struct.unpack("!H", v[2:4])[0] ^ (MAGIC >> 16)
            ip = struct.unpack("!I", v[4:8])[0] ^ MAGIC
            return socket.inet_ntoa(struct.pack("!I", ip)), port
        if atype == 0x0001 and len(v) >= 8 and v[1] == 1:
            plain = socket.inet_ntoa(v[4:8]), struct.unpack("!H", v[2:4])[0]
        i += 4 + alen + (-alen % 4)
    return plain


def stun(sock: socket.socket, server: tuple[str, int], tries: int = 4) -> dict:
    try:
        addr = (socket.gethostbyname(server[0]), server[1])
    except OSError as e:
        return {"server": f"{server[0]}:{server[1]}", "error": f"resolve: {e}"}
    sock.setblocking(True)
    for _ in range(tries):
        txid = os.urandom(12)
        sock.sendto(stun_request(txid), addr)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            sock.settimeout(max(0.01, deadline - time.monotonic()))
            try:
                data, src = sock.recvfrom(2048)
            except TimeoutError:
                break
            m = parse_mapped(data, txid) if src == addr else None
            if m:
                return {"server": f"{server[0]}:{server[1]}", "mapped": list(m)}
    return {"server": f"{server[0]}:{server[1]}", "error": "no answer"}


def eim(maps: list[dict]) -> bool | None:
    """True: two STUN servers saw one public address and port from one socket;
    False: they differed; None: fewer than two answers."""
    got = [tuple(m["mapped"]) for m in maps if "mapped" in m]
    return None if len(got) < 2 else len(set(got)) == 1


def private_ip() -> str | None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 53))  # no packet is sent
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


# ------------------------------------------------------------------- punch


def rtt_summary(rtts: list[float]) -> dict:
    if not rtts:
        return {"n": 0}
    q = sorted(rtts)
    return {
        "n": len(q),
        "min_ms": round(q[0], 3),
        "p50_ms": round(statistics.median(q), 3),
        "p99_ms": round(q[min(len(q) - 1, int(0.99 * len(q)))], 3),
        "max_ms": round(q[-1], 3),
    }


def punch(sock: socket.socket, peers: dict[str, tuple[str, int]], seconds: float, me: str) -> dict:
    """Ping every peer's mapping every 100 ms for ``seconds``; answer every
    ping; time our pongs. Per peer: pings sent and received, pongs, RTTs."""
    by_addr = {addr: name for name, addr in peers.items()}
    stats = {n: {"sent": 0, "pings_received": 0, "rtts": []} for n in peers}
    sock.setblocking(False)
    t0 = next_send = time.monotonic()
    while (now := time.monotonic()) - t0 < seconds:
        if now >= next_send:
            for name, addr in peers.items():
                sock.sendto(f"ping {me} {time.monotonic():.9f}".encode(), addr)
                stats[name]["sent"] += 1
            next_send += 0.1
        try:
            data, src = sock.recvfrom(2048)
        except BlockingIOError:
            time.sleep(0.002)
            continue
        parts = data.decode(errors="replace").split()
        if len(parts) == 3 and parts[0] == "ping" and parts[1] != me:
            if parts[1] in stats:
                stats[parts[1]]["pings_received"] += 1
            sock.sendto(f"pong {parts[1]} {parts[2]}".encode(), src)
        elif len(parts) == 3 and parts[0] == "pong" and parts[1] == me:
            name = by_addr.get(src)
            if name is not None:
                stats[name]["rtts"].append((time.monotonic() - float(parts[2])) * 1e3)
    return {
        n: {
            "sent": s["sent"],
            "pings_received": s["pings_received"],
            "pongs": len(s["rtts"]),
            "rtt": rtt_summary(s["rtts"]),
        }
        for n, s in stats.items()
    }


# --------------------------------------------------------------- WireGuard


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def new_key() -> str:
    """Root makes the private key straight into a root-only file; only the
    public key comes back."""
    sh("sudo", "sh", "-c", f"umask 077; mkdir -p /etc/wireguard; wg genkey > {KEY_FILE}")
    return sh("sudo", "sh", "-c", f"wg pubkey < {KEY_FILE}")


def wg_up(me: str, port: int, peers: dict[str, dict]) -> None:
    sh("sudo", "ip", "link", "add", "wg0", "type", "wireguard")
    sh("sudo", "wg", "set", "wg0", "listen-port", str(port), "private-key", KEY_FILE)
    for name, card in peers.items():
        sh(
            "sudo", "wg", "set", "wg0", "peer", card["wg_pub"],
            "endpoint", f"{card['public_ip']}:{card['mapped_port']}",
            "allowed-ips", tunnel_ip(name) + "/32", "persistent-keepalive", "1",
        )  # fmt: skip
    sh("sudo", "ip", "addr", "add", tunnel_ip(me) + "/24", "dev", "wg0")
    sh("sudo", "ip", "link", "set", "wg0", "up")


def down() -> dict:
    """Remove ``wg0`` and shred the key; says whether the key is gone."""
    subprocess.run(["sudo", "ip", "link", "del", "wg0"], capture_output=True)
    subprocess.run(["sudo", "sh", "-c", f"test -f {KEY_FILE} && shred -u {KEY_FILE}"])
    gone = subprocess.run(["sudo", "test", "!", "-e", KEY_FILE]).returncode == 0
    return {"key_removed": gone}


def ping(ip: str, n: int = 20) -> dict:
    out = subprocess.run(
        ["ping", "-c", str(n), "-i", "0.2", "-W", "2", "-q", ip], capture_output=True, text=True
    ).stdout
    res: dict = {"received": 0}
    for line in out.splitlines():
        if "received" in line:
            res["received"] = int(line.split(",")[1].split()[0])
        if "rtt" in line and "=" in line:
            mn, avg, mx, _md = line.split("=")[1].split()[0].split("/")
            res.update(min_ms=float(mn), avg_ms=float(avg), max_ms=float(mx))
    return res


def ping_until(ip: str, wait_s: float, sleep=time.sleep, clock=time.monotonic) -> dict:
    """Ping ``ip`` in rounds of 3 until one answers or ``wait_s`` passes, then
    measure with 20 pings. A peer still punching holds the port for a while,
    and the far end's tunnel may come up later than this one."""
    t0 = clock()
    tries = 0
    while True:
        tries += 1
        if ping(ip, 3)["received"] > 0:
            first = round(clock() - t0, 1)
            return {**ping(ip), "first_answer_s": first, "tries": tries}
        if clock() - t0 > wait_s:
            return {"received": 0, "first_answer_s": None, "tries": tries}
        sleep(1.0)


# ------------------------------------------------------ TCP ping-pong, echo


def echo_server(ip: str, port: int = ECHO_PORT) -> None:
    """Echo every ``MSG``-byte message back, one connection after another."""
    import threading

    ls = socket.create_server((ip, port), reuse_port=False)

    def serve(c: socket.socket) -> None:
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with c:
            while (d := c.recv(MSG, socket.MSG_WAITALL)) and len(d) == MSG:
                c.sendall(d)

    def loop() -> None:
        while True:
            c, _ = ls.accept()
            threading.Thread(target=serve, args=(c,), daemon=True).start()

    threading.Thread(target=loop, daemon=True).start()


def pingpong(ip: str, n: int = 200, port: int = ECHO_PORT) -> dict:
    """``n`` round trips of one ``MSG``-byte message over TCP."""
    c = socket.create_connection((ip, port), timeout=10)
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    msg, rtts = b"x" * MSG, []
    with c:
        for _ in range(n):
            t = time.perf_counter()
            c.sendall(msg)
            c.recv(MSG, socket.MSG_WAITALL)
            rtts.append((time.perf_counter() - t) * 1e3)
    return rtt_summary(rtts)


# -------------------------------------------------------------------- main


def make_card(u: socket.socket, role: str, port: int, pub: str) -> dict:
    """This runner's address card: its public mapping from two STUN servers
    and its WireGuard public key."""
    maps = [stun(u, s) for s in STUN_SERVERS]
    ports = {tuple(m["mapped"]) for m in maps if "mapped" in m}
    return {
        "role": role,
        "private_ip": private_ip(),
        "udp_port": port,
        "stun": maps,
        "public_ip": next(iter(ports))[0] if ports else None,
        "mapped_port": next(iter(ports))[1] if len(ports) == 1 else None,
        "endpoint_independent_mapping": eim(maps),
        "wg_pub": pub,
    }


def write_card(path: Path, card: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(card))
    tmp.replace(path)


def up(a: argparse.Namespace) -> dict:
    pub = new_key()
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    u.bind(("0.0.0.0", a.udp_port))
    card = make_card(u, a.role, a.udp_port, pub)
    if not a.card_after_peers:
        write_card(a.addr_out, card)
    out: dict = {"me": card, "refreshes": []}

    t0 = last = time.monotonic()
    want = {p: a.peer_dir / f"{p}.json" for p in a.peers}
    while not all(f.exists() for f in want.values()):
        if time.monotonic() - t0 > a.peer_wait_s:
            out["error"] = f"peers never arrived: {[p for p, f in want.items() if not f.exists()]}"
            return out
        if time.monotonic() - last > KEEPALIVE_S:
            r = stun(u, STUN_SERVERS[0])
            out["refreshes"].append(r.get("mapped"))
            last = time.monotonic()
        time.sleep(0.5)
    out["peer_wait_s"] = round(time.monotonic() - t0, 1)
    if a.card_after_peers:  # a fresh mapping, published once every peer is waiting
        card = out["me"] = make_card(u, a.role, a.udp_port, pub)
        write_card(a.addr_out, card)
    if any(
        m is not None and tuple(m) != (card["public_ip"], card["mapped_port"])
        for m in out["refreshes"]
    ):
        out["mapping_moved"] = True
    peers = {p: json.loads(f.read_text()) for p, f in want.items()}
    out["peers"] = {
        p: {k: c.get(k) for k in ("public_ip", "mapped_port", "endpoint_independent_mapping")}
        for p, c in peers.items()
    }
    bad = [
        p
        for p, c in peers.items()
        if not (c.get("public_ip") and c.get("mapped_port") and c.get("wg_pub"))
    ]
    if bad or not card["mapped_port"]:
        out["error"] = f"no single mapped UDP port: {bad or [a.role]}"
        return out
    out["punch"] = punch(
        u, {p: (c["public_ip"], c["mapped_port"]) for p, c in peers.items()}, a.seconds, a.role
    )
    u.close()  # the tunnel takes this port, and with it the punched mapping
    try:
        wg_up(a.role, a.udp_port, peers)
    except subprocess.CalledProcessError as e:
        out["error"] = f"wg: {e.cmd[:4]}: {e.stderr[-400:]}"
        return out
    out["tunnel_ip"] = tunnel_ip(a.role)
    out["ping"] = {p: ping_until(tunnel_ip(p), a.wg_wait_s) for p in peers}
    if not all(r["received"] > 0 for r in out["ping"].values()):
        out["error"] = "a peer does not answer through the tunnel"
    return out


def parser_args_for_test(
    role: str, peers: list[str], addr_out: Path, peer_dir: Path, out: Path,
    udp_port: int, seconds: float, card_after_peers: bool,
) -> argparse.Namespace:  # fmt: skip
    """``up``'s arguments, for the rendezvous test."""
    return argparse.Namespace(
        role=role, peers=peers, addr_out=addr_out, peer_dir=peer_dir, out=out,
        udp_port=udp_port, seconds=seconds, peer_wait_s=30, card_after_peers=card_after_peers,
        wg_wait_s=5,
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("up")
    u.add_argument("--role", required=True)
    u.add_argument("--peers", nargs="+", required=True)
    u.add_argument("--addr-out", type=Path, required=True)
    u.add_argument("--peer-dir", type=Path, required=True)
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--udp-port", type=int, default=40000)
    u.add_argument("--seconds", type=float, default=30)
    u.add_argument(
        "--wg-wait-s", type=float, default=180, help="how long a peer may take to answer"
    )
    u.add_argument("--peer-wait-s", type=float, default=1500)
    u.add_argument(
        "--card-after-peers",
        action="store_true",
        help="publish this card only once every peer's card is in (the hub)",
    )
    sub.add_parser("down")
    a = ap.parse_args(argv)
    if a.cmd == "down":
        print(json.dumps(down()))
        return 0
    out = up(a)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("TUNNEL_JSON " + json.dumps(out), flush=True)
    return 1 if "error" in out else 0


if __name__ == "__main__":
    sys.exit(main())
