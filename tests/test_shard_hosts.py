"""bench/shard_hosts + bench/tunnel: four shard runners over WireGuard."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import socket
import struct
import threading
from pathlib import Path

import pytest
from proc_tree import Recorder, kill, wait_gone
from test_marco_v2_scale import FILES, PER_FILE, make_tar, write_queries

from search_engine.bench import evaluator_ab, shard50m, shard_hosts, tunnel, util
from search_engine.bench.shard50m import plan_bounds, plan_ranges
from search_engine.bench.shard_hosts import CLAIMS, score, sub_bounds, values


def _files(names: list[str]) -> list[dict]:
    return [{"name": n, "offset": 0, "size": 1} for n in names]


def _view(plan: list[list[dict]]) -> list[list[tuple]]:
    return [[(s["member"]["name"], s["skip"], s["take"], s["to_end"]) for s in p] for p in plan]


# ------------------------------------------------------------------ plans


def test_sub_bounds_cut_a_range_at_part_boundaries() -> None:
    assert sub_bounds(0, 30, 10, 2) == [(0, 20), (20, 30)]
    assert sub_bounds(30, 60, 10, 4) == [(30, 40), (40, 50), (50, 60)]
    # 12.5M in parts of 500k over four workers: 7, 6, 6 and 6 parts
    b = sub_bounds(12_500_000, 25_000_000, 500_000, 4)
    assert [(hi - lo) // 500_000 for lo, hi in b] == [7, 6, 6, 6]
    assert b[0][0] == 12_500_000 and b[-1][1] == 25_000_000
    assert all(a[1] == c[0] for a, c in itertools.pairwise(b))
    # a last part shorter than the others stays the last part
    assert sub_bounds(0, 25, 10, 2) == [(0, 20), (20, 25)]
    with pytest.raises(ValueError, match="part boundary"):
        sub_bounds(5, 25, 10, 2)


def test_plan_bounds_reads_each_range_and_plan_ranges_is_its_equal_case() -> None:
    files = _files(["a", "b", "c"])
    counts = {"a": 40, "b": 40, "c": 40}
    assert _view(plan_bounds(files, counts, [(10, 50), (50, 120)])) == [
        [("a", 10, 30, True), ("b", 0, 10, False)],
        [("b", 10, 30, True), ("c", 0, 40, True)],
    ]
    for shards, total in ((4, 100), (2, 80), (3, 120)):
        size = total // shards
        assert plan_ranges(files, counts, shards, total) == plan_bounds(
            files, counts, [(j * size, (j + 1) * size) for j in range(shards)]
        )
    with pytest.raises(ValueError, match="out of order"):
        plan_bounds(files, counts, [(0, 50), (40, 60)])
    with pytest.raises(ValueError, match="out of order"):
        plan_bounds(files, counts, [(10, 10)])
    with pytest.raises(ValueError, match="under 130"):
        plan_bounds(files, counts, [(0, 130)])


# ----------------------------------------------------------------- tunnel


def test_tunnel_addresses() -> None:
    assert tunnel.tunnel_ip("hub") == "10.99.0.1"
    assert [tunnel.tunnel_ip(f"shard{j}") for j in range(4)] == [
        "10.99.0.11",
        "10.99.0.12",
        "10.99.0.13",
        "10.99.0.14",
    ]
    for bad in ("shard", "shardx", "client", "shard300"):
        with pytest.raises(ValueError):
            tunnel.tunnel_ip(bad)


def test_stun_answer_is_parsed_and_checked() -> None:
    txid = bytes(range(12))
    port, ip = 54321, "20.1.2.3"
    xport = port ^ (tunnel.MAGIC >> 16)
    xip = struct.unpack("!I", socket.inet_aton(ip))[0] ^ tunnel.MAGIC
    attr = struct.pack("!HHBBHI", 0x0020, 8, 0, 1, xport, xip)
    msg = struct.pack("!HHI", 0x0101, len(attr), tunnel.MAGIC) + txid + attr
    assert tunnel.parse_mapped(msg, txid) == (ip, port)
    assert tunnel.parse_mapped(msg, bytes(12)) is None  # another transaction
    assert tunnel.parse_mapped(b"\x01\x01" + msg[2:4] + b"\0\0\0\0" + msg[8:], txid) is None
    assert tunnel.eim([{"mapped": [ip, port]}, {"mapped": [ip, port]}]) is True
    assert tunnel.eim([{"mapped": [ip, port]}, {"mapped": [ip, port + 1]}]) is False
    assert tunnel.eim([{"mapped": [ip, port]}, {"error": "no answer"}]) is None


def test_punch_between_two_sockets_times_round_trips_per_peer() -> None:
    socks = {n: socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for n in ("hub", "shard0")}
    for s in socks.values():
        s.bind(("127.0.0.1", 0))
    addr = {n: s.getsockname() for n, s in socks.items()}
    out: dict = {}

    def side(me: str, other: str) -> None:
        out[me] = tunnel.punch(socks[me], {other: addr[other]}, 0.6, me)

    ts = [threading.Thread(target=side, args=p) for p in (("hub", "shard0"), ("shard0", "hub"))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for s in socks.values():
        s.close()
    for me, other in (("hub", "shard0"), ("shard0", "hub")):
        r = out[me][other]
        assert r["sent"] >= 5 and r["pings_received"] >= 4 and r["pongs"] >= 4
        assert 0 <= r["rtt"]["min_ms"] <= r["rtt"]["p50_ms"] <= r["rtt"]["max_ms"] < 100


def test_tcp_pingpong_over_the_echo_server() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    tunnel.echo_server("127.0.0.1", port)
    r = tunnel.pingpong("127.0.0.1", 50, port)
    assert r["n"] == 50 and r["min_ms"] <= r["p50_ms"] <= r["p99_ms"] <= r["max_ms"]
    assert tunnel.rtt_summary([]) == {"n": 0}
    assert tunnel.rtt_summary([3.0, 1.0, 2.0])["p50_ms"] == 2.0


def test_the_private_key_never_leaves_root() -> None:
    """Only the public key is read back; the private key is made and shredded
    by root, and no line of the tunnel module prints or returns it."""
    src = Path(tunnel.__file__).read_text()
    assert "wg genkey > {KEY_FILE}" in src and "wg pubkey < {KEY_FILE}" in src
    assert "umask 077" in src and "shred -u {KEY_FILE}" in src
    for word in ("cat ", "private_key", "showconf"):
        assert word not in src


# ---------------------------------------------------------------- scoring


def _run(**over: float) -> dict:
    """A synthetic hub record whose every claim holds."""
    p99 = {
        "W": 95.0,
        "S1L": 51.0,
        "S1R": 75.0,
        **{k: v for k, v in over.items() if k in ("W", "S1L", "S1R")},
    }
    arms = {
        a: {
            "queries": 8184,
            "p50_ms": v / 8,
            "p99_ms": v,
            "p99.9_ms": v * 2,
            "mean_ms": v / 6,
            "p99_first_ms": v,
            "p99_second_ms": v * over.get("repeat", 1.0),
        }
        for a, v in p99.items()
    }
    net = {f"shard{j}": {"p50_ms": 30.0 + j} for j in range(4)}
    r = {
        "queries": {"dev": 3903, "dev2": over.get("dev2", 4281)},
        "same_files": [True, True, True, over.get("same", 1.0) == 1.0],
        "one_client": {
            "arms": arms,
            "major_faults": over.get("faults", 0),
            "check": {
                "not_equal_to_w": {"S1L": 0, "S1R": int(over.get("bad", 0))},
                "w_not_equal_to_in_process": 0,
                "not_200": 0,
            },
        },
        "network_before": {"pingpong": copy.deepcopy(net)},
        "network_after": {"pingpong": copy.deepcopy(net)},
        "remotes": [{"calibration": {"total_ms": 100.0}, "cpu": "x"} for _ in range(4)],
        "calibration_local": [{"total_ms": 80.0} for _ in range(4)],
        "machine": {"cpu": "y"},
        "loaded_summary": {"S1R": {"4": {"p99_ms": over.get("loaded", 80.0)}}},
    }
    r["summary"] = shard_hosts.summary(r)
    return r


def test_summary_nets_out_the_slowest_tunnel_and_records_cpus() -> None:
    s = _run()["summary"]
    assert s["slowest_tunnel_pingpong_p50_ms"] == 33.0
    assert s["s1r_net_p99_ms"] == 42.0 and s["s1r_gross_p99_ms"] == 75.0
    assert s["s1r_loaded_net_p99_ms"] == 47.0
    assert s["remote_over_hub_cpu_time"] == [1.25] * 4
    assert s["remote_cpus"] == ["x"] * 4 and s["hub_cpu"] == "y"
    r = _run()
    r["network_after"]["pingpong"]["shard2"]["p50_ms"] = 40.0  # mean of 32 and 40
    assert shard_hosts.summary(r)["slowest_tunnel_pingpong_p50_ms"] == 36.0


def test_every_claim_holds_on_a_good_run_and_each_fails_past_its_bound() -> None:
    assert all(c["held"] for c in score(_run()))
    cases = {
        "exact": {"bad": 1},
        "queries": {"dev2": 4280},
        "same_files": {"same": 0.0},
        "s1r_net_p99_ms": {"S1R": 83.5, "S1L": 59.5},
        "s1r_net_over_s1l_p99": {"S1R": 79.5},
        "s1l_p99_ms": {"S1L": 70.5},
        "w_p99_ms": {"W": 141.0},
        "s1r_loaded_net_p99_ms": {"loaded": 98.5},
        "p99_repeat": {"repeat": 1.2},
        "major_faults": {"faults": 101},
    }
    assert set(cases) == {c[0] for c in CLAIMS}
    for cid, over in cases.items():
        missed = {c["id"] for c in score(_run(**over)) if not c["held"]}
        assert missed == {cid}, (cid, missed)


def test_unknown_faults_and_a_missing_loaded_row_fail_their_claims() -> None:
    r = _run()
    r["one_client"]["major_faults"] = None
    r["loaded_summary"] = {}
    r["summary"] = shard_hosts.summary(r)
    missed = {c["id"] for c in score(r) if not c["held"]}
    assert missed == {"major_faults", "s1r_loaded_net_p99_ms"}
    assert values(r)["s1r_loaded_net_p99_ms"] == float("inf")


def test_outcome_refuses_a_prediction_with_other_claims(tmp_path: Path) -> None:
    (tmp_path / "shard_hosts.json").write_text(json.dumps(_run()))
    pred = {"claims": [{"id": c, "what": w, "op": op, "bound": b} for c, w, op, b in CLAIMS]}
    (tmp_path / "shard_hosts_prediction.json").write_text(json.dumps(pred))
    (tmp_path / "shard_hosts_outcome.json").write_text(json.dumps({"reading": "kept"}))
    o = shard_hosts.outcome(tmp_path)
    assert (o["held"], o["of"], o["reading"]) == (len(CLAIMS), len(CLAIMS), "kept")
    pred["claims"][3]["bound"] = 40.0
    (tmp_path / "shard_hosts_prediction.json").write_text(json.dumps(pred))
    with pytest.raises(ValueError, match=r"not shard_hosts\.CLAIMS"):
        shard_hosts.outcome(tmp_path)


# ------------------------------------------------------------- end to end


def _built() -> bool:
    try:
        shard50m.shard_binary(), shard50m.coordinator_binary()
        from search_engine.bench.loadgen import binary as loadgen_binary

        loadgen_binary()
    except (FileNotFoundError, OSError):
        return False
    return True


def _quiet_base(span: int) -> int:
    """A base port whose next ``span`` ports are free and below the kernel's
    ephemeral range, so neither a free port the hub asks the kernel for nor an
    outgoing connection can take a shard role's fixed port before the role
    binds it (CI 51115524614: shard1 never served while the hub waited)."""
    import contextlib
    import random

    lo = 32768
    with contextlib.suppress(OSError, ValueError, IndexError):
        lo = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    rng = random.Random()
    for _ in range(200):
        base = rng.randrange(20000, min(lo, 32768) - span)
        try:
            for k in range(span):
                with socket.socket() as s:
                    s.bind(("127.0.0.1", base + k))
        except OSError:
            continue
        return base
    raise RuntimeError("no free run of ports below the ephemeral range")


def _port_holders(ports: list[int]) -> list[str]:
    """The sockets on these local ports, with their processes, from ``ss``
    (Linux) or ``lsof``; empty when neither is there."""
    import shutil
    import subprocess

    want = {f":{p}" for p in ports}
    if shutil.which("ss"):
        cmd = ["ss", "-tanp"]
    elif shutil.which("lsof"):
        cmd = ["lsof", "-nP", "-iTCP"]
    else:
        return []
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        " ".join(line.split())
        for line in out.splitlines()
        if any(f"{w} " in line + " " or f"{w}->" in line for w in want)
    ]


@pytest.mark.skipif(not _built(), reason="se-shard, se-coordinator and se-loadgen not built")
def test_a_small_run_end_to_end_with_local_shard_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(util, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(evaluator_ab, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.delenv("OUT", raising=False)
    monkeypatch.delenv("SE_KEEP_DIR", raising=False)
    tar = tmp_path / "v2.tar"
    make_tar(tar)
    write_queries(tmp_path / "q")
    counts = tmp_path / "counts.json"
    counts.write_text(json.dumps({f"msmarco_passage_{f:02d}.gz": PER_FILE for f in range(FILES)}))
    base = _quiet_base(24)
    ports = [base, base + 10, base + 20]  # each role j adds j to every port
    args = shard_hosts.parser().parse_args(["hub", "--local"])
    args = argparse.Namespace(
        **{
            **vars(args),
            "limit": FILES * PER_FILE,
            "part_docs": 10,
            "workers": 2,
            "tar": tar,
            "counts": counts,
            "data_root": tmp_path / "data" / "hub",
            "queries_root": tmp_path / "q",
            "queries_dir": tmp_path / "q",
            "work_dir": tmp_path / "work" / "hub",
            "shard_threads": 1,
            "remote_threads": 1,
            "shard_port": ports[0],
            "control_port": ports[1],
            "echo_port": ports[2],
            "remote_wait_s": 120,
            "warm_threads": 2,
            "pings": 20,
            "save_every": 2,
            "clients": [2],
            "rounds": 1,
            "seconds": 0.5,
            "warmup": 0.1,
            "out": "shard_hosts_e2e",
        }
    )
    fixed = [p + j for p in ports for j in range(4)]
    seen: list[str] = []
    done = threading.Event()

    def watch() -> None:  # who holds a role's port while the hub waits
        while not done.wait(5):
            seen[:] = _port_holders(fixed)

    threading.Thread(target=watch, daemon=True).start()
    import os
    from multiprocessing import resource_tracker

    rec = Recorder(os.getpid())  # every process the run starts, to check its teardown
    try:
        r = shard_hosts.run_hub(args)
        # this process's multiprocessing helper lives as long as the process
        tracker = getattr(resource_tracker._resource_tracker, "_pid", None)
        started = {(p, s) for p, s in rec.stop() if p != tracker}
        left = wait_gone(started, 2.0)
        assert not left, f"still running 2 s after the run returned: {rec.describe(left)}"
        assert len(started) >= 13  # the hub's five se-shards, four roles, their four se-shards
    except Exception as e:
        # on macOS the cleanup's killpg can raise EPERM over the timeout; find it
        cause: BaseException | None = e
        while cause is not None and not isinstance(cause, TimeoutError):
            cause = cause.__context__
        if cause is None:
            raise
        raise AssertionError(f"{cause}; the roles' ports {fixed} were last held by: {seen}") from e
    finally:
        done.set()
        # only if the check above failed: the run's own processes, never the tracker
        tracker = getattr(resource_tracker._resource_tracker, "_pid", None)
        kill({(p, s) for p, s in rec.stop() if p != tracker})
    assert r["phase"] == "done" and r["shard_docs"] == [30] * 4
    # every query, not only the judged ones
    assert sum(r["queries"].values()) == r["one_client"]["done"] > 0
    assert r["same_files"] == [True] * 4
    oc = r["one_client"]
    assert oc["check"]["not_200"] == 0 and oc["check"]["w_not_equal_to_in_process"] == 0
    assert oc["check"]["not_equal_to_w"] == {"S1L": 0, "S1R": 0}
    assert {x["arm"] for x in r["loaded"]} == set(shard_hosts.ARMS)
    assert all(x["errors"] == 0 for x in r["loaded"])
    assert set(r["network_before"]["pingpong"]) == {f"shard{j}" for j in range(4)}
    assert len(r["summary"]["remote_over_hub_cpu_time"]) == 4
    v = values(r)
    assert v["exact"] == 0 and v["same_files"] == 0
    res = tmp_path / "results"
    assert (res / "shard_hosts_e2e.json").exists()
    for j in range(4):
        rec = json.loads((res / f"shard_hosts_e2e_shard{j}.json").read_text())
        assert rec["phase"] == "done" and rec["stopped_by_hub"] is True
        assert rec["shard"]["docs"] == 30
    assert not (tmp_path / "work" / "hub").exists()


def _card(port: int | None, region: str | None = "eastus2") -> dict:
    return {
        "public_ip": "192.0.2.1", "mapped_port": port, "wg_pub": "k",
        "facts": {"cloud": "azure", "region": region},
    }  # fmt: skip


def test_assign_takes_one_region_with_a_hub_and_every_shard_in_slot_order() -> None:
    cards = {k: _card(1000 + k) for k in range(8)}
    cards[1]["mapped_port"] = None  # a per-destination NAT
    cards[4]["wg_pub"] = ""
    cards[0]["facts"]["region"] = "westus2"  # alone in its region
    cards[7]["facts"]["region"] = "EastUS2"  # case differs, same region
    assert tunnel.assign(cards, 4) == {
        0: "spare", 1: "spare", 2: "hub", 3: "shard0", 4: "spare", 5: "shard1", 6: "shard2",
        7: "shard3",
    }  # fmt: skip
    # the order the cards came in does not matter
    assert tunnel.assign(dict(reversed(cards.items())), 4) == tunnel.assign(cards, 4)
    cards[6]["mapped_port"] = None
    assert tunnel.assign(cards, 4) == {}  # four usable in eastus2: too few
    cards[0]["facts"]["region"] = "eastus2"
    assert tunnel.assign(cards, 4)[0] == "hub"  # five again
    cards[0]["facts"]["region"] = None
    assert tunnel.assign(cards, 4) == {}  # a slot with no region is never chosen


def test_assign_takes_the_region_with_the_most_slots_then_the_lowest_slot() -> None:
    regions = ["c", "a", "b", "a", "b", "a", "b", "a", "b", "a", "b"]
    cards = {k: _card(1000 + k, r) for k, r in enumerate(regions)}
    roles = tunnel.assign(cards, 4)  # five each in a and b: a holds slot 1
    assert [k for k, r in roles.items() if r != "spare"] == [1, 3, 5, 7, 9]
    cards[0]["facts"]["region"] = "b"  # now six in b
    assert [k for k, r in tunnel.assign(cards, 4).items() if r == "hub"] == [0]


def test_election_on_loopback_skips_a_per_destination_nat_and_connects_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four slots on loopback elect a hub and two shards; slot 1's two STUN
    answers differ (a per-destination NAT), so it is the spare. The workflow's
    artifact moves are a thread that writes ``COMPLETE`` once every card is
    in. Keys and wg are stubbed."""
    ports = {}
    for k in range(4):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            ports[k] = s.getsockname()[1]

    def fake_stun(sock: socket.socket, server: tuple, tries: int = 4) -> dict:
        port = sock.getsockname()[1]
        if port == ports[1]:  # another mapped port for each STUN server
            return {"mapped": ["127.0.0.1", 20000 + tunnel.STUN_SERVERS.index(server)]}
        return {"mapped": ["127.0.0.1", port]}

    monkeypatch.setattr(tunnel, "new_key", lambda: "pub")
    monkeypatch.setattr(tunnel, "runner_facts", lambda: {"cloud": "test", "region": "r"})
    monkeypatch.setattr(tunnel, "stun", fake_stun)
    monkeypatch.setattr(tunnel, "private_ip", lambda: "127.0.0.1")
    brought_up: dict = {}
    monkeypatch.setattr(
        tunnel, "wg_up", lambda me, port, peers: brought_up.update({me: sorted(peers)})
    )
    monkeypatch.setattr(tunnel, "ping", lambda ip, n=20: {"received": n})
    cards, peers = tmp_path / "cards", {k: tmp_path / f"peers{k}" for k in ports}
    late_dir = tmp_path / "peers4"
    stop = threading.Event()

    def mover() -> None:  # every slot gets every in-time card, then COMPLETE
        while not stop.is_set():
            have = sorted(cards.glob("slot*.json")) if cards.exists() else []
            if len(have) == len(ports):
                for d in [*peers.values(), late_dir]:
                    d.mkdir(parents=True, exist_ok=True)
                    for f in have:
                        (d / f.name).write_text(f.read_text())
                    # slot 4 was still queued at the deadline: left out
                    (d / "COMPLETE").write_text(json.dumps(sorted(ports)))
                return
            stop.wait(0.05)

    out: dict = {}

    def side(k: int) -> None:
        a = argparse.Namespace(
            slot=k, slots=5, shards=2, addr_out=cards / f"slot{k}.json",
            peer_dir=peers.get(k, late_dir),
            out=tmp_path / f"slot{k}.out", udp_port=ports.get(k, 0), seconds=1.0,
            peer_wait_s=30, wg_wait_s=5,
        )  # fmt: skip
        if k == 4:
            a.addr_out = tmp_path / "late" / "slot4.json"  # uploaded after the deadline
        out[k] = tunnel.elect(a)

    threads = [threading.Thread(target=side, args=(k,)) for k in [*ports, 4]]
    threads.append(threading.Thread(target=mover, daemon=True))
    for t in threads:
        t.start()
    for t in threads[:-1]:
        t.join(30)
    stop.set()
    roles = {0: "hub", 1: "spare", 2: "shard0", 3: "shard1"}
    for k, role in roles.items():
        assert "error" not in out[k], out[k]
        assert out[k]["role"] == role and out[k]["roles"] == roles
    assert "punch" not in out[1] and "spare" not in brought_up
    assert sorted(out[0]["punch"]) == ["shard0", "shard1"]
    assert all(p["pongs"] > 0 for p in out[0]["punch"].values()), out[0]["punch"]
    assert brought_up == {"hub": ["shard0", "shard1"], "shard0": ["hub"], "shard1": ["hub"]}
    assert out[2]["tunnel_ip"] == tunnel.tunnel_ip("shard0")
    assert out[0]["spares"] == 1 and out[0]["in_time"] == [0, 1, 2, 3]
    # the late slot stands down without a role in anyone's election
    assert out[4]["role"] == "spare" and out[4]["late"] is True and "roles" not in out[4]
    assert all(out[0]["slots"][k]["facts"] == {"cloud": "test", "region": "r"} for k in ports)
    assert out[0]["region"] == "r"


def test_no_region_with_enough_slots_stands_every_slot_down_without_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tunnel, "new_key", lambda: "pub")
    monkeypatch.setattr(tunnel, "runner_facts", lambda: {"region": "eastus2"})
    monkeypatch.setattr(tunnel, "private_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(tunnel, "stun", lambda sock, server, tries=4: {"mapped": ["127.0.0.1", 9]})
    peer = tmp_path / "peers"
    peer.mkdir()
    (peer / "slot1.json").write_text(json.dumps(_card(2000, "westus")))
    (peer / "COMPLETE").touch()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    a = argparse.Namespace(
        slot=0, slots=2, shards=1, addr_out=tmp_path / "slot0.json", peer_dir=peer,
        out=tmp_path / "o", udp_port=port, seconds=1.0, peer_wait_s=5, wg_wait_s=1,
    )  # fmt: skip
    r = tunnel.elect(a)
    # two usable slots, one region each: no region holds a hub and a shard
    assert "error" not in r and r["role"] == "spare" and r["roles"] == {}
    assert r["aborted"] == "no region with 2 slots a punch can reach" and r["region"] is None
    assert r["spares"] == 2  # no shard work ran on either slot


def test_runner_facts_read_the_cpu_and_go_on_when_no_metadata_service_answers(
    tmp_path: Path,
) -> None:
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: AMD EPYC 9V74 80-Core Processor\n")
    with socket.socket() as s:  # a closed local port: both services refuse at once
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    f = tunnel.runner_facts(str(info), dead, timeout=1.0)
    assert f["cpu_model"] == "AMD EPYC 9V74 80-Core Processor"
    assert f["cloud"] is None and f["region"] is None and f["cpus"] >= 1


def test_the_workflow_runs_only_on_its_branch_and_always_removes_the_key() -> None:
    wf = (Path(__file__).parents[1] / ".github/workflows/shard-hosts.yml").read_text()
    head = wf[wf.index("\non:") : wf.index("\npermissions:")]
    assert "branches: [claude/shard-hosts-run, claude/shard-hosts-dry]" in head
    assert "workflow_dispatch" in head
    assert "pull_request" not in head and "main" not in head
    assert f"slot: {list(range(16))}" in wf and "SLOTS: 16" in wf
    # a spare builds nothing; only the elected roles run
    real = " && env.TUNNEL_ONLY != 'true'"
    assert wf.count(f"if: env.ROLE != 'spare'{real}\n") == 5
    assert f"if: env.ROLE == 'hub'{real}\n" in wf
    assert f"if: startsWith(env.ROLE, 'shard'){real}\n" in wf
    # the dry run (tunnel only) builds and times nothing, and may fail without a red run
    dry = "github.ref_name == 'claude/shard-hosts-dry'"
    assert f"continue-on-error: ${{{{ {dry} }}}}" in wf and f"TUNNEL_ONLY: ${{{{ {dry} }}}}" in wf
    assert wf.count("cargo build") == 1 and wf.count("shard_hosts ") == 2
    # the election's cards are those GitHub received before a deadline from the
    # run's start, so no slot waits on one still queued (dry run 50812695430)
    assert "CARD_DEADLINE_S: 600" in wf and ".run_started_at" in wf
    # a push registers the run without a runner; `gh run rerun` starts it once
    # 16 runner slots are free, and each attempt reads only its own cards
    assert "    if: github.run_attempt != '1'\n" in wf
    assert 'endswith("-a\\(env.ATTEMPT)")' in wf
    assert "name: card-slot${{ matrix.slot }}-a${{ github.run_attempt }}" in wf
    assert '[ "$(date -d "$created" +%s)" -lt "$deadline" ]' in wf
    assert "> peers/COMPLETE.tmp" in wf and "mv peers/COMPLETE.tmp peers/COMPLETE" in wf
    teardown = wf[wf.index("- name: Remove the WireGuard interface and key") :]
    assert "if: always()" in teardown.split("run:")[0]
    assert (
        "tunnel.py down" in teardown and "sudo test ! -e /etc/wireguard/shard-hosts.key" in teardown
    )
    assert tunnel.KEY_FILE == "/etc/wireguard/shard-hosts.key"
    # what leaves a runner: address cards and the results directory, nothing else
    paths = [line.split("path:", 1)[1].strip() for line in wf.splitlines() if "path:" in line]
    assert paths == ["cards/slot${{ matrix.slot }}.json", "out/"]


def test_the_prediction_is_the_scorers_claims_and_its_basis_the_committed_runs() -> None:
    def j(name: str) -> dict:
        return json.loads((util.RESULTS_DIR / f"{name}.json").read_text())

    pred, s50, p50 = j("shard_hosts_prediction"), j("shard50m"), j("shard50m_prediction")
    assert [(c["id"], c["what"], c["op"], c["bound"]) for c in pred["claims"]] == [
        tuple(c) for c in CLAIMS
    ]
    b, m = pred["basis"], pred["model"]
    arms = s50["one_client"]["arms"]
    assert b["shard50m_one_client_p99_ms"] == {"W": arms["W"]["p99_ms"], "S1": arms["S1"]["p99_ms"]}
    assert b["shard50m_queries"] == 5777 and b["shard50m_cpu"] == s50["machine"]["cpu"]
    assert b["per_shard_work_of_whole"] == p50["model"]["per_shard_work_of_whole"]
    assert b["in_process_one_client_p99_ms"] == p50["basis"]["in_process_one_client_p99_ms"]
    cpu = sorted(b["in_process_one_client_p99_ms"].values())
    assert b["slow_over_fast_cpu_p99"] == cpu[1] / cpu[0]
    speed = b["per_shard_work_of_whole"] / (arms["S1"]["p99_ms"] / arms["W"]["p99_ms"])
    assert m["four_shard_thread_speed_measured"] == speed
    assert m["s1r_lone_thread_p99_ms"] == arms["S1"]["p99_ms"] * speed
    lo, hi = m["s1r_net_p99_ms_estimate_range"]
    assert (round(lo, 1), round(hi, 1)) == (33.0, 41.1)
    assert hi < 50.0 and m["s1r_over_s1l_estimate_range"][1] < 0.9
    assert "33 to 41 ms" in pred["expectations"] and "0.64 to 0.80" in pred["expectations"]
    assert pred["decisive"] == ["exact", "s1r_net_p99_ms"] and pred["pushed_before_the_run"]


def test_ping_until_waits_for_a_late_peer_and_gives_up_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run 50797964126: a shard pinged 4 s while the hub still punched on its
    port, gave up, and tore its tunnel down. Now each side waits."""
    now = [0.0]
    answers_from = [5.0]
    calls: list[int] = []

    def fake_ping(ip: str, n: int = 20) -> dict:
        calls.append(n)
        now[0] += 0.6 * n
        return {"received": n if now[0] >= answers_from[0] else 0}

    monkeypatch.setattr(tunnel, "ping", fake_ping)
    clock, sleep = (lambda: now[0]), (lambda s: now.__setitem__(0, now[0] + s))
    r = tunnel.ping_until("10.99.0.1", 180, sleep=sleep, clock=clock)
    assert r["received"] == 20 and r["tries"] == 3 and r["first_answer_s"] == 7.4
    assert calls == [3, 3, 3, 20]  # rounds of 3 until an answer, then the measurement
    calls.clear()
    now[0], answers_from[0] = 0.0, 1e9
    r = tunnel.ping_until("10.99.0.1", 10, sleep=sleep, clock=clock)
    assert r == {"received": 0, "first_answer_s": None, "tries": 4}
    assert 20 not in calls


@pytest.mark.parametrize("cloud", ["azure", "aws"])
def test_runner_facts_name_the_cloud_and_region_from_its_metadata_service(
    tmp_path: Path, cloud: str
) -> None:
    import http.server

    class Imds(http.server.BaseHTTPRequestHandler):
        def reply(self, code: int, body: str = "") -> None:
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self) -> None:
            if self.path.startswith("/metadata/instance/compute/location"):
                ok = cloud == "azure" and self.headers.get("Metadata") == "true"
                return self.reply(200, "eastus2\n") if ok else self.reply(404)
            if self.path == "/latest/meta-data/placement/region":
                ok = self.headers.get("X-aws-ec2-metadata-token") == "tok"
                return self.reply(200, "us-west-2") if ok else self.reply(401)
            self.reply(404)

        def do_PUT(self) -> None:
            if cloud == "aws" and self.path == "/latest/api/token":
                return self.reply(200, "tok")
            self.reply(404)

        def log_message(self, *a: object) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Imds)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        f = tunnel.runner_facts(str(tmp_path / "none"), f"http://127.0.0.1:{srv.server_port}")
    finally:
        srv.shutdown()
    want = {"azure": ("azure", "eastus2"), "aws": ("aws", "us-west-2")}[cloud]
    assert (f["cloud"], f["region"]) == want and f["cpu_model"] is None


def test_no_other_workflow_runs_on_the_shard_hosts_branches() -> None:
    """profile/try-shard-hosts-tunnel also ran wand-profile.yml (`profile/**`),
    13 jobs a push, three times before it was seen."""
    import fnmatch
    import re

    wf_dir = Path(__file__).parents[1] / ".github/workflows"
    ours = ["claude/shard-hosts-run", "claude/shard-hosts-dry"]
    seen = 0
    for f in sorted(wf_dir.glob("*.yml")):
        if f.name == "shard-hosts.yml":
            continue
        # every workflow here writes its push branches as one flow list
        for m in re.finditer(r"^\s+branches:\s*\[(.*)\]\s*$", f.read_text(), re.M):
            for p in (x.strip().strip("'\"") for x in m.group(1).split(",")):
                seen += 1
                for branch in ours:
                    assert not fnmatch.fnmatchcase(branch, p.replace("**", "*")), (f.name, p)
    assert seen >= 6  # main twice, sweep/**, hnsw-x86/**, profile/**, xproc/**


def test_the_addendum_names_the_frozen_prediction_and_the_harness_as_run() -> None:
    """The addendum (pushed before any attempt that times) fixes which attempt
    scores and describes the harness the workflow runs; its facts are the
    workflow's and the election's own, so neither can drift from it."""
    import hashlib

    root = Path(__file__).parents[1]
    add = json.loads((root / "results/shard_hosts_prediction_addendum.json").read_text())
    pred = (root / "results/shard_hosts_prediction.json").read_bytes()
    assert add["prediction_sha256"] == hashlib.sha256(pred).hexdigest()
    assert add["addendum_to"] == "results/shard_hosts_prediction.json"
    rule = add["scored_attempt"]
    assert "first attempt" in rule and "phase 'warm' or later" in rule
    assert "never scored" in rule and "the prediction is spent" in rule
    wf = (root / ".github/workflows/shard-hosts.yml").read_text()
    h = add["harness"]
    slots = int(wf.split("SLOTS: ", 1)[1].split()[0])
    deadline = int(wf.split("CARD_DEADLINE_S: ", 1)[1].split()[0])
    assert h["slots"].startswith(f"{slots} jobs") and f"slot 0 to {slots - 1}" in h["slots"]
    assert f"within {deadline} s (CARD_DEADLINE_S)" in h["cards"]
    assert (
        "if: github.run_attempt != '1'" in h["start"]
        and "    if: github.run_attempt != '1'\n" in wf
    )
    assert "at least 16 of the account's 20" in h["start"]
    assert "claude/shard-hosts-dry" in h["dry_runs"] and "claude/shard-hosts-dry" in wf
    assert "punch each other's mappings for 30 s" in h["tunnel"] and "--seconds 30" in wf
    assert "up to 180 s" in h["tunnel"]
    for failed in ("50797964126", "50801234697"):
        assert failed in add["why"]
    for dry in ("50805372885", "50807842156", "50812695430"):
        assert dry in add["listed_in_the_outcome"]


def test_every_kept_election_replays_through_assign():
    """results/shard_hosts_runs.json (scripts/shard_hosts_runs.py) keeps each
    attempt's slots, since a rerun replaces the run's artifacts. Every attempt
    run under the one-region election must give the same hub and shards, or
    the same stand-down, when its slots go through tunnel.assign again."""
    runs = json.loads((Path(__file__).parents[1] / "results/shard_hosts_runs.json").read_text())
    one_region = [x for x in runs["attempts"] if x["elected_region"] or x["aborted"]]
    assert {(x["run"], x["attempt"]) for x in one_region} >= {
        (50812695430, 1),
        (50823155021, 2),
        (50825647395, 2),
        (50825647395, 3),
    }
    for x in one_region:
        assert len(x["slots"]) == 16
        cards = {
            s["slot"]: {"facts": {"region": s["region"]}}
            | ({"public_ip": "ip", "mapped_port": 1, "wg_pub": "k"} if s["single_mapping"] else {})
            for s in x["slots"]
        }
        roles = tunnel.assign(cards, 4)
        recorded = {s["slot"]: s["role"] for s in x["slots"] if s["role"] != "spare"}
        assert {k: v for k, v in roles.items() if v != "spare"} == recorded, x["run"]
        assert bool(x["aborted"]) == (not roles)
        assert (max(x["usable_by_region"].values()) >= 5) == bool(roles)
        if roles:
            assert {s["region"].lower() for s in x["slots"] if s["role"] != "spare"} == {
                x["elected_region"].lower()
            }


def test_usable_by_region_is_counted_from_the_slots():
    runs = json.loads((Path(__file__).parents[1] / "results/shard_hosts_runs.json").read_text())
    for x in runs["attempts"]:
        want: dict[str, int] = {}
        for s in x["slots"]:
            if s["single_mapping"] and s["region"]:
                want[s["region"].lower()] = want.get(s["region"].lower(), 0) + 1
        assert x["usable_by_region"] == want, (x["run"], x["attempt"])


def _scored() -> tuple[dict, dict, dict]:
    res = Path(__file__).parents[1] / "results"
    return tuple(
        json.loads((res / f"shard_hosts{s}.json").read_text()) for s in ("", "_outcome", "_runs")
    )


def test_the_outcome_is_the_scored_attempts_score():
    """The scored attempt, by the addendum's rule, is the first on the run branch
    whose hub got to 'warm': every earlier attempt stood down or was skipped."""
    r, o, runs = _scored()
    assert r["phase"] == "done" and r["machine"]["extension_build"] == "release"
    assert o["claims"] == shard_hosts.score(r)
    assert (o["held"], o["of"]) == (sum(c["held"] for c in o["claims"]), len(o["claims"]))
    tries = [x for x in runs["attempts"] if x["branch"] == "claude/shard-hosts-run"]
    assert [x["attempt"] for x in tries] == [2, 3, 4, 5]
    assert all(x["aborted"] for x in tries[:-1]) and not tries[-1]["aborted"]
    last = tries[-1]
    assert (last["run"], last["attempt"], last["head_sha"]) == (
        o["run"]["workflow_run"],
        o["run"]["attempt"],
        o["run"]["sha"],
    )
    assert last["run_started_at"] == o["run"]["run_started_at"]
    hub = next(s for s in last["slots"] if s["role"] == "hub")
    assert hub["cpu_model"] == r["machine"]["cpu"] == o["run"]["hub_cpu"]
    shards = sorted(
        (s for s in last["slots"] if s["role"].startswith("shard")), key=lambda s: s["role"]
    )
    assert [s["cpu_model"] for s in shards] == [x["cpu"] for x in r["remotes"]]
    assert {s["region"].lower() for s in [*shards, hub]} == {last["elected_region"]}


def outcome_fragments() -> list[str]:
    """Every number in the outcome's reading, disclosures and decision, rebuilt
    from the run, the prediction and the runs table."""
    r, _, runs = _scored()
    p = json.loads((Path(__file__).parents[1] / "results/shard_hosts_prediction.json").read_text())
    oc, s = r["one_client"], r["summary"]
    a, ld, cal = oc["arms"], r["loaded_summary"], s["remote_over_hub_cpu_time"]
    lo, hi = p["model"]["s1r_net_p99_ms_estimate_range"]
    n = sum(r["queries"].values())
    rt = r["tcp_during_pass"]["hub"]["retrans_segs"] + sum(
        x["retrans_segs"] for x in r["tcp_during_pass"]["remotes"]
    )
    stood = [max(x["usable_by_region"].values()) for x in runs["attempts"] if x["aborted"]]
    return [
        f"a p99 of {a['S1R']['p99_ms']:.1f} ms gross and {s['s1r_net_p99_ms']:.1f} ms net",
        f"median ping-pong ({s['slowest_tunnel_pingpong_p50_ms']:.2f} ms), over all {n:,}",
        f"against {a['S1L']['p99_ms']:.1f} ms for the same four shards on the hub",
        f"and {a['W']['p99_ms']:.1f} ms for the whole index",
        f"({n - oc['check']['identical_to_w']['S1R']} queries differ only in which tied passage",
        f"{lo:.0f} to {hi:.0f} ms net, held",
        f"S1R took {s['s1r_net_p99_ms'] / a['S1L']['p99_ms']:.3f} of S1L's p99 net",
        f"S1R served {ld['S1R']['4']['qps']:.0f} q/s with a p99 of "
        f"{ld['S1R']['4']['p99_ms']:.1f} ms "
        f"({s['s1r_loaded_net_p99_ms']:.1f} net)",
        f"W {ld['W']['4']['qps']:.0f} q/s and {ld['W']['4']['p99_ms']:.1f} ms",
        f"S1L {ld['S1L']['4']['qps']:.0f} q/s and {ld['S1L']['4']['p99_ms']:.1f} ms",
        f"{ld['S1R']['8']['qps']:.0f} q/s at a p99 of {ld['S1R']['8']['p99_ms']:.1f} ms",
        f"retransmitted {rt} TCP segments",
        f"took {oc['major_faults']} major faults",
        f"took {', '.join(f'{x:.2f}' for x in cal)} times the same pass on the hub",
        f"was {max(cal) / min(cal):.2f} times the fastest",
        f"(largest region {', '.join(map(str, stood[:-1]))} and {stood[-1]} usable slots)",
        f"one client's p99 at 50M through four shard hosts is {s['s1r_net_p99_ms']:.1f} ms net",
        f"({a['S1R']['p99_ms']:.1f} ms gross)",
        *(f"{x['run_started_at'][11:]}" for x in runs["attempts"] if x["run"] == 50825647395),
    ]


def test_the_outcome_reading_matches_the_run():
    _, o, _ = _scored()
    text = " ".join([o["reading"], *o["disclosures"], o["decision"]])
    missing = [x for x in outcome_fragments() if x not in text]
    assert missing == [], missing


def test_the_records_summaries_recompute_from_their_inputs():
    """The one-client arms from the raw timings, the loaded rows' summary and
    the hub's summary, each by the harness's own function."""
    import gzip

    r, _, _ = _scored()
    res = Path(__file__).parents[1] / "results"
    raw = json.loads(gzip.decompress((res / "shard_hosts_raw.json.gz").read_bytes()))
    assert len(raw["qid"]) == len(set(raw["qid"])) == sum(r["queries"].values())
    assert all(len(v) == len(raw["qid"]) for v in raw["ms"].values())
    got = shard50m.summarize_pass(raw["ms"])
    assert got["arms"] == r["one_client"]["arms"]
    assert got["paired"] == r["one_client"]["paired"]
    assert shard50m.loaded_summary(r["loaded"], shard_hosts.ARMS) == r["loaded_summary"]
    assert shard_hosts.summary(r) == r["summary"]


def test_the_outcome_run_block_is_the_scored_attempts():
    r, o, runs = _scored()
    last = next(
        x
        for x in runs["attempts"]
        if x["attempt"] == o["run"]["attempt"] and x["run"] == o["run"]["workflow_run"]
    )
    hub = next(s for s in last["slots"] if s["role"] == "hub")
    shards = sorted(
        (s for s in last["slots"] if s["role"].startswith("shard")), key=lambda s: s["role"]
    )
    assert o["run"]["region"] == f"{hub['cloud']} {last['elected_region']}"
    assert o["run"]["hub_cpu"] == hub["cpu_model"]
    assert o["run"]["shard_cpus"] == [s["cpu_model"] for s in shards] == r["summary"]["remote_cpus"]
    assert o["run"]["completed_at"] == last["updated_at"]
    assert o["run"]["run_started_at"] == last["run_started_at"]


def _counts() -> tuple[dict[str, int], int, str, int]:
    """Dispatches per day (every kept attempt is one dispatch), stand-downs
    before the scored attempt, the first two dry runs' gap and the shortest gap
    after them."""
    from datetime import datetime

    _, o, runs = _scored()
    at = sorted(runs["attempts"], key=lambda x: x["run_started_at"])
    days: dict[str, int] = {}
    for x in at:
        days[x["run_started_at"][:10]] = days.get(x["run_started_at"][:10], 0) + 1
    tries = [x for x in at if x["branch"] == "claude/shard-hosts-run"]
    stood = sum(1 for x in tries if x["attempt"] < o["run"]["attempt"] and x["aborted"])
    t = [datetime.fromisoformat(x["run_started_at"].replace("Z", "+00:00")) for x in at]
    first = int((t[1] - t[0]).total_seconds())
    later = min((b - a).total_seconds() for a, b in itertools.pairwise(t[1:])) // 60
    return days, stood, f"{first // 60} min {first % 60} s", int(later)


def test_the_counts_in_the_prose_come_from_the_runs_table():
    _, o, _ = _scored()
    days, stood, first_gap, later = _counts()
    text = " ".join(o["disclosures"])
    assert f"2026-12-21 saw {days['2026-12-21']} dispatches" in text
    assert f"2026-12-22 saw {days['2026-12-22']} (attempts 3 to 5)" in text
    assert f"the first two dry runs, {first_gap} apart" in text
    assert f"every later gap was at least {later} minutes" in text
    words = {2: "two", 3: "three", 4: "four"}
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    assert f"and {words[stood]} attempts stood down before the scored one" in readme
