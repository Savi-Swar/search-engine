"""Where se-shard's CPU per shard request goes: the sample groups, the perf
parsers, the per-request arithmetic, the summed statistics the in-process
stage searches with, and one real block without perf."""

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
from test_shard_rs import QUERIES, built
from test_xproc_scale import DOCS

from search_engine._core import InvertedIndex
from search_engine.bench.shard_prof import (
    CLAIMS,
    GROUP_NAMES,
    PROSE,
    STAT_EVENTS,
    block,
    by_group,
    claim_values,
    count,
    file_group_of,
    group_of,
    in_process,
    parse_perf_stat,
    per_request,
    score,
    summary,
    summed_stats,
    window_values,
)
from search_engine.bench.xproc_scale import Procs, build_indexes, wait_healthy

BIN = "se-shard"
K = "[kernel.kallsyms]"
LIBC = "libc.so.6"


@pytest.mark.parametrize(
    "dso,sym,want",
    [
        (BIN, "<searchcore::inverted_index::InvertedIndex>::evaluate", "search"),
        (BIN, "searchcore::inverted_index::InvertedIndex::search_weighted_stats", "search"),
        (BIN, "searchcore::analyzer::analyze", "analysis"),
        (BIN, "searchcore::porter::stem", "analysis"),
        (
            BIN,
            "<unicode_segmentation::word::UWordBounds as core::iter::Iterator>::next",
            "analysis",
        ),
        (BIN, "shard::search_body", "shard"),
        (BIN, "<shard::Service as hyper::service::Service>::call", "shard"),
        (BIN, "hyper::proto::h1::role::Server::parse", "http"),
        (BIN, "httparse::parse_headers_iter", "http"),
        (BIN, "tokio::runtime::blocking::pool::Inner::run", "runtime"),
        (BIN, "mio::poll::Poll::poll", "runtime"),
        (BIN, "searchcore::query::Speller::lookup", "analysis"),
        (BIN, "serde_json::de::Deserializer::parse_str", "json"),
        (BIN, "form_urlencoded::Parse::next", "json"),
        (BIN, "core::fmt::write", "rust_std"),
        (BIN, "_ZN3foo3barE", "other"),
        (BIN, "<hyper::proto::h1::dispatch::Dispatcher<ServiceFn<shard::serve>>>::poll", "http"),
        (BIN, "<core::iter::adapters::filter_map::FilterMap<searchcore::X>>::next", "rust_std"),
        (BIN, "<alloc::string::String as core::fmt::Write>::write_str", "rust_std"),
        (BIN, "<std::sys::sync::mutex::futex::Mutex>::lock_contended", "rust_std"),
        (BIN, "<searchcore::analyzer::Analyzer>::analyze", "analysis"),
        (BIN, "<serde_json::value::Value as serde_core::de::Deserialize>::deserialize", "json"),
        (BIN, "some_crate::f", "other"),
        (BIN, "<str>::to_lowercase", "rust_std"),
        (BIN, "<f64 as core::str::traits::FromStr>::from_str", "rust_std"),
        (BIN, "<&str as core::fmt::Display>::fmt", "rust_std"),
        (BIN, "<[u8]>::to_vec", "rust_std"),
        (BIN, "<bytes::bytes_mut::BytesMut>::reserve_inner", "http"),
        (BIN, "se_shard::main", "shard"),
        (BIN, "<Foo>::bar", "other"),
        (LIBC, "0x00000000001a2e9d", "libc_other"),
        (LIBC, "malloc", "alloc"),
        (LIBC, "_int_free", "alloc"),
        (LIBC, "__memmove_avx_unaligned_erms", "memory"),
        (LIBC, "__libc_recv", "libc_other"),
        (K, "tcp_sendmsg_locked", "kernel_net"),
        (K, "__dev_queue_xmit", "kernel_net"),
        (K, "futex_wake", "kernel_sched"),
        (K, "finish_task_switch.isra.0", "kernel_sched"),
        (K, "ep_poll_callback", "kernel_poll"),
        (K, "entry_SYSCALL_64_after_hwframe", "kernel_syscall"),
        (K, "clear_page_erms", "kernel_other"),
        ("[vdso]", "__vdso_clock_gettime", "kernel_other"),
    ],
)
def test_each_sample_goes_to_its_group(dso: str, sym: str, want: str) -> None:
    assert group_of(dso, sym) == want
    assert want in GROUP_NAMES


@pytest.mark.parametrize(
    "dso,path,want",
    [
        (BIN, "/home/r/w/crates/searchcore/src/inverted_index.rs", "search"),
        (BIN, "/home/r/w/crates/searchcore/src/analyzer.rs", "analysis"),
        (BIN, "/home/r/w/crates/searchcore/src/porter.rs", "analysis"),
        (BIN, "/home/r/w/crates/shard/src/lib.rs", "shard"),
        (BIN, "/h/.cargo/registry/src/index-x/hyper-1.6.0/src/proto/h1/role.rs", "http"),
        (BIN, "/h/.cargo/registry/src/index-x/tokio-1.45.0/src/runtime/park.rs", "runtime"),
        (BIN, "/h/.cargo/registry/src/index-x/serde_json-1.0.140/src/de.rs", "json"),
        (BIN, "/rustc/abc/library/core/src/slice/mod.rs", "rust_std"),
        (BIN, "[unknown]", "unknown"),
        (BIN, "/somewhere/else.rs", "other"),
        (K, "[unknown]", "kernel"),
        (LIBC, "[unknown]", "libc"),
    ],
)
def test_each_source_file_goes_to_its_crate(dso: str, path: str, want: str) -> None:
    assert file_group_of(dso, path) == want


REPORT = """\
# Total Lost Samples: 0
#
# Samples: 20K of event 'cpu-clock:ppp'
# Event count (approx.): 5000000000
#
# Overhead  Shared Object      Symbol
# ........  .................  ......
#
    80.00%  se-shard           [.] <searchcore::inverted_index::InvertedIndex>::evaluate
     6.00%  se-shard           [.] hyper::proto::h1::role::Server::parse
     4.00%  [kernel.kallsyms]  [k] tcp_sendmsg_locked
     3.00%  libc.so.6          [.] malloc
     2.00%  se-shard           [.] searchcore::analyzer::analyze
"""


def test_a_report_sums_into_groups_and_keeps_each_row() -> None:
    shares, rows = by_group(REPORT, "sym")
    assert shares == pytest.approx(
        {"search": 0.80, "http": 0.06, "kernel_net": 0.04, "alloc": 0.03, "analysis": 0.02}
    )
    assert rows[0] == [
        0.80,
        "se-shard",
        "<searchcore::inverted_index::InvertedIndex>::evaluate",
        "search",
    ]
    files = (
        "  90.00%  se-shard  /w/crates/searchcore/src/lib.rs\n"
        "  10.00%  [kernel.kallsyms]  [unknown]\n"
    )
    fshares, _ = by_group(files, "srcfile")
    assert fshares == pytest.approx({"search": 0.90, "kernel": 0.10})


def test_header_counts_read_their_unit() -> None:
    assert [count(x) for x in ("812", "20K", "1.5M", "2G", "x", "")] == [
        812,
        20_000,
        1_500_000,
        2_000_000_000,
        None,
        None,
    ]


def test_perf_stat_reads_counted_and_uncounted_events() -> None:
    text = (
        "# started on Thu\n\n"
        "20012.34,msec,task-clock,20012340000,100.00,2.95,CPUs utilized\n"
        "41000,,context-switches,20012340000,100.00,2.05,K/sec\n"
        "12,,cpu-migrations,20012340000,100.00,0.60,/sec\n"
        "3,,page-faults,20012340000,100.00,0.15,/sec\n"
        "<not supported>,,cycles,0,100.00,,\n"
        "<not counted>,,instructions:u,0,0.00,,\n"
    )
    st = parse_perf_stat(text)
    assert st == {
        "task-clock": 20012.34,
        "context-switches": 41000.0,
        "cpu-migrations": 12.0,
        "page-faults": 3.0,
        "cycles": None,
        "instructions": None,
    }
    assert set(st) == set(STAT_EVENTS)


def row(server_s, coord_s, one_trip, errors=0, qps=100.0, fetches=0):
    return {
        "qps": qps,
        "server_cpu_s": server_s,
        "coordinator_cpu_s": coord_s,
        "paths": {"one_trip": one_trip, "two_phase": 0, "stale": 0, "stats_fetches": fetches},
        "errors": errors,
        "external_latency_ms": {"p99": 9.0},
    }


def test_per_request_divides_shard_cpu_by_queries_times_shards() -> None:
    # 5 s of server CPU, 1 s of it the coordinator's, 1,000 queries to 4 shards
    assert per_request(row(5.0, 1.0, 1000), 4) == pytest.approx(1.0)
    assert per_request(row(5.0, 1.0, 1000), 1) == pytest.approx(4.0)
    assert per_request(row(None, 1.0, 1000), 4) is None
    assert per_request(row(5.0, 1.0, 0), 4) is None
    # a query that fell back to two phases is a handled query too
    r = row(5.0, 1.0, 600)
    r["paths"]["two_phase"] = 400
    assert per_request(r, 4) == pytest.approx(1.0)


def window(groups, files=None, stat=None):
    sampled = {"row": row(6.0, 1.0, 1000, fetches=1), "groups": groups}
    if files is not None:
        sampled["file_groups"] = files
    if stat is not None:
        sampled["stat"] = stat
    return {"clients": 8, "timed": row(5.0, 1.0, 1000, errors=2), "sampled": sampled}


def test_a_window_spreads_its_cpu_over_the_groups_by_share() -> None:
    # perf's percent-limit drops small rows: the shares are rescaled to sum to one
    w = window(
        {
            "search": 0.72,
            "analysis": 0.03,
            "http": 0.09,
            "kernel_net": 0.06,
            "kernel_sched": 0.0,
            "kernel_other": 0.02,
        },
        files={"search": 0.70, "http": 0.20},
        stat={
            "task-clock": 8000.0,
            "context-switches": 12000.0,
            "cycles": 2e9,
            "instructions": 3e9,
        },
    )
    v = window_values(w, 4)
    assert v["shard_ms_per_request"] == pytest.approx(1.0)
    assert v["shard_ms_per_request_sampled"] == pytest.approx(1.25)
    assert v["sampled_share"] == pytest.approx(0.92)
    assert sum(v["ms"].values()) == pytest.approx(1.0)
    assert v["ms"]["search"] == pytest.approx(0.72 / 0.92)
    assert v["search_ms"] == pytest.approx(0.75 / 0.92)
    assert v["outside_search_ms"] == pytest.approx(1 - 0.75 / 0.92)
    # every kernel group, the unnamed one ([vdso] among them) included
    assert v["kernel_ms"] == pytest.approx(0.08 / 0.92)
    assert v["file_ms"] == pytest.approx({"search": 0.7 / 0.9, "http": 0.2 / 0.9})
    assert v["per_request"]["context-switches"] == pytest.approx(3.0)
    assert v["per_request"]["page-faults"] is None
    assert v["ipc"] == pytest.approx(1.5)
    assert v["errors"] == 2 and v["stats_fetches"] == 1


def test_a_window_without_samples_keeps_its_cpu() -> None:
    v = window_values(
        {"clients": 1, "timed": row(5.0, 1.0, 1000), "sampled": {"row": row(5.0, 1.0, 1000)}}, 1
    )
    assert v["shard_ms_per_request"] == pytest.approx(4.0)
    assert "ms" not in v and "per_request" in v and v["ipc"] is None


def test_the_summary_takes_medians_and_the_searchs_slowdown() -> None:
    def blk(search_share):
        return {
            "windows": [
                {
                    "clients": 8,
                    "values": window_values(
                        window({"search": search_share, "http": 1 - search_share}), 4
                    ),
                }
            ]
        }

    payload = {
        "clients": [8],
        "layouts": [
            {
                "shards": 4,
                "in_process": {
                    "own": {"cpu_ms_per_query": 2.8},
                    "summed": {"cpu_ms_per_query": 3.2},
                },
                "blocks": [blk(0.9), blk(0.7)],
            }
        ],
    }
    (s,) = summary(payload)
    assert (s["shards"], s["clients"], s["blocks"]) == (4, 8, 2)
    assert s["search_ms"] == pytest.approx(0.8)
    assert s["search_share"] == pytest.approx(0.8)
    assert s["in_process_ms_per_request"] == pytest.approx(0.8)
    assert s["in_process_own_ms_per_request"] == pytest.approx(0.7)
    # 0.8 ms of search per request x 4 shards over 3.2 ms in process
    assert s["search_slowdown"] == pytest.approx(1.0)
    assert s["errors"] == 4 and s["stats_fetches"] == 2
    assert s["ms"]["http"] == pytest.approx(0.2)


@pytest.fixture(scope="module")
def indexes(tmp_path_factory):
    work = tmp_path_factory.mktemp("shard_prof")
    build_indexes(DOCS, [2], work)
    return work


def test_summed_statistics_are_the_whole_collections(indexes) -> None:
    whole = InvertedIndex.load(str(indexes / "whole.idx"))
    docs, total, df = summed_stats([indexes / f"s2_{j}.idx" for j in range(2)], QUERIES)
    assert (docs, total) == (whole.num_docs, whole.total_len)
    want = {t: n for q in QUERIES for t, n in whole.term_stats(q)}
    assert df == want and df
    assert summed_stats([indexes / "whole.idx"], QUERIES) == (docs, total, want)


def test_profile_batch_scores_with_the_statistics_it_is_given(indexes) -> None:
    shard = InvertedIndex.load(str(indexes / "s2_0.idx"))
    stats = summed_stats([indexes / f"s2_{j}.idx" for j in range(2)], QUERIES)
    own = summed_stats([indexes / "s2_0.idx"], QUERIES)
    plain = [r[0] for r in shard.profile_batch(QUERIES, 5)]
    assert [r[0] for r in shard.profile_batch(QUERIES, 5, stats=own)] == plain
    given = shard.profile_batch(QUERIES, 5, stats=stats)
    for q, (top, _, _) in zip(QUERIES, given, strict=True):
        want = shard.search(q, 5, stats=stats)
        assert len(top) == len(want)
        for (_, bits), (_, got) in zip(top, want, strict=True):
            assert _f32(bits) == got
    # the whole collection's statistics move some score on a half
    assert [r[0] for r in given] != plain


def _f32(bits: int) -> float:
    import struct

    return struct.unpack("<f", struct.pack("<I", bits))[0]


def test_in_process_searches_with_own_and_summed_statistics(indexes) -> None:
    two = in_process([indexes / f"s2_{j}.idx" for j in range(2)], QUERIES, 5)
    one = in_process([indexes / "whole.idx"], QUERIES, 5)
    for r in (one, two):
        for name in ("own", "summed"):
            x = r[name]
            assert x["cpu_ms_per_query"] == pytest.approx(
                sum(e["cpu_ms_per_query"] for e in x["each"])
            )
            assert x["steps_per_query"] > 0
    # one shard's own statistics are the summed ones: the same work
    assert one["own"]["steps_per_query"] == one["summed"]["steps_per_query"]
    assert two["stats_docs"] == one["stats_docs"] == len(DOCS)


@built
def test_a_block_runs_se_shard_and_agrees_with_one_process(indexes, tmp_path) -> None:
    args = argparse.Namespace(
        k=5,
        check=5,
        clients=[1, 4],
        seconds=0.5,
        warmup=0.2,
        generator="rust",
        gen_threads=1,
        server_cpus=None,
        client_cpus=None,
        shard_threads=2,
        perf=None,
        perf_seconds=0.5,
        work_dir=tmp_path,
        out="t",
        top=10,
    )
    shards = [indexes / f"s2_{j}.idx" for j in range(2)]
    with Procs() as procs:
        ref = procs.start(
            "search_engine.serve:app", {"SE_LEXICAL_INDEX": str(indexes / "whole.idx")}
        )
        wait_healthy(ref, timeout=120)
        b = block(0, shards, ref, QUERIES, args)
    assert b["programs"] == ["se-shard", "se-shard"]
    assert b["coordinator_program"] == "se-coordinator"
    assert all(c["same_up_to_ties"] == 5 for c in b["check"])
    assert [w["clients"] for w in b["windows"]] == [1, 4]
    for w in b["windows"]:
        assert w["timed"]["errors"] == 0 and w["sampled"]["row"]["errors"] == 0
        assert w["sampled"]["row"]["paths"]["one_trip"] > 0
        assert w["values"]["stats_fetches"] == 0
        assert "groups" not in w["sampled"]


def fake_run(search_share=0.95, outside=0.1, slow=1.3, slow_1_1=1.02, kernel=0.02, ratio=1.03):
    """A run in the shape ``claim_values`` reads, one block per layout."""

    def srow(n, c):
        ms = 1.6 if n == 4 else 4.4
        return {
            "shards": n,
            "clients": c,
            "search_share": search_share,
            "outside_search_ms": outside,
            "search_slowdown": slow_1_1 if (n, c) == (1, 1) else slow,
            "kernel_ms": kernel * ms,
            "shard_ms_per_request": ms,
            "shard_ms_per_request_sampled": ms * ratio,
            "file_ms": {"search": ms * search_share, "http": ms * (1 - search_share)},
        }

    def win(c, samples=60_000):
        r = row(5.0, 1.0, 1000)
        return {
            "clients": c,
            "timed": r,
            "sampled": {"row": r, "record_rc": 0, "samples": samples, "groups": {"search": 1}},
        }

    lay = [
        {
            "shards": n,
            "in_process": {"own": {"cpu_ms_per_query": 4.6}, "summed": {"cpu_ms_per_query": 4.7}},
            "blocks": [
                {
                    "programs": ["se-shard"] * n,
                    "warm": [{"not_200": 0}],
                    "check": [{"queries": 200, "same_up_to_ties": 200, "not_answered_200": 0}],
                    "windows": [win(1), win(8)],
                }
            ],
        }
        for n in (1, 4)
    ]
    return {
        "clients": [1, 8],
        "summary": [srow(n, c) for n in (1, 4) for c in (1, 8)],
        "layouts": lay,
        "machine": {"cpu": "x", "extension_build": "release"},
    }


def test_a_run_as_modelled_holds_every_claim() -> None:
    claims = score(fake_run())
    assert [c["id"] for c in claims] == [c[0] for c in CLAIMS]
    assert all(c["held"] for c in claims), [c for c in claims if not c["held"]]
    v = claim_values(fake_run())
    assert v["stats_close_4"] == pytest.approx(4.7 / 4.6 - 1)
    assert v["kernel_4"] == pytest.approx(0.02)


def test_each_claim_misses_on_its_own_number() -> None:
    def missed(run):
        return {c["id"] for c in score(run) if not c["held"]}

    assert missed(fake_run(search_share=0.84)) == {"search_share_1", "search_share_4"}
    assert missed(fake_run(outside=0.2)) == {"outside_4_much"}
    assert missed(fake_run(outside=0.3)) == {"outside_1", "outside_4", "outside_4_much"}
    assert missed(fake_run(slow=1.1)) == {"slowdown_1_8", "slowdown_4_8"}
    assert missed(fake_run(slow=1.05)) == {"slowdown_1_8", "slowdown_4_8", "slowdown_4_1"}
    assert missed(fake_run(slow_1_1=1.2)) == {"slowdown_1_1"}
    assert missed(fake_run(kernel=0.051)) == {"kernel_4"}
    assert missed(fake_run(ratio=1.11)) == {"perf_light_4"}
    run = fake_run()
    run["layouts"][1]["in_process"]["summed"]["cpu_ms_per_query"] = 5.1
    assert missed(run) == {"stats_close_4"}


def test_the_checks_count_every_fault() -> None:
    run = fake_run()
    b = run["layouts"][1]["blocks"][0]
    b["check"][0]["same_up_to_ties"] = 199
    b["check"][0]["not_answered_200"] = 1
    b["warm"][0]["not_200"] = 2
    assert claim_values(run)["exact"] == 4
    run = fake_run()
    b = run["layouts"][0]["blocks"][0]
    b["programs"] = ["python3"]
    b["windows"][0]["timed"] = row(5.0, 1.0, 1000, errors=1, fetches=2)
    b["windows"][0]["timed"]["paths"]["stale"] = 3
    b["windows"][1]["sampled"]["row"] = row(5.0, 1.0, 1000)
    b["windows"][1]["sampled"]["row"]["paths"]["two_phase"] = 5
    assert claim_values(run)["clean"] == 1 + 1 + 2 + 3 + 5
    run = fake_run()
    run["layouts"][0]["blocks"][0]["windows"][1]["sampled"]["samples"] = 4_999
    run["layouts"][1]["blocks"][0]["windows"][1]["sampled"]["record_rc"] = 1
    # the 1-client windows are not counted
    run["layouts"][1]["blocks"][0]["windows"][0]["sampled"]["samples"] = 0
    assert claim_values(run)["sampled"] == 2


RESULTS = Path(__file__).resolve().parents[1] / "results"
O_RANGE = (0.08, 0.14)  # ms per shard request outside the search, the model's range


def basis_numbers() -> dict[str, float]:
    """The prediction's basis, rebuilt from the committed files: PR 119's
    run (``shard_rs_nq.json``, its ``rs`` arm, median of two blocks) and the
    SciFact smoke run of this harness (``shard_prof_smoke.json``)."""
    run = json.loads((RESULTS / "shard_rs_nq.json").read_text())
    smoke = json.loads((RESULTS / "shard_prof_smoke.json").read_text())
    rs: dict = {}
    for lay in run["layouts"]:
        n = lay["shards"]
        if n not in (1, 4):
            continue
        rs[(n, "in")] = lay["in_process"]["cpu_ms_per_query"]
        for c in (1, 8):
            per = []
            for b in lay["blocks"]:
                if b["arm"] != "rs":
                    continue
                r = next(x for x in b["rows"] if x["concurrency"] == c)
                handled = r["paths"]["one_trip"] + r["paths"]["two_phase"]
                per.append(1e3 * (r["server_cpu_s"] - r["coordinator_cpu_s"]) / handled / n)
            rs[(n, c)] = statistics.median(per)
    sm = {(r["shards"], r["clients"]): r for r in smoke["summary"]}
    ip2 = next(lay["in_process"] for lay in smoke["layouts"] if lay["shards"] == 2)
    lo, hi = O_RANGE
    v = {
        "req_1_1": rs[(1, 1)],
        "req_1_8": rs[(1, 8)],
        "req_4_1": rs[(4, 1)],
        "req_4_8": rs[(4, 8)],
        "in_1": rs[(1, "in")],
        "in_4": rs[(4, "in")],
        "smoke_out_1_8": sm[(1, 8)]["outside_search_ms"],
        "smoke_out_2_8": sm[(2, 8)]["outside_search_ms"],
        "smoke_out_1_1": sm[(1, 1)]["outside_search_ms"],
        "smoke_out_2_1": sm[(2, 1)]["outside_search_ms"],
        "smoke_kernel_2_8": sm[(2, 8)]["kernel_ms"],
        "smoke_slow_1_8": sm[(1, 8)]["search_slowdown"],
        "smoke_slow_2_8": sm[(2, 8)]["search_slowdown"],
        "smoke_cs_lo": min(r["per_request"]["context-switches"] for r in sm.values()),
        "smoke_cs_hi": max(r["per_request"]["context-switches"] for r in sm.values()),
        "smoke_perf_2_8": sm[(2, 8)]["shard_ms_per_request_sampled"]
        / sm[(2, 8)]["shard_ms_per_request"],
        "smoke_stats_2": ip2["summed"]["cpu_ms_per_query"] / ip2["own"]["cpu_ms_per_query"],
    }
    # the model: shard CPU per request = the search slowed by f, plus o outside it
    v["slow_1_8_lo"], v["slow_1_8_hi"] = ((v["req_1_8"] - o) / v["in_1"] for o in (hi, lo))
    v["slow_4_8_lo"], v["slow_4_8_hi"] = (4 * (v["req_4_8"] - o) / v["in_4"] for o in (hi, lo))
    v["slow_1_1_lo"], v["slow_1_1_hi"] = ((v["req_1_1"] - o) / v["in_1"] for o in (hi, lo))
    v["slow_4_1_lo"], v["slow_4_1_hi"] = (4 * (v["req_4_1"] - o) / v["in_4"] for o in (hi, lo))
    v["share_1_lo"], v["share_1_hi"] = (1 - o / v["req_1_8"] for o in (hi, lo))
    v["share_4_lo"], v["share_4_hi"] = (1 - o / v["req_4_8"] for o in (hi, lo))
    v["kernel_4"] = v["smoke_kernel_2_8"] / v["req_4_8"]
    return v


def test_the_prediction_states_the_claims_and_the_basis_it_was_built_from() -> None:
    pred = json.loads((RESULTS / "shard_prof_nq_prediction.json").read_text())
    assert [(c["id"], c["op"], c["bound"]) for c in pred["claims"]] == [
        (c, op, bound) for c, _, op, bound in CLAIMS
    ]
    assert all(0.5 <= c["p"] <= 0.95 for c in pred["claims"])
    text = " ".join(pred["basis"])
    v = basis_numbers()
    for key in (
        "req_1_1",
        "req_1_8",
        "req_4_1",
        "req_4_8",
        "in_1",
        "in_4",
        "smoke_out_1_8",
        "smoke_out_2_8",
        "smoke_out_1_1",
        "smoke_out_2_1",
        "smoke_kernel_2_8",
    ):
        assert f"{v[key]:.3f}" in text, key
    for key in (
        "smoke_cs_lo",
        "smoke_cs_hi",
        "smoke_slow_1_8",
        "smoke_slow_2_8",
        "smoke_stats_2",
        "smoke_perf_2_8",
        "slow_1_8_lo",
        "slow_1_8_hi",
        "slow_4_8_lo",
        "slow_4_8_hi",
        "slow_1_1_lo",
        "slow_1_1_hi",
        "slow_4_1_lo",
        "slow_4_1_hi",
    ):
        assert f"{v[key]:.2f}" in text, key
    for key in ("share_1_lo", "share_1_hi", "share_4_lo", "share_4_hi", "kernel_4"):
        assert f"{v[key]:.3f}" in text, key
    # every bound lies outside the model's range, on the side the claim expects
    b = {c["id"]: c["bound"] for c in pred["claims"]}
    lo, hi = O_RANGE
    assert b["search_share_1"] < v["share_1_lo"] and b["search_share_4"] < v["share_4_lo"]
    assert b["outside_1"] > hi and b["outside_4"] > hi and lo < b["outside_4_much"] < hi
    assert b["slowdown_1_8"] < v["slow_1_8_lo"] and b["slowdown_4_8"] < v["slow_4_8_lo"]
    assert b["slowdown_1_1"] > v["slow_1_1_hi"] and b["slowdown_4_1"] < v["slow_4_1_lo"]
    assert b["kernel_4"] > v["kernel_4"] and b["stats_close_4"] > v["smoke_stats_2"] - 1


def outcome_fragments(o: dict, run: dict) -> dict[str, str]:
    """Every number the outcome's prose states, rebuilt from the outcome and
    the run file, by name."""
    s = {(r["shards"], r["clients"]): r for r in o["summary"]}
    v = {c["id"]: c["value"] for c in o["claims"]}
    ip = {lay["shards"]: lay["in_process"] for lay in run["layouts"]}
    checks = [c for lay in run["layouts"] for b in lay["blocks"] for c in b["check"]]
    ident = sorted({c["identical_top_k"] for c in checks})
    per1 = [
        w["values"]["shard_ms_per_request"]
        for lay in run["layouts"]
        if lay["shards"] == 1
        for b in lay["blocks"]
        for w in b["windows"]
    ]
    a, a1 = s[(4, 8)], s[(4, 1)]
    top = sorted(
        ((g, x) for g, x in a["ms"].items() if g not in ("search", "analysis") and x),
        key=lambda t: -t[1],
    )
    names = {
        "libc_other": "libc outside the allocator (addresses without symbols)",
        "kernel_sched": "the kernel's scheduling and wake-ups",
        "rust_std": "the standard library",
        "alloc": "the allocator",
        "shard": "se-shard's own code",
    }
    cs = [r["per_request"]["context-switches"] for r in o["summary"]]
    return {
        "held": f"{o['held']} of {o['of']} claims held",
        "where": f"{o['cpu']}, 4 vCPUs on 2 cores), {o['extension_build']} build",
        "load": f"load average of {run['machine']['loadavg_at_start'][0]:.1f}",
        "exact": f"all {checks[0]['queries']} checked queries like one process up to tie order "
        f"({ident[0]} or {ident[-1]} in the identical order)",
        "warm": f"every warm pass answered all {run['queries']:,} queries",
        "share": f"{v['search_share_1']:.3f} of the shard CPU at 1 shard and "
        f"{v['search_share_4']:.3f} at 4",
        "outside8": f"{v['outside_1']:.3f} and {v['outside_4']:.3f} ms",
        "outside1": f"{s[(1, 1)]['outside_search_ms']:.3f} and {a1['outside_search_ms']:.3f} ms "
        "with one client",
        "top": "; ".join(f"{names[g]} {x:.3f}" for g, x in top[:5] if g in names),
        "kernel": f"the kernel's {a['kernel_ms']:.3f} ms ({v['kernel_4']:.1%})",
        "small": f"HTTP {a['ms']['http']:.4f}, JSON {a['ms']['json']:.4f} and the runtime "
        f"{a['ms']['runtime']:.4f} ms",
        "cs": f"{min(cs):.2f} to {max(cs):.2f} context switches a shard request",
        "slow4": f"{v['slowdown_4_1']:.2f} times its in-process cost with one client and "
        f"{v['slowdown_4_8']:.2f} with 8",
        "slow1": f"{v['slowdown_1_1']:.2f} and {v['slowdown_1_8']:.2f}",
        "spread1": f"{min(per1):.2f} to {max(per1):.2f} ms a request",
        "loaded4": f"{4 * a['search_ms']:.2f} ms a query at 4 shards against "
        f"{s[(1, 8)]['search_ms']:.2f} at 1",
        "split_ip": f"{ip[4]['own']['cpu_ms_per_query'] / ip[1]['own']['cpu_ms_per_query']:.3f} "
        "times one shard's",
        "stats": f"{ip[1]['own']['cpu_ms_per_query']:.3f} against "
        f"{ip[1]['summed']['cpu_ms_per_query']:.3f} ms at 1 shard",
        "steps1": f"{ip[1]['own']['steps_per_query']:,.0f} steps",
        "stats_close": f"{v['stats_close_4']:.3f}",
        "mig": f"{a1['per_request']['cpu-migrations']:.2f} CPU migrations a shard request with "
        f"one client against {a['per_request']['cpu-migrations']:.2f} with 8",
        "perf": f"{v['perf_light_4']:.3f}",
        "missed": f"{v['slowdown_1_8']:.3f} against 1.15",
    }


def test_the_outcomes_prose_numbers_follow_from_its_values() -> None:
    o = json.loads((RESULTS / "shard_prof_nq_outcome.json").read_text())
    run = json.loads((RESULTS / "shard_prof_nq.json").read_text())
    prose = " ".join(" ".join(o[k]) for k in PROSE)
    for name, f in outcome_fragments(o, run).items():
        assert f in prose, (name, f)
    assert o["extension_build"] == "release" and o["missed"] == ["slowdown_1_8"]
    v = {c["id"]: c["value"] for c in o["claims"]}
    s = {(r["shards"], r["clients"]): r for r in o["summary"]}
    # the loose numbers: about 1.4 times, about 3%, about 5%
    assert "cost about 1.4 times what each search costs alone" in prose
    assert 1.35 < v["slowdown_4_1"] < 1.45 and 1.35 < v["slowdown_4_8"] < 1.45
    assert "about 3% is this stage's own spread" in prose
    ip = {lay["shards"]: lay["in_process"] for lay in run["layouts"]}
    for n in (1, 4):
        assert (
            0.025
            < ip[n]["summed"]["cpu_ms_per_query"] / ip[n]["own"]["cpu_ms_per_query"] - 1
            < 0.035
        )
    assert ip[1]["own"]["steps_per_query"] == ip[1]["summed"]["steps_per_query"]
    assert "about 5% of a 4-shard request" in prose
    assert 0.045 < s[(4, 8)]["outside_search_ms"] / s[(4, 8)]["shard_ms_per_request"] < 0.055
    # the 1-shard slowdowns lie inside the 1-shard windows' spread
    per1 = [
        w["values"]["shard_ms_per_request"]
        for lay in run["layouts"]
        if lay["shards"] == 1
        for b in lay["blocks"]
        for w in b["windows"]
    ]
    assert max(per1) / min(per1) > max(v["slowdown_1_8"], 1 / v["slowdown_1_1"])
    # the order of events names every offload of the branch
    events = " ".join(o["order_of_events"])
    for run_id in ("50095163827", "50083282783", "50084471016", "50092615710"):
        assert run_id in events, run_id
    assert o["cpu"] in events


def rescore(tmp_path: Path) -> dict:
    """Run ``shard_prof outcome`` as a script over the files in ``tmp_path``
    and read what it wrote."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "search_engine.bench.shard_prof",
            "outcome",
            "shard_prof_nq",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "14 of 15 held" in done.stdout
    return json.loads((tmp_path / "shard_prof_nq_outcome.json").read_text())


def test_the_committed_summary_is_rebuilt_from_its_windows() -> None:
    """``outcome`` copies the run's summary: rebuild every window's values and
    the summary from the raw rows and samples, and compare."""
    run = json.loads((RESULTS / "shard_prof_nq.json").read_text())
    for lay in run["layouts"]:
        for b in lay["blocks"]:
            for w in b["windows"]:
                assert window_values(w, lay["shards"]) == w["values"]
    assert summary(run) == run["summary"]


def test_the_outcome_command_rescores_the_committed_run(tmp_path: Path) -> None:
    committed = json.loads((RESULTS / "shard_prof_nq_outcome.json").read_text())
    shutil.copy(RESULTS / "shard_prof_nq.json", tmp_path)
    assert rescore(tmp_path) == {k: v for k, v in committed.items() if k not in PROSE}
    shutil.copy(RESULTS / "shard_prof_nq_outcome.json", tmp_path)
    assert rescore(tmp_path) == committed
    assert all(committed[k] for k in PROSE)
    written = (tmp_path / "shard_prof_nq_outcome.json").read_text()
    assert written == (RESULTS / "shard_prof_nq_outcome.json").read_text()
