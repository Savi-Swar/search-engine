"""The quiet gate counts busy cores (util.cpu_busy), not the load average."""

from search_engine.bench import util

TOP = """Processes: 600 total, 3 running
CPU usage: 30.0% user, 10.0% sys, 60.0% idle
SharedLibs: 1M resident
Processes: 600 total, 3 running
CPU usage: 12.5% user, 2.5% sys, 85.0% idle
SharedLibs: 1M resident
"""


def test_top_uses_the_second_sample():
    # 15% of 10 cores busy: the second sample, not the since-boot first one.
    assert util.busy_from_top(TOP, 10) == 1.5
    assert util.busy_from_top("no cpu line", 10) is None
    assert util.busy_from_top(TOP, 0) is None


def test_proc_stat_counts_idle_and_iowait_as_not_busy():
    before = "cpu  100 0 100 700 100 0 0 0\ncpu0 1 2 3 4\n"
    # +1000 ticks: 300 user+sys, 600 idle, 100 iowait -> 30% of 4 cores busy.
    after = "cpu  250 0 250 1300 200 0 0 0\ncpu0 1 2 3 4\n"
    assert util.busy_from_proc_stat(before, after, 4) == 1.2
    assert util.busy_from_proc_stat(after, before, 4) is None
    assert util.busy_from_proc_stat("", after, 4) is None


def test_cpu_busy_measures_this_machine():
    busy = util.cpu_busy(0.2)
    assert busy is not None and 0 <= busy <= (util.os.cpu_count() or 1) + 0.1


def test_wait_for_quiet_waits_for_cores_and_records_the_gate():
    seen = iter([4.0, 3.0, 1.2])
    gate = util.wait_for_quiet(1.5, timeout_s=60, poll_s=0, busy=lambda: next(seen))
    assert gate["cpu_busy_at_start"] == 1.2 and gate["quiet_gate_met"]
    # Past the timeout the work runs anyway, flagged.
    gate = util.wait_for_quiet(1.5, timeout_s=0, poll_s=0, busy=lambda: 6.0)
    assert gate["cpu_busy_at_start"] == 6.0 and not gate["quiet_gate_met"]
    # A machine that cannot be measured is never reported as quiet.
    assert not util.wait_for_quiet(1.5, timeout_s=0, busy=lambda: None)["quiet_gate_met"]


def test_load_flag_uses_busy_cores_and_falls_back_for_old_results():
    assert util.load_flag({"cpu_busy_at_start": 1.5, "cores": 10, "loadavg_at_start": [25]}) == ""
    assert "2.0 of 10 cores" in util.load_flag({"cpu_busy_at_start": 2.0, "cores": 10})
    old = {"loadavg_at_start": [12.0, 0, 0], "cores": 10}
    assert "load average 12.0" in util.load_flag(old)
    assert util.load_flag({"loadavg_at_start": [3.0, 0, 0], "cores": 10}) == ""


def test_machine_records_busy_cores_next_to_the_load():
    info = util.machine()
    assert "cpu_busy_at_start" in info and "loadavg_at_start" in info
