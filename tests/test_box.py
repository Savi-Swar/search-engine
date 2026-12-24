from search_engine.bench.util import _mb, box, heavy_processes, memory_free_pct

PS = """\
  101  12.0   204800 /usr/bin/quiet
  102  97.5   102400 /System/Library/mediaanalysisd
  103   1.0  3145728 /Applications/Ollama.app/Contents/Resources/ollama
  104  80.0  2097152 /usr/local/bin/python3
garbage line
"""


def test_heavy_processes_flags_cpu_and_memory_and_skips_self() -> None:
    rows = heavy_processes(PS, own_pid=104)
    assert [r["command"] for r in rows] == ["mediaanalysisd", "ollama"]
    assert rows[1]["rss_gb"] == 3.0


def test_swap_units() -> None:
    assert _mb("512.25M") == 512.25 and _mb("2.00G") == 2048 and _mb("1024.00K") == 1


def test_box_on_this_machine() -> None:
    b = box()  # sysctl on macOS, /proc/meminfo on Linux; absent where unreadable
    assert b.get("swap_used_gb", 0) >= 0
    assert isinstance(b.get("heavy_processes", []), list)


def test_memory_free_pct_parses_memory_pressure() -> None:
    text = (
        "The system has 34359738368 (2097152 pages)\n"
        "Pageouts: 4036 \n\n"
        "System-wide memory free percentage: 48%\n"
    )
    assert memory_free_pct(text) == 48
    assert memory_free_pct("nothing here") is None
