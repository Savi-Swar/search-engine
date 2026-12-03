from search_engine.bench.util import _mb, box, heavy_processes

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
    b = box()  # Linux CI has no vm.swapusage sysctl; the key is then absent
    assert b.get("swap_used_gb", 0) >= 0
    assert isinstance(b.get("heavy_processes", []), list)
