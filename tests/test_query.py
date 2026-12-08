from pathlib import Path

from search_engine import Autocomplete, Speller, surface_words


def test_surface_words_keep_stop_words():
    assert surface_words("The Student's networks ©") == ["the", "student", "networks"]


def test_speller_suggest_and_correct(tmp_path: Path):
    sp = Speller(max_distance=2)
    for _ in range(5):
        sp.add_text("neural network learning")
    sp.add_text("natural language")
    sp.build()
    assert len(sp) == 5 and sp.count("neural") == 5
    word, dist, count = sp.suggest("netwrok", k=1)[0]
    assert (word, dist, count) == ("network", 1, 5)
    assert sp.correct("Nueral netwrok") == "neural network"
    assert sp.correct("neural zzzz") == "neural zzzz"
    sp.save(str(tmp_path / "sp.bin"))
    back = Speller.load(str(tmp_path / "sp.bin"))
    assert back.suggest("natral", 1)[0][0] == "natural"


def test_autocomplete_orders_by_weight(tmp_path: Path):
    ac = Autocomplete(precomputed_k=3)
    ac.add("neural networks", 50)
    ac.add("neural machine translation", 80)
    ac.add("nearest neighbor search", 30)
    ac.add("network pruning", 10)
    ac.build()
    top2 = [s for s, _ in ac.complete("neu", 2)]
    assert top2 == ["neural machine translation", "neural networks"]
    assert [s for s, _ in ac.complete("n", 3)] == [
        "neural machine translation",
        "neural networks",
        "nearest neighbor search",
    ]
    assert ac.complete("zz", 3) == []
    ac.save(str(tmp_path / "ac.bin"))
    back = Autocomplete.load(str(tmp_path / "ac.bin"))
    assert back.complete("net", 1) == [("network pruning", 10)]


def test_autocomplete_block_maxima_give_the_plain_scan_answer():
    # 3,000 entries under one opening: a range of several blocks of 256.
    ac = Autocomplete(precomputed_k=10)
    for i in range(3000):
        ac.add(f"the {i:04d}", 1 + (i % 7 == 3) * (i % 5))
    ac.add("then again", 9)
    ac.add("zebra", 2)
    ac.build()
    for prefix in ("t", "th", "the", "the ", "the 1", "the 29", "then", "z", "q"):
        for k in (1, 10, 11, 400):
            assert ac.complete(prefix, k) == ac.complete(prefix, k, False), (prefix, k)
            assert ac.complete(prefix, k, block_max=True) == ac.complete(prefix, k)
    assert ac.complete("the", 2) == [("then again", 9), ("the 0024", 5)]
    # The answers agree, so the entries read are what tell the two ways apart.
    assert ac.entries_read("the", 10, block_max=False) == 3001
    assert 0 < ac.entries_read("the", 10) < 3001
    assert ac.entries_read("th", 10) == 0  # from the short-prefix table
    assert ac.entries_read("q", 10, block_max=False) == 0
    # complete() itself reports what it read: the call the benchmark times.
    ac.complete("the", 10, False)
    assert ac.last_entries_read == 3001
    ac.complete("the", 10)
    assert 0 < ac.last_entries_read < 3001


def test_autocomplete_normalize_is_what_the_table_stores():
    ac = Autocomplete()
    ac.add("  On The Road \n", 3)
    ac.build()
    assert Autocomplete.normalize("  On The Road \n") == "on the road"
    assert ac.complete("on t", 1) == [("on the road", 3)]
