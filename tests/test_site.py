"""The Pages demo shows only numbers loaded from committed results files.

The page (docs/index.html) must not carry a hard-coded result: its visible
HTML text has no numbers at all, and its script's numeric literals are limited
to a small set of UI constants (timeouts, k, decimal places). Every results
file the script fetches must exist, and the site build must copy each one
unchanged apart from the dropped per-question records.
"""

from __future__ import annotations

import importlib.util
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from search_engine.readme import number_tokens

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "index.html"

# UI constants in the script: decimal places, slice bounds, k for /search
# (10), /answer (5) and /suggest (8), the debounce (120 ms) and the health
# timeout (4000 ms), seconds to ms (1000). Nothing here is a measured result.
ALLOWED_LITERALS = {0, 1, 2, 3, 4, 5, 8, 10, 100, 120, 1000, 4000}


class _Split(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.script: list[str] = []
        self._in: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._in = tag

    def handle_endtag(self, tag):
        if tag == self._in:
            self._in = None

    def handle_data(self, data):
        if self._in == "script":
            self.script.append(data)
        elif self._in is None:
            self.text.append(data)


def _split() -> _Split:
    p = _Split()
    p.feed(PAGE.read_text())
    return p


def test_visible_html_has_no_numbers():
    text = " ".join(_split().text)
    assert number_tokens(text) == []


def test_script_has_no_hard_coded_results():
    script = "".join(_split().script)
    script = re.sub(r"\\d", "", script)  # regex classes, not numbers
    literals = re.findall(r"(?<![\w.$#])\d+(?:\.\d+)?(?![\w])", script)
    extra = sorted({x for x in literals if float(x) not in ALLOWED_LITERALS})
    assert extra == [], f"numeric literals that look like results: {extra}"


def test_every_fetched_results_file_is_committed():
    script = "".join(_split().script)
    names = set(re.findall(r'results\("([\w]+)"\)', script))
    names |= set(re.findall(r'"(answer_eval_[\w]+)"', script))
    assert "demo_examples" in names and "beir_bm25" in names
    missing = [n for n in sorted(names) if not (ROOT / "results" / f"{n}.json").exists()]
    assert missing == []


def test_api_config_is_empty_or_https():
    api = json.loads((ROOT / "docs" / "api.json").read_text())["api"]
    assert api == "" or api.startswith("https://"), "an http API is blocked on an https page"


def test_site_build_copies_results_unchanged(tmp_path):
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "_site"
    mod.build(out)
    assert (out / "index.html").read_text() == PAGE.read_text()
    for src in (ROOT / "results").glob("*.json"):
        want = json.loads(src.read_text())
        want.pop("answers", None)
        assert json.loads((out / "results" / src.name).read_text()) == want
