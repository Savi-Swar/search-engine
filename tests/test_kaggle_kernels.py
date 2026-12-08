"""The Kaggle kernel templates: every placeholder is one the push fills."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = (ROOT / "scripts" / "kaggle-answer-eval.sh").read_text()


def test_every_kernel_placeholder_is_filled_by_the_push() -> None:
    filled = set(re.findall(r'-e "s[/|](__[A-Z_0-9]+__)[/|]', WRAPPER))
    scripts = set(re.findall(r"SCRIPT=(scripts/kaggle_\w+\.py)", WRAPPER))
    assert "scripts/kaggle_reranker.py" in scripts
    for script in scripts:
        text = (ROOT / script).read_text()
        compile(text, script, "exec")
        used = set(re.findall(r'"(__[A-Z_0-9]+__)"', text))
        assert used <= filled, (script, used - filled)
