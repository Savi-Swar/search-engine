"""Answer layer: an LLM writes a short answer over retrieved passages, every
sentence cites passage numbers, and uncited sentences are dropped.

Backends, picked in this order unless ``backend=`` (or ``SE_LLM_BACKEND``) is given:

1. ``anthropic``: the Messages API through the official SDK, only when an API
   key is present (this costs money; see HANDOFF.md).
2. ``ollama``: a local open model served by Ollama on this machine (free, runs
   on Metal). Default model ``qwen2.5:3b-instruct``; ``SE_LLM_MODEL`` overrides.
3. ``claude-cli``: the ``claude`` command-line tool if it is logged in.
Otherwise ``default_llm`` raises and the serving layer reports answers as unavailable.

Citation precision is measured by ``search_engine.bench.answer_eval``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

SYSTEM = """You answer questions using only the numbered passages provided.
Rules:
- Write at most {max_sentences} sentences of plain prose, no headings or lists.
- End every sentence with the number of the passage that supports it, in square
  brackets. Cite one passage per sentence; add a second only if it states the
  same fact.
- Cite only passage numbers that appear in the provided passages.
- Do not state anything the passages do not support. If the passages do not
  answer the question, reply with exactly: I don't know based on these passages.
"""

JUDGE_SYSTEM = (
    "You check whether a passage supports a sentence. Reply with exactly one word: "
    "yes if the passage states or directly implies everything the sentence claims, "
    "otherwise no."
)

CITATION = re.compile(r"\[(\d+)\]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z\"'(])")
ONLY_CITATIONS = re.compile(r"^(?:\[\d+\]\s*)+$")


@dataclass
class Passage:
    doc_id: str
    text: str
    title: str = ""


@dataclass
class Sentence:
    text: str
    citations: list[int]


@dataclass
class Answer:
    question: str
    sentences: list[Sentence]
    passages: list[Passage]
    raw: str
    dropped: list[str] = field(default_factory=list)
    abstained: bool = False

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str: ...


class AnthropicLLM:
    """Messages API via the official SDK. Default model is Claude Opus 5.5."""

    def __init__(self, model: str = "claude-opus-5-5") -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": user}],
        )
        if resp.stop_reason == "refusal":
            return "I don't know based on these passages."
        return "".join(b.text for b in resp.content if b.type == "text")


class ClaudeCliLLM:
    """The ``claude`` CLI in print mode. Model names are the CLI's aliases."""

    def __init__(self, model: str = "sonnet", timeout_s: float = 180) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.name = f"claude-cli:{model}"

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        cmd = [
            "claude",
            "-p",
            "--output-format",
            "text",
            "--model",
            self.model,
            "--system-prompt",
            system,
        ]
        out = subprocess.run(
            cmd,
            input=user,
            text=True,
            capture_output=True,
            timeout=self.timeout_s,
            check=False,
        )
        if out.returncode != 0:
            raise RuntimeError(f"claude CLI failed: {out.stderr.strip()[:300]}")
        return out.stdout.strip()


class OllamaLLM:
    """A local open model behind Ollama's HTTP API (default http://127.0.0.1:11434)."""

    def __init__(
        self,
        model: str = "qwen2.5:3b-instruct",
        host: str | None = None,
        timeout_s: float = 300,
    ) -> None:
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.timeout_s = timeout_s
        self.name = f"ollama:{model}"

    @staticmethod
    def available(host: str | None = None) -> bool:
        base = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        try:
            with urllib.request.urlopen(base + "/api/tags", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def digest(self) -> str | None:
        """The local model's manifest digest (its exact revision), if listed."""
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=5) as r:
                models = json.loads(r.read()).get("models", [])
        except (urllib.error.URLError, OSError, ValueError):
            return None
        for m in models:
            if m.get("name") == self.model or m.get("model") == self.model:
                return m.get("digest")
        return None

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": max_tokens},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode()
        req = urllib.request.Request(
            self.host + "/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data = json.loads(r.read())
        return data["message"]["content"].strip()


def default_llm(backend: str | None = None) -> LLM:
    backend = backend or os.environ.get("SE_LLM_BACKEND")
    model = os.environ.get("SE_LLM_MODEL")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    if backend == "anthropic" or (backend is None and has_key):
        return AnthropicLLM(model or "claude-opus-5-5")
    if backend == "ollama" or (backend is None and OllamaLLM.available()):
        return OllamaLLM(model or "qwen2.5:3b-instruct")
    if backend == "claude-cli" or (backend is None and shutil.which("claude")):
        return ClaudeCliLLM(model or "sonnet")
    raise RuntimeError(
        "no LLM backend: start Ollama, set ANTHROPIC_API_KEY, or log in to the claude CLI"
    )


def format_passages(passages: Sequence[Passage], max_chars: int = 1500) -> str:
    parts = []
    for i, p in enumerate(passages, 1):
        head = f"[{i}] {p.title}\n" if p.title else f"[{i}]\n"
        parts.append(head + p.text[:max_chars])
    return "\n\n".join(parts)


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, keeping each citation with the sentence it
    belongs to. Models put citations after the full stop ("A. [1] B. [2]") or in
    front of the sentence ("[1] A. [2] B."); a bare citation chunk goes to the
    previous sentence unless that sentence is already cited, in which case it
    prefixes the next one."""
    text = " ".join(text.split())
    if not text:
        return []
    out: list[str] = []
    pending = ""
    for part in SENTENCE_END.split(text):
        part = part.strip()
        if not part:
            continue
        if ONLY_CITATIONS.match(part):
            if out and not CITATION.search(out[-1]):
                out[-1] = f"{out[-1]} {part}"
            else:
                pending = f"{pending} {part}".strip()
            continue
        out.append(f"{pending} {part}".strip() if pending else part)
        pending = ""
    if pending:
        if out:
            out[-1] = f"{out[-1]} {pending}"
        else:
            out.append(pending)
    return out


def parse_answer(question: str, raw: str, passages: Sequence[Passage]) -> Answer:
    """Keep sentences whose every citation points at a provided passage; drop
    the rest. An abstention is recognised and returned with no sentences."""
    n = len(passages)
    if raw.strip().lower().startswith("i don't know"):
        return Answer(question, [], list(passages), raw, abstained=True)
    kept: list[Sentence] = []
    dropped: list[str] = []
    for s in split_sentences(raw):
        cites = [int(c) for c in CITATION.findall(s)]
        if cites and all(1 <= c <= n for c in cites) and not ONLY_CITATIONS.match(s):
            kept.append(Sentence(s, sorted(set(cites))))
        else:
            dropped.append(s)
    return Answer(question, kept, list(passages), raw, dropped=dropped)


def answer(question: str, passages: Sequence[Passage], llm: LLM, max_sentences: int = 4) -> Answer:
    if not passages:
        return Answer(question, [], [], "", abstained=True)
    user = f"Passages:\n\n{format_passages(passages)}\n\nQuestion: {question}"
    raw = llm.complete(SYSTEM.format(max_sentences=max_sentences), user)
    return parse_answer(question, raw, passages)


def supports(llm: LLM, sentence: str, passage: Passage) -> bool:
    """Yes/no entailment check of one sentence against one passage. The eval's
    judge and answer layer v2's verifier use this same prompt."""
    reply = llm.complete(
        JUDGE_SYSTEM,
        f"Passage:\n{passage.title}\n{passage.text[:1500]}\n\nSentence:\n{sentence}",
        max_tokens=3,
    )
    return reply.strip().lower().startswith("yes")


def to_json(a: Answer) -> dict:
    return {
        "question": a.question,
        "answer": a.text,
        "raw": a.raw,
        "abstained": a.abstained,
        "sentences": [
            {"text": s.text, "citations": [a.passages[c - 1].doc_id for c in s.citations]}
            for s in a.sentences
        ],
        "dropped_uncited": a.dropped,
        "passages": [
            {"n": i + 1, "doc_id": p.doc_id, "title": p.title} for i, p in enumerate(a.passages)
        ],
    }


if __name__ == "__main__":  # tiny smoke test: python -m search_engine.answer "question"
    import sys

    ps = [Passage("d1", "The sky appears blue because of Rayleigh scattering.", "Sky")]
    print(json.dumps(to_json(answer(sys.argv[1], ps, default_llm())), indent=2))
