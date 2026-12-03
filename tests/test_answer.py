from search_engine.answer import Passage, answer, parse_answer, split_sentences


class FakeLLM:
    name = "fake"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        self.calls.append((system, user))
        return self.reply


PASSAGES = [
    Passage("a", "Statins lower LDL cholesterol.", "A"),
    Passage("b", "Aspirin thins blood.", "B"),
]


def test_split_sentences_keeps_citations_attached() -> None:
    s = split_sentences("Statins lower LDL [1]. Aspirin thins blood [2][1]. Unsupported claim.")
    assert s == ["Statins lower LDL [1].", "Aspirin thins blood [2][1].", "Unsupported claim."]


def test_parse_keeps_cited_drops_uncited_and_out_of_range() -> None:
    raw = "Statins lower LDL [1]. Aspirin thins blood [2][1]. Unsupported claim. Bogus [7]."
    a = parse_answer("q", raw, PASSAGES)
    assert [s.citations for s in a.sentences] == [[1], [1, 2]]
    assert a.dropped == ["Unsupported claim.", "Bogus [7]."]
    assert a.text == "Statins lower LDL [1]. Aspirin thins blood [2][1]."
    assert not a.abstained


def test_abstention() -> None:
    a = parse_answer("q", "I don't know based on these passages.", PASSAGES)
    assert a.abstained and a.sentences == []


def test_answer_builds_prompt_and_handles_empty() -> None:
    llm = FakeLLM("Statins lower LDL [1].")
    a = answer("Do statins lower LDL?", PASSAGES, llm, max_sentences=2)
    system, user = llm.calls[0]
    assert "at most 2 sentences" in system
    assert "[1] A\nStatins lower LDL cholesterol." in user
    assert user.endswith("Question: Do statins lower LDL?")
    assert a.sentences[0].citations == [1]
    assert answer("q", [], llm).abstained


def test_trailing_citation_attaches_to_previous_sentence():
    from search_engine.answer import split_sentences

    assert split_sentences("A thing. [1] Second thing [2].") == [
        "A thing. [1]",
        "Second thing [2].",
    ]
    assert split_sentences("Alpha.[1] Beta.[2]") == ["Alpha.[1]", "Beta.[2]"]
    assert split_sentences("Only one, with 2.5 inside [1].") == ["Only one, with 2.5 inside [1]."]


def test_leading_citations_attach_to_following_sentence():
    from search_engine.answer import split_sentences

    assert split_sentences("[1] Alpha. [2] Beta.") == ["[1] Alpha.", "[2] Beta."]
    assert split_sentences("Alpha [1]. [2] Beta.") == ["Alpha [1].", "[2] Beta."]
    assert split_sentences("Alpha [1]. [2]") == ["Alpha [1]. [2]"]


def test_citation_only_output_is_not_an_answer():
    from search_engine.answer import Passage, parse_answer

    a = parse_answer("q", "[1] [2]", [Passage("a", "x"), Passage("b", "y")])
    assert a.sentences == [] and a.dropped == ["[1] [2]"]
