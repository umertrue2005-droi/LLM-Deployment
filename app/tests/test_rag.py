"""Unit tests for the RAG core (no model, ChromaDB or network required)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import (REFUSAL_TEXT, Retrieved, Settings, answer_question, build_user_prompt,  # noqa: E402
                 chunk_text, distance_to_similarity, filter_relevant, is_refusal, load_pdf_chunks)

PDF = Path(os.getenv("PDF_PATH", Path(__file__).resolve().parents[2] / "data" / "real_estate.pdf"))


def test_chunk_text_overlap_and_coverage():
    text = " ".join(f"Sentence number {i} about houses." for i in range(100))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert "Sentence number 0" in chunks[0] and "Sentence number 99" in chunks[-1]


def test_chunk_text_empty_and_invalid():
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_similarity_and_filter():
    assert distance_to_similarity(0.25) == pytest.approx(0.75)
    docs = [Retrieved("a", 1, 0.8), Retrieved("b", 2, 0.1)]
    assert [d.page for d in filter_relevant(docs, 0.3)] == [1]


def test_prompt_contains_pages_and_question():
    prompt = build_user_prompt("What is the tax rate?", [Retrieved("Tax is 1.25%", 5, 0.9)])
    assert "[Page 5] Tax is 1.25%" in prompt and "What is the tax rate?" in prompt


def test_is_refusal():
    assert is_refusal(REFUSAL_TEXT)
    assert is_refusal("I'm sorry, but the provided context does not contain an answer about Bitcoin.")
    assert is_refusal("There is no information about who won the World Cup in the provided text.")
    assert not is_refusal("The median price is $412,000 [Page 1]")


@pytest.mark.skipif(not PDF.exists(), reason="sample PDF not generated")
def test_pdf_has_five_pages_of_chunks():
    chunks = load_pdf_chunks(str(PDF))
    assert {c.page for c in chunks} == {1, 2, 3, 4, 5}


class FakeStore:
    def __init__(self, docs):
        self.docs = docs

    def search(self, query, k):
        return self.docs[:k]


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def generate(self, system, prompt):
        self.calls += 1
        return self.answer, 12


def test_answer_refuses_without_calling_llm_when_nothing_relevant():
    llm = FakeLLM("should not be used")
    res = answer_question("Bitcoin price?", FakeStore([Retrieved("x", 1, 0.05)]), llm, Settings())
    assert res.refused and res.answer == REFUSAL_TEXT and llm.calls == 0


def test_answer_with_citations():
    llm = FakeLLM("The tax rate is 1.25% [Page 5]")
    res = answer_question("tax?", FakeStore([Retrieved("Tax is 1.25%", 5, 0.7)]), llm, Settings())
    assert not res.refused and res.citations[0].page == 5 and res.generated_tokens == 12


def test_llm_refusal_is_normalised():
    res = answer_question("q", FakeStore([Retrieved("t", 1, 0.9)]), FakeLLM("I don't know."), Settings())
    assert res.refused and res.citations == []
