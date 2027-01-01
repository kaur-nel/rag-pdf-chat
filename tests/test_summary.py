from dataclasses import dataclass

import pytest

from rag.answer import AnswerService
from rag.llm.base import LLMProvider
from rag.store import RetrievedChunk
from rag.summary import is_summary_request, opening_chunks


def chunk(doc, number):
    return RetrievedChunk(f"{doc}-{number}", doc, f"{doc}.pdf", 1, f"text {number}", 0.0)


@pytest.mark.parametrize("question", [
    "summarize this document", "Summarise the PDFs.", "Can you summarize it please?",
    "give me a short summary", "Provide an overview of these documents",
    "What is this about?", "what's this paper about", "tl;dr",
])
def test_whole_document_requests_are_detected(question):
    assert is_summary_request(question)


@pytest.mark.parametrize("question", [
    "summarize section 3", "Summarize the attention mechanism", "What is this model about to do?",
    "How many heads are used?", "give me a summary of the training results",
])
def test_specific_questions_use_normal_search(question):
    assert not is_summary_request(question)


def test_opening_chunks_are_shared_between_documents():
    chunks = [chunk("a", i) for i in range(10)] + [chunk("b", i) for i in range(2)]
    picked = [c.chunk_id for c in opening_chunks(chunks, 6)]
    assert picked == ["a-0", "a-1", "a-2", "a-3", "b-0", "b-1"]
    assert len(opening_chunks(chunks, 50)) == 12
    assert opening_chunks([], 8) == []


class Store:
    def list_documents(self, session_id):
        return ["a"]

    def get_all_chunks(self, session_id):
        return [chunk("a", i) for i in range(20)]


class NoSearch:
    def search(self, session_id, question):
        raise AssertionError("a summary request must not use similarity search")


class Fixed(LLMProvider):
    name = "fixed"

    def generate(self, prompt, system=None):
        return "An overview [1]."

    def stream(self, prompt, system=None):
        yield self.generate(prompt, system)


def test_a_summary_request_is_answered_from_the_opening_chunks():
    service = AnswerService(NoSearch(), Store(), Fixed(), summary_chunks=3)
    answer = service.ask("s", "summarize this document")
    assert answer.status == "answered"
    assert [s.chunk_id for s in answer.sources] == ["a-0", "a-1", "a-2"]
