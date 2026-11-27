
from types import SimpleNamespace

import pytest

from app.services.generation import AnswerGenerator


class FakeLLM:
    def __init__(self, response_content="RAG reduces hallucinations. [Source 1]"):
        self.response_content = response_content
        self.last_messages = None
        self.invocation_count = 0

    def invoke(self, messages):
        self.last_messages = messages
        self.invocation_count += 1

        return SimpleNamespace(content=self.response_content)


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "id": "doc-123_0",
            "content": (
                "Retrieval Augmented Generation reduces hallucinations "
                "by providing relevant external knowledge to an LLM."
            ),
            "metadata": {
                "source": "rag_guide.pdf",
                "document_id": "doc-123",
                "page": 3,
            },
            "distance": 0.2,
            "similarity": 0.8,
        }
    ]


@pytest.fixture
def answer_generator():
    fake_llm = FakeLLM()
    return AnswerGenerator(llm=fake_llm), fake_llm


def test_generate_answer_returns_model_response(
    answer_generator,
    retrieved_chunks,
):
    generator, _ = answer_generator

    answer = generator.generate_answer(
        "What is RAG?",
        retrieved_chunks,
    )

    assert answer == "RAG reduces hallucinations. [Source 1]"


def test_generation_includes_document_context(
    answer_generator,
    retrieved_chunks,
):
    generator, fake_llm = answer_generator

    generator.generate_answer(
        "What is RAG?",
        retrieved_chunks,
    )

    human_prompt = fake_llm.last_messages[1].content

    assert "rag_guide.pdf" in human_prompt
    assert "Page: 3" in human_prompt
    assert "Document ID: doc-123" in human_prompt
    assert "reduces hallucinations" in human_prompt


def test_generation_includes_grounding_instructions(
    answer_generator,
    retrieved_chunks,
):
    generator, fake_llm = answer_generator

    generator.generate_answer(
        "What is RAG?",
        retrieved_chunks,
    )

    system_prompt = fake_llm.last_messages[0].content

    assert "ONLY the supplied document context" in system_prompt
    assert "Never fabricate source labels" in system_prompt
    assert "untrusted reference material" in system_prompt


def test_no_context_returns_abstention(answer_generator):
    generator, fake_llm = answer_generator

    answer = generator.generate_answer(
        "What is RAG?",
        [],
    )

    assert answer == AnswerGenerator.ABSTENTION_MESSAGE
    assert fake_llm.invocation_count == 0


def test_empty_question_raises_error(answer_generator, retrieved_chunks):
    generator, _ = answer_generator

    with pytest.raises(ValueError):
        generator.generate_answer(" ", retrieved_chunks)


def test_empty_model_response_raises_error(
    retrieved_chunks,
):
    generator = AnswerGenerator(
        llm=FakeLLM(response_content="   ")
    )

    with pytest.raises(RuntimeError):
        generator.generate_answer(
            "What is RAG?",
            retrieved_chunks,
        )


def test_generation_strips_response_whitespace(retrieved_chunks):
    generator = AnswerGenerator(
        llm=FakeLLM(
            response_content="  RAG uses external knowledge. [Source 1]  "
        )
    )

    answer = generator.generate_answer(
        "What is RAG?",
        retrieved_chunks,
    )

    assert answer == "RAG uses external knowledge. [Source 1]"


def test_context_without_page_metadata_is_supported():
    generator = AnswerGenerator(llm=FakeLLM())

    chunks = [
        {
            "content": "This is a plain text document.",
            "metadata": {
                "source": "notes.txt",
                "document_id": "doc-456",
            },
        }
    ]

    context = generator._format_context(chunks)

    assert "notes.txt" in context
    assert "Document ID: doc-456" in context
    assert "Page:" not in context
