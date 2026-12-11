"""Pydantic data models exchanged between RAG pipeline stages."""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A source location inside the indexed corpus."""

    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSearchResults(BaseModel):
    """Retrieved sources for a single question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search result extended with a generated answer."""

    answer: str


class UnansweredQuestion(BaseModel):
    """A dataset question without ground-truth sources."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A dataset question with ground-truth sources and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A collection of RAG questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class StudentSearchResults(BaseModel):
    """Batch search output written by ``search_dataset``."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Batch answer output written by ``answer_dataset``."""

    search_results: list[MinimalAnswer]
    k: int
