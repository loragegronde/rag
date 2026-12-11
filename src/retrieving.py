"""BM25 retrieval over a persisted index."""

from pathlib import Path

import Stemmer
import bm25s
from tqdm import tqdm

from .models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


class Retriever:
    """Load a saved BM25 index and answer single or batch queries."""

    def __init__(self, index_dir: Path) -> None:
        """Load the BM25 index and English stemmer.

        Args:
            index_dir: Directory produced by ``Index.build``.
        """
        self.index_dir: Path = index_dir
        self.retriever: bm25s.BM25 = bm25s.BM25.load(
            str(index_dir), load_corpus=True
        )
        self.stemmer = Stemmer.Stemmer("english")

    def search_single(
        self,
        query: str,
        k: int,
        question_id: str = "q1",
    ) -> MinimalSearchResults:
        """Return the top-k sources for one query.

        Args:
            query: Natural-language question.
            k: Number of sources to return.
            question_id: Identifier stored in the result object.

        Returns:
            Ranked search result for the query.
        """
        query_tokens = bm25s.tokenize(
            [query],
            stemmer=self.stemmer,
            show_progress=False,
        )
        hits = self.retriever.retrieve(
            query_tokens,
            k=k,
            show_progress=False,
            return_as="documents",
        )
        sources = [self._chunk_to_source(chunk) for chunk in hits[0]]
        return MinimalSearchResults(
            question_id=question_id,
            question=query,
            retrieved_sources=sources,
        )

    def search_dataset(
        self,
        dataset_path: Path,
        save_directory: Path,
        k: int,
    ) -> Path:
        """Search every question in a dataset and write JSON results.

        Args:
            dataset_path: Path to a RagDataset JSON file.
            save_directory: Directory for the StudentSearchResults file.
            k: Number of sources to return per question.

        Returns:
            Path of the written StudentSearchResults JSON.
        """
        dataset = RagDataset.model_validate_json(
            dataset_path.read_text(encoding="utf-8")
        )
        queries = [item.question for item in dataset.rag_questions]
        query_ids = [item.question_id for item in dataset.rag_questions]

        queries_tokens = bm25s.tokenize(
            queries,
            stemmer=self.stemmer,
            show_progress=False,
        )
        hits = self.retriever.retrieve(
            queries_tokens,
            k=k,
            show_progress=False,
            return_as="documents",
        )

        all_search_results: list[MinimalSearchResults] = []
        for index in tqdm(range(len(queries)), desc="Formatting results"):
            sources = [
                self._chunk_to_source(chunk) for chunk in hits[index]
            ]
            all_search_results.append(
                MinimalSearchResults(
                    question_id=query_ids[index],
                    question=queries[index],
                    retrieved_sources=sources,
                )
            )

        final_output = StudentSearchResults(
            search_results=all_search_results,
            k=k,
        )
        save_directory.mkdir(parents=True, exist_ok=True)
        save_path = save_directory / dataset_path.name
        _ = save_path.write_text(
            final_output.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        return save_path

    @staticmethod
    def _chunk_to_source(chunk: object) -> MinimalSource:
        """Convert a retrieved corpus entry into a MinimalSource.

        Args:
            chunk: Dictionary with file path and character indices.

        Returns:
            Validated MinimalSource instance.
        """
        if not isinstance(chunk, dict):
            raise TypeError(f"Expected dict chunk, got {type(chunk)!r}")
        return MinimalSource.model_validate(chunk)
