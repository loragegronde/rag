"""Command-line interface for the RAG pipeline."""

from pathlib import Path

from pydantic import ValidationError

from .evaluating import Evaluator
from .generator import Generator
from .indexing import Index
from .retrieving import Retriever


class Cli:
    """Commands available through the command-line interface."""

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_directory: str = "data/raw",
        index_directory: str = "data/processed",
    ) -> None:
        """Build an index from raw documents.

        Args:
            max_chunk_size: Maximum chunk length in characters (default 2000).
            raw_directory: Directory that contains the corpus to index.
            index_directory: Directory where the BM25 index is written.
        """
        try:
            int(str(max_chunk_size))
            if max_chunk_size <= 0:
                raise ValueError
        except ValueError:
            print("Error: max_chunk_size must be a positive integer")
            return
        raw_dir = self._validate_directory(raw_directory, create=False)
        if raw_dir is None:
            return
        index_dir = self._validate_directory(index_directory, create=True)
        if index_dir is None:
            return

        Index(max_chunk_size, raw_dir, index_dir).build()

    def search(
        self,
        query: str,
        index_directory: str = "data/processed",
        k: int = 10,
    ) -> None:
        """Return the top-k sources for a single query.

        Args:
            query: Natural-language question to search.
            index_directory: Directory of the persisted BM25 index.
            k: Number of sources to return.
        """
        if not self._validate_query(query, k):
            return
        index_dir = self._ensure_index(index_directory)
        if index_dir is None:
            return

        try:
            result = Retriever(index_dir).search_single(query, k)
        except (OSError, ValueError, ValidationError) as exc:
            print(f"Error during search: {exc}")
            return

        for source in result.retrieved_sources:
            start = source.first_character_index
            end = source.last_character_index
            print(f"{source.file_path} [{start}:{end}]")

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        index_directory: str = "data/processed",
        k: int = 10,
    ) -> None:
        """Search every query in a dataset and save the results.

        Args:
            dataset_path: Path to a RagDataset JSON file.
            save_directory: Directory for the StudentSearchResults JSON.
            index_directory: Directory of the persisted BM25 index.
            k: Number of sources to return per question.
        """
        if not self._validate_k(k):
            return

        dataset_file = self._validate_path(dataset_path)
        if dataset_file is None:
            return
        index_dir = self._ensure_index(index_directory)
        if index_dir is None:
            return
        save_dir = self._validate_directory(save_directory, create=True)
        if save_dir is None:
            return

        try:
            save_path = Retriever(index_dir).search_dataset(
                dataset_file, save_dir, k
            )
        except (OSError, ValueError, ValidationError) as exc:
            print(f"Error during search_dataset: {exc}")
            return
        print(f"Saved student_search_results to {save_path}")

    def answer(
        self,
        query: str,
        index_directory: str = "data/processed",
        k: int = 10,
    ) -> None:
        """Answer a single query using retrieved context.

        Args:
            query: Natural-language question to answer.
            index_directory: Directory of the persisted BM25 index.
            k: Number of sources to retrieve for the answer.
        """
        if not self._validate_query(query, k):
            return
        index_dir = self._ensure_index(index_directory)
        if index_dir is None:
            return

        try:
            result = Retriever(index_dir).search_single(query, k)
            print(Generator().answer(query, result.retrieved_sources))
        except (OSError, ValueError, ValidationError, RuntimeError) as exc:
            print(f"Error during answer: {exc}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        index_directory: str = "data/processed",
    ) -> None:
        """Generate answers for previously retrieved dataset results.

        Args:
            student_search_results_path: Path to a StudentSearchResults JSON.
            save_directory: Directory for the answered JSON output.
            index_directory: Kept for CLI compatibility (unused).
        """
        _ = index_directory
        results_file = self._validate_path(student_search_results_path)
        if results_file is None:
            return
        save_dir = self._validate_directory(save_directory, create=True)
        if save_dir is None:
            return

        try:
            save_path = Generator().answer_dataset(results_file, save_dir)
        except (OSError, ValueError, ValidationError, RuntimeError) as exc:
            print(f"Error during answer_dataset: {exc}")
            return
        print(f"Saved student_search_results_and_answer to {save_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        index_directory: str = "data/processed",
        k: int = 10,
    ) -> None:
        """Report recall@k against a ground-truth answered dataset.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            dataset_path: Path to an AnsweredQuestions RagDataset JSON.
            index_directory: Used if search results must be rebuilt.
            k: Top-k used when rebuilding missing search results.
        """
        dataset_file = Path(dataset_path)
        if not dataset_file.is_file():
            print(f"Dataset not found: {dataset_file}")
            return

        results_file = Path(student_search_results_path)
        if not results_file.is_file():
            print(
                f"Search results not found at {results_file}; "
                "running search_dataset..."
            )
            self.search_dataset(
                dataset_path=dataset_path,
                save_directory=str(results_file.parent),
                index_directory=index_directory,
                k=k,
            )
            if not results_file.is_file():
                print(f"Failed to create search results: {results_file}")
                return

        try:
            _ = Evaluator().evaluate(results_file, dataset_file)
        except (OSError, ValueError, ValidationError) as exc:
            print(f"Error during evaluate: {exc}")

    def _ensure_index(self, index_directory: str) -> Path | None:
        """Return the index directory, building it if it is missing."""
        index_path = Path(index_directory)
        if not index_path.is_dir():
            print(f"Index not found at {index_directory}; building...")
            self.index(index_directory=index_directory)
        return self._validate_directory(index_directory, create=False)

    @staticmethod
    def _validate_directory(path: str, *, create: bool) -> Path | None:
        """Validate a directory path, optionally creating it."""
        directory = Path(path)
        if directory.is_dir():
            return directory
        if create:
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                print(f"Error creating directory {directory}: {exc}")
                return None
            return directory
        print(f"Directory not found: {directory}")
        return None

    @staticmethod
    def _validate_path(path: str) -> Path | None:
        """Validate that ``path`` points to an existing file."""
        file_path = Path(path)
        if file_path.is_file():
            return file_path
        print(f"File not found: {file_path}")
        return None

    @staticmethod
    def _validate_k(k: int) -> bool:
        """Return True if ``k`` is a valid positive top-k."""
        try:
            int(str(k))
            if k <= 0:
                raise ValueError
        except ValueError:
            print("Error: k must be a positive integer")
            return False
        return True

    @staticmethod
    def _validate_query(query: str, k: int) -> bool:
        """Return True if ``query`` and ``k`` are usable."""
        if not Cli._validate_k(k):
            return False
        if not query.strip():
            print("Error: Query cannot be empty")
            return False
        return True
