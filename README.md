*This project has been created as part of the 42 curriculum by acampion.*

# RAG against the machine

## Description

This project implements a Retrieval-Augmented Generation (RAG) pipeline over the
provided vLLM codebase. Documents are chunked and indexed with BM25, questions
retrieve the top-k source locations (file path + character span), and
`Qwen/Qwen3-0.6B` generates an answer grounded in those snippets. Retrieval
quality is measured with recall@k (IoU overlap on character ranges).

## Instructions

### Requirements

- Python 3.10+
- [`uv`](https://github.com/astral-sh/uv)
- Enough disk space for the vLLM corpus, the Hugging Face model cache, and the
  Python environment (prefer placing heavy caches under `/tmp` on campus)

### Installation

```bash
make install
# or: uv sync
```

The Makefile creates the virtualenv at `/tmp/rag-venv` and symlinks `.venv` to
it. Optional secrets such as `HF_TOKEN` belong in a gitignored `.env` file.

Place the vLLM corpus under `data/raw/` (for example `data/raw/vllm-0.10.1/`)
and the question datasets under `data/datasets/`.

### Execution

```bash
# Index the corpus (default chunk size 2000)
uv run python -m src index --max_chunk_size 2000

# Single-query search
uv run python -m src search "How does LoRA loading work?" --k 10

# Batch search (scope save_directory by dataset)
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# Answer one query
uv run python -m src answer "How does LoRA loading work?" --k 10

# Answer a previously retrieved dataset
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

# Local recall@k (for your own testing; defense uses the moulinette)
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/AnsweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### Makefile targets

| Target | Action |
| --- | --- |
| `make install` | `uv sync` + `.venv` symlink |
| `make run` | `uv run python -m src` |
| `make debug` | run under `pdb` |
| `make clean` | remove `__pycache__` / `.mypy_cache` |
| `make lint` | `flake8 .` and `mypy .` with the subject flags |
| `make lint-strict` | same with `--strict` |

## System architecture

1. **Indexing (`Index`)** — walk `data/raw`, chunk files, tokenize with stemming,
   persist a BM25S index and corpus metadata under `data/processed/`.
2. **Retrieval (`Retriever`)** — tokenize the query the same way, return top-k
   `MinimalSource` entries.
3. **Generation (`Generator`)** — reread snippet text from disk, build a
   context-bounded prompt, run `Qwen/Qwen3-0.6B`, write
   `StudentSearchResultsAndAnswer` JSON.
4. **Evaluation (`Evaluator`)** — optional local recall@k against answered
   datasets (official scoring uses the provided moulinette binary).

The Fire CLI in `src/cli.py` wires these stages. Paths are always CLI arguments.

## Chunking strategy

- **Python (`.py`)**: `RecursiveCharacterTextSplitter` with `Language.PYTHON`.
- **Markdown (`.md`)**: splitter with `Language.MARKDOWN`.
- **Other text (`.txt`, `.rst`)**: generic recursive splitter.

Default `--max_chunk_size` is **2000** characters (moulinette
`max_context_length`). Overlap is about 10% of the chunk size so definitions are
less often split across boundaries. Each chunk is stored as a character range
`[first_character_index, last_character_index)` with the exact corpus
`file_path`.

## Retrieval method

Lexical **BM25** via [bm25s](https://github.com/xhluca/bm25s), with English
stemming (PyStemmer) at both index and query time. Results are ranked BM25
scores; each hit is a source location, not raw text. Paths must match the
ingested corpus verbatim (for example
`data/raw/vllm-0.10.1/docs/features/lora.md`).

## Performance analysis

Measured locally with `evaluate` / moulinette-style IoU recall (threshold 0.05):

| Dataset | Recall@5 | Subject bar |
| --- | --- | --- |
| Docs | ~84% | ≥ 80% |
| Code | ~53% | ≥ 50% |

Docs questions align better with Markdown wording; code questions are harder
because identifiers appear in many files and spans need enough IoU with the
reference. Indexing the full vLLM tree stays under the 5-minute budget on a
campus machine; batch retrieval of ~100–200 questions stays under 90 seconds.

## Design decisions

- **BM25 over dense embeddings** for the mandatory part: strong on exact
  identifiers, fast, no extra embedding model.
- **Character offsets instead of storing chunk text** in the index corpus: small
  metadata, snippets are reread when generating.
- **Character-based file reads** (`read(n)` skip) instead of `seek`: UTF-8
  multi-byte characters would break byte seeks.
- **Qwen/Qwen3-0.6B** as required; prompt instructs the model to answer only from
  context and quote literals.
- **uv + `/tmp` venv** to avoid filling the home quota on 42 machines.

## Challenges faced

- Keeping source spans ≤ 2000 characters so the moulinette accepts outputs.
- Matching paths exactly against ground truth.
- Character vs byte offsets on non-ASCII files.
- Transformers typing noise around `generate` / tokenizer unions under static
  checkers.
- Separating local `evaluate` from the official moulinette scorer.

## Example usage

```bash
make install
uv run python -m src index --max_chunk_size 2000
uv run python -m src search_dataset \
  --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/AnsweredQuestions
./moulinette evaluate_student_search_results \
  data/output/search_results/AnsweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 --max_context_length 2000
```

## Resources

- BM25S library: https://github.com/xhluca/bm25s
- BM25S paper: https://arxiv.org/abs/2407.03618
- Qwen3 model card: https://huggingface.co/Qwen/Qwen3-0.6B
- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- uv: https://docs.astral.sh/uv/
- Project subject: *RAG against the machine* (42 curriculum)

### How AI was used

AI assistants were used to draft scaffolding, debug typing/tooling issues
(Makefile, uv env under `/tmp`, static checkers), and iterate on CLI edge-case
handling. All pipeline logic (chunking, BM25 retrieval, generation prompt,
recall evaluation) was reviewed, tested, and owned by the author before
submission.
