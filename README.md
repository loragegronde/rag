*This project has been created as part of the 42 curriculum by acampion.*

# RAG against the machine

## Description

This project builds a Retrieval-Augmented Generation (RAG) pipeline over the
provided vLLM codebase. Documents are chunked and indexed with BM25, a question
retrieves the top-k source locations (file path + character range), and
`Qwen/Qwen3-0.6B` answers from those snippets. Retrieval quality is measured
with recall@k using IoU overlap on character ranges — the same idea as the
moulinette.

## Instructions

### Requirements

- Python 3.10+
- [`uv`](https://github.com/astral-sh/uv)
- Disk space for the vLLM corpus, the Hugging Face model cache, and the Python
  environment (on campus, prefer `/tmp` for heavy caches)

### Installation

```bash
make install
# or: uv sync
```

The Makefile puts the venv in `/tmp/rag-venv` and symlinks `.venv` to it.
Optional secrets such as `HF_TOKEN` go in a gitignored `.env`.

Put the corpus under `data/raw/` (for example `data/raw/vllm-0.10.1/`) and the
question datasets under `data/datasets/`.

### Execution

```bash
# Build the index (chunk size 2000 — moulinette max_context_length)
uv run python -m src index --max_chunk_size 2000

# One query
uv run python -m src search "How does LoRA loading work?" --k 10
uv run python -m src answer "How does LoRA loading work?" --k 10

# Whole dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

# Local recall check (defense uses ./moulinette)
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
| `make lint` | flake8 + mypy with the subject flags |
| `make lint-strict` | same with `--strict` |

## System architecture

The pipeline has four stages, wired by a Fire CLI in `src/cli.py`. Paths are
always CLI arguments — nothing hard-coded for the evaluator.

1. **Index (`Index`)** — walks `data/raw`, keeps `.py` / `.md` / `.txt` /
   `.rst`, splits files into chunks, preps and tokenizes the text, builds a
   BM25S index, and saves it under `data/processed/` with metadata
   `(file_path, first_character_index, last_character_index)`.
2. **Retrieve (`Retriever`)** — preps and tokenizes the question the same way,
   asks BM25S for the top-k chunks, returns only source locations
   (`MinimalSource`). Snippet text is not stored in the search JSON.
3. **Generate (`Generator`)** — rereads those character ranges from disk, builds
   a prompt for `Qwen/Qwen3-0.6B`, writes
   `StudentSearchResultsAndAnswer`.
4. **Evaluate (`Evaluator` / moulinette)** — for each question, checks whether
   any top-k hit overlaps a gold source (same path, IoU > 0.05). Averages into
   Recall@1 / @3 / @5 / @10. Local `evaluate` is for your own checks; the
   official score comes from `./moulinette`.

```
data/raw ──► Index ──► data/processed
                           │
question ──► Retriever ────┘──► top-k sources
                           │
                           ▼
                      Generator (Qwen) ──► answer JSON
                           │
              gold dataset ┴──► evaluate / moulinette ──► recall@k
```

## Chunking strategy

Language-aware LangChain splitters:

- **Python (`.py`)** — `RecursiveCharacterTextSplitter` with `Language.PYTHON`
- **Markdown (`.md`)** — same with `Language.MARKDOWN`
- **Other (`.txt`, `.rst`)** — generic recursive splitter

Default `--max_chunk_size` is **2000** characters (moulinette
`max_context_length`). Overlap is about 10% of the chunk size so a definition
is less likely to be cut in half. Each chunk is stored as a character range
`[first_character_index, last_character_index)` with the exact corpus
`file_path`. That path must match ground truth exactly or IoU is zero.

## Retrieval method

Lexical **BM25** via [bm25s](https://github.com/xhluca/bm25s) — classic term
scoring, not embeddings.

In plain words, a chunk ranks higher when:

- query words appear often in it (term frequency),
- those words are rare across the corpus (IDF),
- the chunk isn’t just long for free (length normalization).

If a token never appears in the chunk, it adds nothing.

In this project the flow is:

1. **Prep** — split CamelCase and underscores (`ModelRunner`,
   `trust_remote_code`) so a normal question can still match code names.
2. **Tokenize** — `bm25s.tokenize` into a bag of tokens. No English stemmer;
   it hurt identifiers more than it helped.
3. **Index** — build the inverted index and IDF stats over all chunks.
4. **Retrieve** — score chunks against the query, keep top-k, attach the saved
   path and character offsets.

Hits are locations, not full text. At generate time the generator opens the
file again and reads with character `read(n)` (not byte `seek`), because UTF-8
multi-byte characters would break byte offsets.

## Performance analysis

Official moulinette (`evaluate_student_search_results`, IoU 0.05,
`max_context_length=2000`):

| Dataset | @1 | @3 | @5 | @10 | Bar | |
| --- | --- | --- | --- | --- | --- | --- |
| Docs (100) | 60% | 79% | **85%** | 87% | ≥ 80% @5 | PASS |
| Code (99) | 34% | 59% | **66%** | 71% | ≥ 50% @5 | PASS |

Docs are friendlier — questions often reuse the Markdown wording. Code is
harder: the same name lives in many files, and you still need enough character
overlap with the gold range. Indexing the full vLLM tree stays under the
5-minute budget; batch search on ~100–200 questions is well under 90s.

## Design decisions

- **BM25 over dense embeddings** for the mandatory part: fast, strong on exact
  names, no extra embedding model. Identifier splitting helped code recall a
  lot.
- **Character offsets instead of storing chunk text** in the index: smaller
  metadata, snippets are reread when generating.
- **Character `read(n)` instead of byte `seek`**: UTF-8 multi-byte characters
  would break byte seeks.
- **`Qwen/Qwen3-0.6B` as required**; the prompt tells it to stick to the
  context and keep answers short.
- **uv + `/tmp` venv** so the home quota on 42 machines survives.

## Challenges faced

- Keeping sources ≤ 2000 characters so the moulinette accepts them.
- Matching `file_path` exactly against ground truth.
- Character vs byte offsets on non-ASCII files.
- Transformers typing (`generate`, tokenizer unions) fighting mypy.
- Separating local `evaluate` from the official moulinette scorer.
- Fire treating bare words as positionals (`index raw_directory ...`) — use
  flags like `--raw_directory`.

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
- Okapi BM25 overview: https://en.wikipedia.org/wiki/Okapi_BM25
- Qwen3 model card: https://huggingface.co/Qwen/Qwen3-0.6B
- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- uv: https://docs.astral.sh/uv/
- Project subject: *RAG against the machine* (42 curriculum)

### How AI was used

AI helped in the project with the overall understanding of the subject and tested a lots of edge cases.I also used it for the Makefile and the README. Mainly, i used it throught the project to help understnad and use the libraries.