*42 project by acampion — RAG against the machine*

# RAG against the machine

A small RAG pipeline over the vLLM tree: chunk the corpus, find the right
source spans with BM25, then ask `Qwen/Qwen3-0.6B` to answer from those
snippets. Scoring is recall@k on character ranges (IoU), same idea as the
moulinette.

## Setup

You need Python 3.10+, [`uv`](https://github.com/astral-sh/uv), and some disk
space (corpus + HF model + venv). On campus machines I keep the heavy stuff
under `/tmp`.

```bash
make install
```

That puts the venv in `/tmp/rag-venv` and points `.venv` at it. Drop a
gitignored `.env` if you need `HF_TOKEN`. Put the corpus in `data/raw/`
(e.g. `data/raw/vllm-0.10.1/`) and the question JSONs in `data/datasets/`.

Useful targets: `make run`, `make debug`, `make clean`, `make lint`
(flake8 + mypy with the subject flags), `make lint-strict`.

## How to run it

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

Against the moulinette:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/AnsweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 --max_context_length 2000
```

Everything path-related is a CLI argument — nothing hard-coded for the
evaluator.

## What the pieces do

1. **`Index`** — walks `data/raw`, splits files, tokenizes (with identifier
   splitting), writes a BM25S index + corpus metadata into `data/processed/`.
2. **`Retriever`** — same text prep on the query, returns top-k
   `MinimalSource` (path + character span).
3. **`Generator`** — rereads those spans from disk, prompts Qwen, dumps
   `StudentSearchResultsAndAnswer` JSON.
4. **`Evaluator`** — optional local recall@k; the real grade comes from the
   moulinette binary.

`src/cli.py` (Fire) glues it together.

## Chunking & retrieval

Language-aware splitters from LangChain: Python for `.py`, Markdown for `.md`,
generic recursive for the rest. Default chunk size is 2000 chars with ~10%
overlap so a definition is less likely to get cut in half. Spans are stored as
`[first, last)` with the exact corpus `file_path` — that path has to match
ground truth byte-for-byte or IoU is zero.

Retrieval is plain lexical BM25 ([bm25s](https://github.com/xhluca/bm25s)).
Before tokenizing, CamelCase and underscores are split (`ModelRunner` /
`trust_remote_code` → separate tokens) so code questions match identifiers
better. Hits are locations, not full text; the generator reads the snippets
when needed.

## Scores

Moulinette (`evaluate_student_search_results`, IoU 0.05, max context 2000):

| Dataset | @1 | @3 | @5 | @10 | Bar | |
| --- | --- | --- | --- | --- | --- | --- |
| Docs (100) | 60% | 79% | **85%** | 87% | ≥ 80% @5 | PASS |
| Code (99) | 34% | 59% | **66%** | 71% | ≥ 50% @5 | PASS |

Docs are easier: questions often echo the Markdown. Code is messier —
identifiers show up everywhere, and you still need enough span overlap. Full
index build stays under the 5-minute budget; batch search on ~100–200 questions
is well under 90s.

## Why it looks like this

- BM25 for the mandatory part: fast, good on exact names, no extra embedding
  model to babysit. Identifier splitting helps code recall a lot.
- Store offsets, not chunk text — smaller index, reread on generate.
- Skip with `read(n)` instead of `seek`: UTF-8 multi-byte chars break byte
  seeks.
- Qwen3-0.6B as required; prompt tells it to stick to the context.
- uv + `/tmp` venv so home quota on 42 boxes doesn't explode.

## Things that bit me

- Spans over 2000 chars get rejected by the moulinette.
- One wrong `file_path` and that hit is worthless.
- Character vs byte offsets on non-ASCII files.
- Transformers typing (`generate`, tokenizer unions) fighting mypy.
- Local `evaluate` vs the official scorer — keep them separate in your head.

## Links

- [BM25S](https://github.com/xhluca/bm25s) · [paper](https://arxiv.org/abs/2407.03618)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [LangChain text splitters](https://python.langchain.com/docs/concepts/text_splitters/)
- [uv](https://docs.astral.sh/uv/)

### AI use

I used AI assistants for scaffolding, env/Makefile quirks, and typing/CLI edge
cases. Chunking, BM25 retrieval, the generation prompt, and recall scoring were
checked and owned by me before submission.
