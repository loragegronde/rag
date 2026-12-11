"""Generate answers from retrieved sources with a local LM."""

from pathlib import Path

import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from .models import (
    MinimalAnswer,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_CHARS = 6000


class Generator:
    """Answer questions grounded in retrieved source snippets."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Load the tokenizer and causal LM.

        Args:
            model_name: Hugging Face model id (default Qwen/Qwen3-0.6B).
        """
        if torch.cuda.is_available():
            device = "cuda"
            dtype = torch.bfloat16
        else:
            device = "cpu"
            dtype = torch.float32

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise RuntimeError(f"Failed to load tokenizer: {model_name}")
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device,
        )

    def answer(self, question: str, sources: list[MinimalSource]) -> str:
        """Generate an answer for one question from its sources.

        Args:
            question: User question.
            sources: Retrieved source locations to ground the answer.

        Returns:
            Model answer text with thinking tags stripped.
        """
        context = self._context(sources)
        messages = [
            {
                "role": "user",
                "content": (
                    "Answer using ONLY the context below. "
                    "Quote exact code expressions or literals; "
                    "do not invent numbers.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {question}"
                ),
            }
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(prompt, str):
            raise TypeError(f"Expected str prompt, got {type(prompt)!r}")

        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = inputs.to(self.model.device)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id

        generate = getattr(self.model, "generate")
        with torch.inference_mode():
            outputs = generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=pad_token_id,
            )

        prompt_len = int(inputs["input_ids"].shape[1])
        text = self.tokenizer.decode(
            outputs[0][prompt_len:], skip_special_tokens=True
        )
        if not isinstance(text, str):
            raise TypeError(f"Expected str decode, got {type(text)!r}")
        return text.split("</think>")[-1].strip()

    def answer_dataset(
        self, search_results_path: Path, save_directory: Path
    ) -> Path:
        """Answer every search result in a file and save the output.

        Args:
            search_results_path: Path to a StudentSearchResults JSON.
            save_directory: Directory for the answered JSON file.

        Returns:
            Path of the written StudentSearchResultsAndAnswer file.
        """
        search_results = StudentSearchResults.model_validate_json(
            search_results_path.read_text(encoding="utf-8")
        )
        answers = [
            MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=self.answer(
                    result.question, result.retrieved_sources
                ),
            )
            for result in tqdm(
                search_results.search_results, desc="Generating answers"
            )
        ]
        output = StudentSearchResultsAndAnswer(
            search_results=answers,
            k=search_results.k,
        )
        save_directory.mkdir(parents=True, exist_ok=True)
        save_path = save_directory / search_results_path.name
        _ = save_path.write_text(
            output.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return save_path

    def _context(self, sources: list[MinimalSource]) -> str:
        """Pack retrieved snippets into the character budget.

        Args:
            sources: Retrieved source locations in rank order.

        Returns:
            Concatenated context string for the prompt.
        """
        parts: list[str] = []
        size = 0
        for source in sources:
            text = self._read(source)
            if not text:
                continue
            block = (
                f"Source: {source.file_path} "
                f"[{source.first_character_index}:"
                f"{source.last_character_index}]\n{text}"
            )
            if parts and size + len(block) > MAX_CONTEXT_CHARS:
                break
            parts.append(block[:MAX_CONTEXT_CHARS])
            size += len(block)
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _read(source: MinimalSource) -> str:
        """Read a source snippet using character offsets.

        Args:
            source: File path and character range to extract.

        Returns:
            Snippet text, or an empty string on read failure.
        """
        start = source.first_character_index
        length = source.last_character_index - start
        try:
            with open(source.file_path, "r", encoding="utf-8") as handle:
                _ = handle.read(start)
                return handle.read(length)
        except (OSError, UnicodeDecodeError) as exc:
            print(f"Error reading {source.file_path}: {exc}")
            return ""
