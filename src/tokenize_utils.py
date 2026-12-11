"""Shared text prep for BM25 indexing and querying."""

from __future__ import annotations

import re

_CAMEL = re.compile(r"([a-z0-9])([A-Z])")


def prepare_text(text: str) -> str:
    """Split identifiers so BM25 can match code-like tokens.

    CamelCase becomes spaced words and underscores become spaces, e.g.
    ``trust_remote_code`` / ``ModelRunner`` → tokens BM25 can hit from a
    natural-language question.
    """
    return _CAMEL.sub(r"\1 \2", text).replace("_", " ")
