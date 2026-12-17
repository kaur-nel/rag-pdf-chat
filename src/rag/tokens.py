"""Token counting that matches the embedding model's own tokenizer."""
from __future__ import annotations

from collections.abc import Callable

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

TokenCounter = Callable[[str], int]

_SANITY_WORDS = 1000


def make_token_counter(model_name: str) -> TokenCounter:
    """Download (once) the model's tokenizer and wrap it as a text -> token-count function.

    Written against tokenizers 0.23.x (the classic API), the version that
    transformers and sentence-transformers require. The version is pinned in
    requirements.txt; tokenizers 1.0.0 has a different API and does not work here.
    """
    path = hf_hub_download(repo_id=model_name, filename="tokenizer.json")
    tokenizer = Tokenizer.from_file(path)
    # The hub file truncates and pads at 128 tokens, which would cap every count.
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    if count("word " * _SANITY_WORDS) < _SANITY_WORDS:
        raise RuntimeError("Tokenizer is truncating input; token counts would be wrong")
    return count