"""Token counting that matches the embedding model's own tokenizer."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

TokenCounter = Callable[[str], int]

_SANITY_WORDS = 1000


def make_token_counter(model_name: str) -> TokenCounter:
    """Download (once) the model's tokenizer and wrap it as a text -> token-count function.

    Written against tokenizers 1.0.0, where a Tokenizer is a configuration object and
    encoding goes through the CompiledTokenizer returned by .compile().
    """
    path = hf_hub_download(repo_id=model_name, filename="tokenizer.json")
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    # The hub file truncates and pads at 128 tokens, which would cap every count.
    config["truncation"] = None
    config["padding"] = None
    compiled = Tokenizer.from_str(json.dumps(config)).compile()

    def count(text: str) -> int:
        encoding = compiled.encode(
            text, add_special_tokens=False, truncation=None, padding=None
        )
        return len(encoding.ids)

    if count("word " * _SANITY_WORDS) < _SANITY_WORDS:
        raise RuntimeError("Tokenizer is truncating input; token counts would be wrong")
    return count