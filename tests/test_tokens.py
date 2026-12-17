import pytest

from rag.config import load_config
from rag.tokens import make_token_counter


@pytest.fixture(scope="module")
def counter():
    return make_token_counter(load_config().embeddings.model_name)


def test_counts_simple_text(counter):
    assert counter("hello world") == 2


def test_long_text_is_not_truncated(counter):
    assert counter("word " * 500) == 500


def test_empty_text_is_zero(counter):
    assert counter("") == 0