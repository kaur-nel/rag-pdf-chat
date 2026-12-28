"""Test-wide safety net: no test may download or load the real cross-encoder.

The shipped config uses a reranking method, so any test that builds a retriever from the
default config would otherwise load a real model. Tests that care which reranker was created
patch `rag.rerank.CrossEncoderReranker` again themselves.
"""
from __future__ import annotations

import pytest

from tests.helpers import FakeReranker


@pytest.fixture(autouse=True)
def _no_real_reranker(monkeypatch):
    monkeypatch.setattr(
        "rag.rerank.CrossEncoderReranker", lambda *args, **kwargs: FakeReranker()
    )
