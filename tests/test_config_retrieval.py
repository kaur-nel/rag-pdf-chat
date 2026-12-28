from typing import get_args

import pytest
import yaml

from rag.config import DEFAULT_CONFIG_PATH, ConfigError, RetrievalMethod, load_config
from rag.retrieval import METHODS


def _config_with(tmp_path, **retrieval_changes):
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    data["retrieval"].update(retrieval_changes)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_candidate_pool_smaller_than_top_k_rejected(tmp_path):
    with pytest.raises(ConfigError, match="candidate_pool"):
        load_config(_config_with(tmp_path, top_k=10, candidate_pool=5))


def test_default_config_has_retrieval_settings():
    cfg = load_config()
    assert cfg.retrieval.method == "hybrid_rerank"  # best in docs/retrieval_eval.md
    assert cfg.retrieval.candidate_pool == 20
    assert cfg.retrieval.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_unknown_retrieval_method_rejected(tmp_path):
    with pytest.raises(ConfigError, match="Invalid config"):
        load_config(_config_with(tmp_path, method="magic"))


def test_config_methods_match_retriever_methods():
    assert set(get_args(RetrievalMethod)) == set(METHODS)