from pathlib import Path

import pytest
import yaml

from rag.config import DEFAULT_CONFIG_PATH, ConfigError, load_config


def _load_modified(tmp_path: Path, mutate):
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    mutate(data)
    out = tmp_path / "config.yaml"
    out.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(out)


def test_default_config_has_the_planned_session_limits():
    cfg = load_config()
    assert cfg.limits.max_docs_per_session == 5
    assert cfg.limits.max_chunks_per_session == 1500


def test_config_without_the_session_limits_still_loads_with_defaults(tmp_path):
    def drop(d):
        d["limits"].pop("max_docs_per_session")
        d["limits"].pop("max_chunks_per_session")

    cfg = _load_modified(tmp_path, drop)
    assert (cfg.limits.max_docs_per_session, cfg.limits.max_chunks_per_session) == (5, 1500)


@pytest.mark.parametrize("key", ["max_docs_per_session", "max_chunks_per_session"])
def test_a_session_limit_of_zero_is_rejected(tmp_path, key):
    with pytest.raises(ConfigError, match="Invalid config"):
        _load_modified(tmp_path, lambda d: d["limits"].update({key: 0}))