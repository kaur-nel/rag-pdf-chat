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


def test_default_config_has_the_planned_memory_values():
    cfg = load_config()
    assert cfg.memory.max_turns == 6
    assert cfg.memory.max_chars_per_turn == 500


def test_config_without_a_memory_block_still_loads_with_defaults(tmp_path):
    cfg = _load_modified(tmp_path, lambda d: d.pop("memory"))
    assert (cfg.memory.max_turns, cfg.memory.max_chars_per_turn) == (6, 500)


@pytest.mark.parametrize(
    "key,value", [("max_turns", 0), ("max_turns", 100), ("max_chars_per_turn", 10)]
)
def test_out_of_range_memory_values_are_rejected(tmp_path, key, value):
    with pytest.raises(ConfigError, match="Invalid config"):
        _load_modified(tmp_path, lambda d: d["memory"].update({key: value}))