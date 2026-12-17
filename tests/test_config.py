from pathlib import Path

import pytest
import yaml

from rag.config import DEFAULT_CONFIG_PATH, ConfigError, load_config, require_api_key


def _write_modified(tmp_path: Path, mutate) -> Path:
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    mutate(data)
    out = tmp_path / "config.yaml"
    out.write_text(yaml.safe_dump(data), encoding="utf-8")
    return out


def test_default_config_loads_and_paths_are_absolute():
    cfg = load_config()
    assert cfg.chunking.chunk_tokens == 200
    assert cfg.paths.raw_dir.is_absolute()


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_invalid_yaml_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)


def test_non_mapping_raises(tmp_path):
    bad = tmp_path / "list.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(bad)


def test_overlap_must_be_smaller_than_chunk(tmp_path):
    path = _write_modified(tmp_path, lambda d: d["chunking"].update(overlap_tokens=800))
    with pytest.raises(ConfigError, match="overlap_tokens"):
        load_config(path)


def test_unknown_provider_rejected(tmp_path):
    path = _write_modified(tmp_path, lambda d: d["llm"].update(provider="foo"))
    with pytest.raises(ConfigError, match="Invalid config"):
        load_config(path)


def test_missing_section_rejected(tmp_path):
    path = _write_modified(tmp_path, lambda d: d.pop("limits"))
    with pytest.raises(ConfigError, match="Invalid config"):
        load_config(path)


def test_api_key_missing_fails_fast(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        require_api_key("gemini")


def test_api_key_placeholder_rejected(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "your-key-here")
    with pytest.raises(ConfigError):
        require_api_key("gemini")


def test_api_key_present_and_non_gemini_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "abc123")
    assert require_api_key("gemini") == "abc123"
    assert require_api_key("mock") == ""
    
def test_chunk_larger_than_embedding_model_limit_rejected(tmp_path):
    path = _write_modified(tmp_path, lambda d: d["chunking"].update(chunk_tokens=300))
    with pytest.raises(ConfigError, match="embedding model"):
        load_config(path)