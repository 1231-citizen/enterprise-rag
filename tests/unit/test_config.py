"""配置层测试：分层合并、环境变量覆盖、校验失败要"响亮"。"""

from __future__ import annotations

import pytest

from rag.config import (
    ConfigError,
    apply_env_overrides,
    deep_merge,
    load_config,
)


def test_default_config_loads(monkeypatch):
    monkeypatch.delenv("RAG_CONFIG", raising=False)
    config = load_config(environ={})

    assert config.chunking.strategy == "recursive"
    assert config.chunking.size == 512
    assert config.chunking.overlap < config.chunking.size
    assert config.retrieval.final_top_k <= config.retrieval.dense_top_n
    assert config.paths.index_root.is_absolute()


def test_deep_merge_is_recursive_and_non_destructive():
    base = {"a": {"x": 1, "y": 2}, "b": [1, 2]}
    override = {"a": {"y": 20, "z": 30}}
    merged = deep_merge(base, override)

    assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "b": [1, 2]}
    # 原字典不能被就地修改：实验配置会反复复用基准配置
    assert base["a"]["y"] == 2
    assert "z" not in base["a"]


def test_env_override_nested_key():
    config = load_config(
        environ={"RAG_CHUNKING__SIZE": "1024", "RAG_CHUNKING__OVERLAP": "128"}
    )
    assert config.chunking.size == 1024
    assert config.chunking.overlap == 128


def test_env_override_bool_and_float():
    config = load_config(
        environ={"RAG_RETRIEVAL__RERANK": "false", "RAG_GENERATION__TEMPERATURE": "0.7"}
    )
    assert config.retrieval.rerank is False
    assert config.generation.temperature == pytest.approx(0.7)


def test_env_override_ignores_single_segment_vars():
    data = apply_env_overrides({"app": {"log_level": "INFO"}}, {"RAG_CONFIG": "x.yaml"})
    assert data == {"app": {"log_level": "INFO"}}


def test_invalid_overlap_rejected():
    with pytest.raises(ConfigError) as excinfo:
        load_config(environ={}, overrides={"chunking": {"size": 100, "overlap": 100}})
    assert "chunking" in str(excinfo.value)


def test_unknown_field_rejected():
    """拼错的字段名必须报错，而不是静默用默认值跑完一整套实验。"""
    with pytest.raises(ConfigError) as excinfo:
        load_config(environ={}, overrides={"chunking": {"ovelap": 64}})
    assert "ovelap" in str(excinfo.value)


def test_final_top_k_must_not_exceed_recall_cap():
    """final_top_k=25 会触发自定义校验器（单路只召回 20 条，不可能返回 25 条）。"""
    with pytest.raises(ConfigError):
        load_config(environ={}, overrides={"retrieval": {"final_top_k": 25}})


def test_missing_api_key_raises_with_helpful_message(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = load_config(environ={})

    with pytest.raises(ConfigError) as excinfo:
        _ = config.generation.api_key
    assert "OPENAI_API_KEY" in str(excinfo.value)


def test_api_key_read_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-test")
    config = load_config(environ={})
    assert config.generation.api_key == "test-test"


def test_fingerprint_is_json_friendly():
    config = load_config(environ={})
    fingerprint = config.fingerprint()

    assert set(fingerprint) >= {"chunking", "embedding", "retrieval", "generation"}
    # 能直接 json.dumps 才说明可以写进实验记录
    import json

    json.dumps(fingerprint, ensure_ascii=False)
