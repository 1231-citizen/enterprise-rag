"""分词器测试。

BM25 的召回质量一半由分词决定，所以这里把"切出来到底是哪些 token"
逐条钉死——分词规则一旦改动，检索效果的差异才有据可查。
"""

from __future__ import annotations

import importlib.util

import pytest

from rag.exceptions import ConfigError
from rag.retrieval.tokenizer import (
    CharBigramTokenizer,
    JiebaTokenizer,
    create_tokenizer,
)

JIEBA_AVAILABLE = importlib.util.find_spec("jieba") is not None


@pytest.fixture()
def tokenizer() -> CharBigramTokenizer:
    return CharBigramTokenizer()


def test_chinese_bigrams(tokenizer):
    assert tokenizer.tokenize("年假天数") == ["年假", "假天", "天数"]


def test_punctuation_breaks_bigram_runs(tokenizer):
    """标点必须断开 bigram，否则会生成"假年"这种跨句噪声。"""
    assert tokenizer.tokenize("年假。天数") == ["年假", "天数"]


def test_single_character_run_is_kept(tokenizer):
    assert tokenizer.tokenize("好") == ["好"]


def test_ascii_words_stay_whole_and_lowercase(tokenizer):
    assert tokenizer.tokenize("BGE 模型 RAG2024") == ["bge", "模型", "rag2024"]


def test_fullwidth_is_normalized(tokenizer):
    assert tokenizer.tokenize("ＡＢＣ") == ["abc"]


def test_whitespace_and_empty(tokenizer):
    assert tokenizer.tokenize("") == []
    assert tokenizer.tokenize("   \n\t ") == []


def test_mixed_text(tokenizer):
    tokens = tokenizer.tokenize("试用期6个月，最长不超过12个月。")

    assert "试用" in tokens
    assert "6" in tokens
    assert "12" in tokens
    assert all(token.strip() for token in tokens)


def test_factory_default_and_aliases():
    assert isinstance(create_tokenizer("char_bigram"), CharBigramTokenizer)
    assert isinstance(create_tokenizer("bigram"), CharBigramTokenizer)
    assert create_tokenizer("CHAR_BIGRAM").name == "char_bigram"


def test_factory_rejects_unknown_name():
    with pytest.raises(ConfigError) as excinfo:
        create_tokenizer("bpe")

    assert "bpe" in str(excinfo.value)


@pytest.mark.skipif(JIEBA_AVAILABLE, reason="jieba 已安装时这条用例不适用")
def test_jieba_missing_raises_helpful_error():
    with pytest.raises(ConfigError) as excinfo:
        create_tokenizer("jieba")

    assert "pip install jieba" in str(excinfo.value)


@pytest.mark.skipif(not JIEBA_AVAILABLE, reason="需要 jieba")
def test_jieba_tokenizes_words():
    tokenizer = JiebaTokenizer()

    tokens = tokenizer.tokenize("试用期最长不得超过六个月。")

    assert "试用期" in tokens
    assert "六个月" in tokens
    assert "。" not in tokens
