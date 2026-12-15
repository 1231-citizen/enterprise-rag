"""``.env`` 解析：只测解析与优先级，不碰真实密钥文件。"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import ENV_FILE_ENV, load_env_file


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_parses_basic_lines(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "\n".join(
            [
                "# 注释行",
                "",
                "OPENAI_BASE_URL=https://api.deepseek.com/v1",
                "OPENAI_MODEL=deepseek-chat",
                "export OPENAI_API_KEY=test-test-123",
                'QUOTED="a b c"',
                "SINGLE='x=y'",
                "WITH_COMMENT=value  # 行尾注释",
            ]
        ),
    )
    environ: dict[str, str] = {}

    imported = load_env_file(path, environ=environ)

    assert environ["OPENAI_BASE_URL"] == "https://api.deepseek.com/v1"
    assert environ["OPENAI_MODEL"] == "deepseek-chat"
    assert environ["OPENAI_API_KEY"] == "test-test-123"
    assert environ["QUOTED"] == "a b c"
    # 引号内的 = 不能被切断
    assert environ["SINGLE"] == "x=y"
    assert environ["WITH_COMMENT"] == "value"
    assert sorted(imported) == sorted(environ)


def test_does_not_override_existing_env(tmp_path: Path) -> None:
    path = _write(tmp_path, "OPENAI_API_KEY=from-file")
    environ = {"OPENAI_API_KEY": "from-shell"}

    imported = load_env_file(path, environ=environ)

    assert environ["OPENAI_API_KEY"] == "from-shell"
    assert imported == []


def test_override_flag_wins(tmp_path: Path) -> None:
    path = _write(tmp_path, "OPENAI_API_KEY=from-file")
    environ = {"OPENAI_API_KEY": "from-shell"}

    load_env_file(path, environ=environ, override=True)

    assert environ["OPENAI_API_KEY"] == "from-file"


def test_missing_file_is_silent(tmp_path: Path) -> None:
    assert load_env_file(tmp_path / "nope.env", environ={}) == []


def test_bad_lines_are_skipped_without_values(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "\n".join(["这不是赋值", "=no-key", "1BAD=x", "GOOD=1"]),
    )
    environ: dict[str, str] = {}

    imported = load_env_file(path, environ=environ)

    assert environ == {"GOOD": "1"}
    assert imported == ["GOOD"]


def test_env_file_env_var_selects_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom.env"
    custom.write_text("FROM_CUSTOM=1", encoding="utf-8")
    monkeypatch.setenv(ENV_FILE_ENV, str(custom))
    environ: dict[str, str] = {}

    loaded = load_env_file(environ=environ)

    assert loaded == ["FROM_CUSTOM"]
    assert environ["FROM_CUSTOM"] == "1"
