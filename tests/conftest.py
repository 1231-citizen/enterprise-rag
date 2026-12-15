"""pytest 全局配置。

`pyproject.toml` 里已经配了 ``pythonpath = ["src"]``，这里再兜一层，
保证直接 ``python -m pytest tests/unit/test_x.py`` 也不会因为导入路径失败。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra in (PROJECT_ROOT / "src", PROJECT_ROOT, Path(__file__).resolve().parent):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from rag.logging import setup_logging  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _configure_logging() -> None:
    setup_logging("WARNING", force=True)


@pytest.fixture()
def chunking_config():
    """真实 settings.yaml 的切分配置（不读环境变量，保证测试可复现）。"""
    from rag.config import load_config

    return load_config(environ={}).chunking
