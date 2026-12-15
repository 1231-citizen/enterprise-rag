"""索引目录布局测试：发布、指针切换、悬空指针、清理。"""

from __future__ import annotations

import os

import pytest

from rag.exceptions import IndexCorruptError
from rag.index import (
    active_dir,
    list_versions,
    make_staging_dir,
    prune_versions,
    publish,
    read_current,
    versions_root,
    write_current,
)


def build_version(root, name: str, *, mtime: float | None = None):
    staged = make_staging_dir(root, name)
    (staged / "index.faiss").write_bytes(b"fake-index")
    target = publish(root, staged, name)
    if mtime is not None:
        os.utime(target, (mtime, mtime))
    return target


def test_publish_creates_version_and_pointer(tmp_path):
    root = tmp_path / "index"

    target = build_version(root, "v1")

    assert target.is_dir()
    assert read_current(root) == "v1"
    assert active_dir(root) == target


def test_publish_switches_pointer_and_keeps_old_version(tmp_path):
    root = tmp_path / "index"
    first = build_version(root, "v1")
    second = build_version(root, "v2")

    assert active_dir(root) == second
    assert first.is_dir(), "旧版本必须保留，否则无法回滚"

    write_current(root, "v1")
    assert active_dir(root) == first


def test_missing_pointer_raises(tmp_path):
    with pytest.raises(IndexCorruptError):
        active_dir(tmp_path / "empty")


def test_dangling_pointer_raises(tmp_path):
    root = tmp_path / "index"
    root.mkdir()
    write_current(root, "ghost")

    with pytest.raises(IndexCorruptError) as excinfo:
        active_dir(root)

    assert "ghost" in str(excinfo.value)


def test_list_versions_ignores_staging_dirs(tmp_path):
    root = tmp_path / "index"
    build_version(root, "v1")
    make_staging_dir(root, "half-built")

    assert list_versions(root) == ["v1"]


def test_prune_keeps_latest_and_active(tmp_path):
    root = tmp_path / "index"
    for index, name in enumerate(["v1", "v2", "v3", "v4"]):
        build_version(root, name, mtime=1000 + index)
    write_current(root, "v1")  # 故意把指针指向最旧的版本

    removed = prune_versions(root, keep_last=2)

    assert removed == ["v2"]
    assert set(list_versions(root)) == {"v1", "v3", "v4"}
    assert active_dir(root) == versions_root(root) / "v1"


def test_prune_noop_when_few_versions(tmp_path):
    root = tmp_path / "index"
    build_version(root, "v1")

    assert prune_versions(root, keep_last=2) == []
