"""索引目录布局与原子发布。

```
data/index/
  CURRENT                       # 一行文本：版本目录名
  versions/
    <version>/
      index.faiss
      id_map.json
      index_meta.json
```

为什么用"版本目录 + 指针文件"，而不是直接覆盖索引目录：

1. **原子性**：`os.replace` 一个几字节的文本文件在任何平台上都可靠；
   而覆盖一个包含三个文件的目录，中途失败就会留下"半新半旧"的索引。
2. **Windows 现实**：目录 rename 会被打开的文件句柄阻塞，指针文件不会。
3. **回滚免费**：`CURRENT` 指回旧版本即可，不需要重新构建。
4. **构建失败零影响**：新版本写在自己的临时目录里，坏掉也只是删掉临时目录。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from rag.exceptions import IndexCorruptError

CURRENT_FILENAME = "CURRENT"
VERSIONS_DIRNAME = "versions"
STAGING_PREFIX = ".tmp-"


def versions_root(root: str | Path) -> Path:
    return Path(root) / VERSIONS_DIRNAME


def read_current(root: str | Path) -> str | None:
    """读取当前活动版本名；没有则返回 None（空索引是合法状态）。"""
    path = Path(root) / CURRENT_FILENAME
    if not path.is_file():
        return None
    name = path.read_text(encoding="utf-8").strip()
    return name or None


def write_current(root: str | Path, version: str) -> None:
    """原子更新指针：先写临时文件，再 `os.replace`。"""
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    temporary = base / f".{CURRENT_FILENAME}.tmp"
    temporary.write_text(version + "\n", encoding="utf-8")
    os.replace(temporary, base / CURRENT_FILENAME)


def active_dir(root: str | Path) -> Path:
    """解析当前活动版本目录。

    指针存在但目录不存在 = 索引被手工删过 → 报错而不是悄悄返回空结果，
    否则检索会"永远没有结果"，排查方向完全错。
    """
    version = read_current(root)
    if version is None:
        raise IndexCorruptError(
            f"没有活动索引：{Path(root) / CURRENT_FILENAME} 不存在，请先运行 build_index.py"
        )
    target = versions_root(root) / version
    if not target.is_dir():
        raise IndexCorruptError(f"CURRENT 指向的版本目录不存在：{target}")
    return target


def make_staging_dir(root: str | Path, token: str) -> Path:
    """创建一个临时构建目录（构建完成后 rename 成正式版本）。"""
    directory = versions_root(root) / f"{STAGING_PREFIX}{token}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def publish(root: str | Path, staged: str | Path, version: str) -> Path:
    """把临时目录转正，并把 CURRENT 指向它。

    同名版本已存在时先移除：这只会发生在"同一版本号重建"（时间戳撞车或强制重建），
    内容本来就应当被替换。
    """
    base = Path(root)
    versions_root(base).mkdir(parents=True, exist_ok=True)
    target = versions_root(base) / version

    if target.exists():
        shutil.rmtree(target)
    Path(staged).rename(target)

    write_current(base, version)
    return target


def list_versions(root: str | Path) -> list[str]:
    """列出正式版本目录（忽略 `.tmp-` 临时目录）。"""
    directory = versions_root(root)
    if not directory.is_dir():
        return []
    return sorted(
        item.name
        for item in directory.iterdir()
        if item.is_dir() and not item.name.startswith(STAGING_PREFIX)
    )


def prune_versions(root: str | Path, *, keep_last: int = 2) -> list[str]:
    """只保留最新 ``keep_last`` 个版本与当前活动版本，返回被删除的版本名。

    按目录 mtime 排序：版本名带时间戳时与名称排序等价，
    但 mtime 对"手工复制的目录"也成立。
    """
    current = read_current(root)
    versions = list_versions(root)
    if len(versions) <= keep_last:
        return []

    ordered = sorted(
        versions,
        key=lambda name: (versions_root(root) / name).stat().st_mtime,
        reverse=True,
    )
    keep = set(ordered[:keep_last])
    if current:
        keep.add(current)

    removed: list[str] = []
    for name in ordered:
        if name in keep:
            continue
        shutil.rmtree(versions_root(root) / name, ignore_errors=True)
        removed.append(name)
    return removed
