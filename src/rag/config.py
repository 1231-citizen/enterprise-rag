"""配置加载：默认 YAML ← 实验 YAML ← 环境变量 ← 显式覆盖，四层深合并。

为什么不用 pydantic-settings 直接读环境变量：
实验需要的是"**一份基准配置 + 少量字段覆盖**"，例如只改 chunk size，
其余参数必须完全不动。分层深合并天然满足这个需求，而环境变量平铺只适合
少数几个机密项。所以：配置主体在 YAML，机密只走环境变量。

字段校验用 pydantic（``extra="forbid"``）：YAML 里把 ``overlap`` 写成 ``ovelap``
会在启动时直接报错，而不是静默用默认值跑完一整套实验。
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag.exceptions import ConfigError
from rag.logging import get_logger, setup_logging

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
ENV_PREFIX = "RAG_"

#: 切换整套配置的环境变量（实验时指向 config/experiments/*.yaml）
CONFIG_PATH_ENV = "RAG_CONFIG"

#: 密钥文件的位置（默认项目根目录 ``.env``，可用 ``RAG_ENV_FILE`` 覆盖）
ENV_FILE_ENV = "RAG_ENV_FILE"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

#: 模块级标记：``.env`` 只解析一次，避免每次 load_config 都读盘
_env_file_loaded = False


class _Section(BaseModel):
    """所有配置段的基类：禁止未知字段，拼写错误立刻失败。"""

    model_config = ConfigDict(extra="forbid")


class AppSection(_Section):
    name: str = "Enterprise Knowledge Base RAG"
    version: str = "0.1.0"
    log_level: str = "INFO"


class PathsConfig(_Section):
    data_dir: str = "data"
    corpus_dir: str = "data/corpus"
    index_dir: str = "data/index"
    db_path: str = "data/index/rag.db"

    @staticmethod
    def _absolute(raw: str) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def data_root(self) -> Path:
        return self._absolute(self.data_dir)

    @property
    def corpus_root(self) -> Path:
        return self._absolute(self.corpus_dir)

    @property
    def index_root(self) -> Path:
        return self._absolute(self.index_dir)

    @property
    def db_file(self) -> Path:
        return self._absolute(self.db_path)

    def ensure_dirs(self) -> None:
        for path in (self.data_root, self.corpus_root, self.index_root, self.db_file.parent):
            path.mkdir(parents=True, exist_ok=True)


class ChunkingConfig(_Section):
    strategy: Literal["fixed", "recursive", "sliding"] = "recursive"
    size: int = Field(default=512, ge=50, le=8000)
    overlap: int = Field(default=64, ge=0, le=7999)
    min_chunk_chars: int = Field(default=20, ge=0, le=200)
    separators: list[str] = Field(
        default_factory=lambda: ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )

    @model_validator(mode="after")
    def _validate_window(self) -> ChunkingConfig:
        if self.overlap >= self.size:
            raise ValueError(f"overlap({self.overlap}) 必须小于 size({self.size})")
        if not self.separators:
            raise ValueError("separators 不能为空（recursive 需要至少一个分隔符）")
        if self.overlap > self.size // 2:
            # 不是错误，但会显著放大索引体积，值得提醒
            logger.warning(
                "chunk overlap=%s 超过 size 的一半（%s），索引体积与重复度会明显上升",
                self.overlap,
                self.size,
            )
        if self.strategy == "sliding" and self.overlap == 0:
            logger.warning("sliding 策略在 overlap=0 时等价于按句装箱，请确认这是预期行为")
        return self


class EmbeddingConfig(_Section):
    provider: str = "bge"
    model: str = "BAAI/bge-small-zh-v1.5"
    dim: int = Field(default=512, ge=1)
    normalize: bool = True
    batch_size: int = Field(default=32, ge=1, le=512)
    device: str = "cpu"
    query_prefix: str = ""
    cache_dir: str = "models"
    #: 模型最大输入长度（token 数，不是字符数）。BGE 系列原生上限 512。
    max_seq_length: int = Field(default=512, ge=8, le=8192)
    #: HuggingFace revision，用于固定模型版本，写进索引元数据保证可复现
    revision: str = "main"
    #: True 时只用本地缓存，不发起网络请求（离线 / CI 环境）
    local_files_only: bool = False

    #: 是否启用 embedding 缓存。默认关闭：缓存应该在装配层显式打开，
    #: 避免改了预处理后静默命中旧向量。
    cache_enabled: bool = False
    #: memory（进程内 LRU）或 sqlite（持久化，适合跨实验复用）
    cache_backend: Literal["memory", "sqlite"] = "sqlite"
    cache_path: str = "data/cache/embeddings.db"
    cache_max_entries: int = Field(default=50000, ge=100)

    @property
    def resolved_revision(self) -> str | None:
        """空字符串要变成 None，否则 HuggingFace 会去找一个空名字的 revision。"""
        return self.revision.strip() or None


class RetrievalConfig(_Section):
    dense_top_n: int = Field(default=20, ge=1, le=500)
    sparse_top_n: int = Field(default=20, ge=1, le=500)
    #: BM25 分词器：char_bigram（零依赖）或 jieba（需安装）
    tokenizer: Literal["char_bigram", "jieba"] = "char_bigram"
    sparse_k1: float = Field(default=1.5, ge=0.0, le=10.0)
    sparse_b: float = Field(default=0.75, ge=0.0, le=1.0)
    score_threshold: float = Field(default=0.35, ge=-1.0, le=1.0)
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(default=60, ge=1)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rerank: bool = True
    rerank_provider: Literal["bge", "fake"] = "bge"
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_batch_size: int = Field(default=16, ge=1, le=256)
    rerank_max_length: int = Field(default=512, ge=32, le=8192)
    #: sigmoid 把 logit 映到 (0,1)，阈值才有意义；logit 保留原始分数便于调试
    rerank_score_type: Literal["sigmoid", "logit"] = "sigmoid"
    rerank_top_n: int = Field(default=20, ge=1, le=200)
    final_top_k: int = Field(default=5, ge=1, le=50)
    evidence_gate: float = Field(default=0.2, ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def _validate_pipeline(self) -> RetrievalConfig:
        if self.final_top_k > max(self.dense_top_n, self.sparse_top_n):
            raise ValueError(
                f"final_top_k({self.final_top_k}) 不能大于单路召回上限"
                f"（dense={self.dense_top_n}, sparse={self.sparse_top_n}）"
            )
        return self


class GenerationConfig(_Section):
    base_url: str = ""
    model: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=800, ge=1, le=8192)
    max_context_tokens: int = Field(default=3000, ge=200, le=32000)
    max_history_turns: int = Field(default=4, ge=0, le=50)
    timeout_s: int = Field(default=60, ge=1, le=600)
    max_retries: int = Field(default=2, ge=0, le=10)
    stream: bool = True

    @property
    def api_key(self) -> str:
        """只在真正调用 LLM 时才要求 Key —— 解析、切分、检索都不需要它。"""
        value = os.environ.get(self.api_key_env, "").strip()
        if not value:
            raise ConfigError(
                f"缺少环境变量 {self.api_key_env}。请复制 .env.example 为 .env 并填入，"
                f"或用 `export {self.api_key_env}=...` 设置。"
            )
        return value

    @property
    def resolved_base_url(self) -> str:
        return (self.base_url or os.environ.get("OPENAI_BASE_URL", "")).strip()

    @property
    def resolved_model(self) -> str:
        return (self.model or os.environ.get("OPENAI_MODEL", "")).strip()


class ConversationConfig(_Section):
    rewrite_enabled: bool = True
    rewrite_model: str = ""
    max_rewrite_chars: int = Field(default=200, ge=10, le=2000)


class AppConfig(_Section):
    app: AppSection = Field(default_factory=AppSection)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    conversation: ConversationConfig = Field(default_factory=ConversationConfig)

    #: 实际加载的配置文件路径，写进日志和实验结果，保证可复现
    source_path: str = ""

    def fingerprint(self) -> dict[str, Any]:
        """影响检索结果的配置摘要，用于实验记录去重。"""
        return {
            "chunking": self.chunking.model_dump(exclude_none=True),
            "embedding": {
                "model": self.embedding.model,
                "dim": self.embedding.dim,
                "normalize": self.embedding.normalize,
            },
            "retrieval": self.retrieval.model_dump(exclude_none=True),
            "generation": {
                "model": self.generation.resolved_model or "(unset)",
                "temperature": self.generation.temperature,
            },
        }


# --------------------------------------------------------------------------- #
# 合并与加载
# --------------------------------------------------------------------------- #
def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """递归合并，``override`` 优先；dict 递归、其他类型整体替换。"""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parse_env_value(raw: str) -> Any:
    """把环境变量字符串还原成标量。

    刻意不用 ``yaml.safe_load``：YAML 1.1 会把 ``0042`` 当八进制解析，
    这种坑出现在配置里极难排查。
    """
    text = raw.strip()
    lowered = text.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none", ""}:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _strip_inline_comment(value: str) -> str:
    """去掉未加引号时的行尾注释（``test-xxx  # 注释``）。"""
    marker = value.find(" #")
    return value if marker < 0 else value[:marker]


def _parse_env_line(line: str) -> tuple[str, str] | None:
    """解析一行 ``KEY=VALUE``，不合法时返回 None。

    支持的写法：``KEY=VALUE``、``export KEY=VALUE``、
    ``KEY="VALUE"``、``KEY='VALUE'``、``# 注释``（整行跳过）。
    """
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    if text.startswith("export "):
        text = text[len("export ") :].lstrip()
    key, sep, raw = text.partition("=")
    if not sep:
        return None
    key = key.strip()
    if not key or not key.replace("_", "").isalnum() or key[0].isdigit():
        return None
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    else:
        value = _strip_inline_comment(value).strip()
    return key, value


def load_env_file(
    path: str | Path | None = None,
    *,
    environ: MutableMapping[str, str] | None = None,
    override: bool = False,
) -> list[str]:
    """把 ``.env`` 读进 ``environ``，返回真正写入的键名列表。

    三条刻意的规则：

    1. **默认不覆盖**已有环境变量——CI/容器里显式导出的值优先，``.env`` 只是兜底；
    2. 文件不存在时静默返回空列表（不配 Key 也要能用检索）；
    3. 一行坏掉只警告这一行，不让整个进程起不来——密钥文件是"人填的"，
       报错信息里也**绝不回显 value**。
    """
    target = os.environ if environ is None else environ
    if path is None:
        raw_path = target.get(ENV_FILE_ENV) or os.environ.get(ENV_FILE_ENV) or ""
        file_path = Path(raw_path) if raw_path else DEFAULT_ENV_FILE
    else:
        file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path
    if not file_path.exists():
        return []

    imported: list[str] = []
    try:
        content = file_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("读取密钥文件失败（%s）：%s", file_path.name, exc)
        return []

    for lineno, line in enumerate(content.splitlines(), start=1):
        parsed = _parse_env_line(line)
        if parsed is None:
            if line.strip() and not line.strip().startswith("#"):
                logger.warning("%s 第 %s 行不是合法的 KEY=VALUE，已跳过", file_path.name, lineno)
            continue
        key, value = parsed
        if not override and key in target:
            continue
        target[key] = value
        imported.append(key)
    return imported


def _ensure_env_file_loaded() -> None:
    """整个进程只解析一次 ``.env``（幂等，可重复调用）。"""
    global _env_file_loaded
    if _env_file_loaded:
        return
    _env_file_loaded = True
    imported = load_env_file()
    if imported:
        logger.debug("已从 %s 载入 %s 个环境变量", DEFAULT_ENV_FILE.name, len(imported))


def apply_env_overrides(
    data: dict[str, Any], environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """把 ``RAG_CHUNKING__SIZE=1024`` 这类变量写进嵌套配置。

    规则：前缀 ``RAG_``，双下划线 ``__`` 表示层级，全部小写。
    单段变量（如 ``RAG_CONFIG``）不参与覆盖。
    """
    environ = os.environ if environ is None else environ
    result = copy.deepcopy(data)
    for key, raw in environ.items():
        if not key.startswith(ENV_PREFIX) or key == CONFIG_PATH_ENV:
            continue
        path = key[len(ENV_PREFIX) :].lower().split("__")
        if len(path) < 2 or not all(path):
            continue
        node = result
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"环境变量 {key} 与已有配置结构冲突")
        node[path[-1]] = _parse_env_value(raw)
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML 解析失败：{path}：{exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"配置文件顶层必须是映射：{path}")
    return loaded


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors()[:6]:
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        lines.append(f"  - {location}: {error['msg']}")
    return "\n".join(lines)


def load_config(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """加载并校验配置。

    :param path: 实验配置文件，深合并到默认配置之上；None 表示只用默认配置
    :param overrides: 代码侧覆盖（主要给测试和实验 runner 用），优先级最高
    :param environ: 环境变量源，默认 ``os.environ``（测试可注入）
    """
    if environ is None:
        # 只有在使用进程环境时才读 .env：注入 environ 的测试保持完全隔离
        _ensure_env_file_loaded()
    data = _read_yaml(DEFAULT_CONFIG_PATH)
    source = str(DEFAULT_CONFIG_PATH)

    if path is not None:
        experiment_path = Path(path)
        if not experiment_path.is_absolute():
            experiment_path = PROJECT_ROOT / experiment_path
        if not experiment_path.exists():
            raise ConfigError(f"配置文件不存在：{experiment_path}")
        data = deep_merge(data, _read_yaml(experiment_path))
        source = str(experiment_path)

    data = apply_env_overrides(data, environ)
    if overrides:
        data = deep_merge(data, overrides)

    try:
        config = AppConfig.model_validate(data)
    except ValidationError as exc:
        detail = _format_validation_error(exc)
        raise ConfigError(f"配置校验失败（来源 {source}）：\n{detail}") from exc

    config.source_path = source
    return config


_cached_config: AppConfig | None = None


def get_config(reload: bool = False) -> AppConfig:
    """进程级单例，供 FastAPI / CLI 复用，避免反复读盘。"""
    global _cached_config
    if _cached_config is None or reload:
        _cached_config = load_config(os.environ.get(CONFIG_PATH_ENV) or None)
    return _cached_config


def bootstrap(config_path: str | Path | None = None) -> AppConfig:
    """启动流程：加载配置 → 初始化日志 → 建目录。"""
    config = load_config(config_path or os.environ.get(CONFIG_PATH_ENV) or None)
    setup_logging(config.app.log_level)
    config.paths.ensure_dirs()
    logger.info("配置已加载：%s", config.source_path)
    return config
