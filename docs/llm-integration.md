# 真实 LLM 接入验证（DeepSeek，2026-12-13）

> 目的：把 README「生成链路未真实联调」这条自述补上证据。
> 原则：只记录**实际跑出来**的请求与返回；没跑的不写。

---

## 1. 环境

| 项 | 值 |
| --- | --- |
| 时间 | 2026-12-13 18:21–18:24（Asia/Shanghai） |
| 服务 | DeepSeek OpenAI 兼容接口 `https://api.deepseek.com/v1` |
| 请求模型 | `deepseek-chat` |
| 服务端返回模型 | `deepseek-flash`（响应体的 `model` 字段，说明请求名被服务端改写） |
| Embedding / 重排 | `BAAI/bge-small-zh-v1.5`（6467 ms 加载）/ `BAAI/bge-reranker-base`（6022 ms） |
| 索引 | `20261213T085036-f131157c`，6 条 chunk，dim=512 |
| 语料 | `sample_handbook.md` + `sample_travel_policy.txt`（**仅 2 篇，示例虚构文本**） |
| Python | 3.10.20，`openai` 2.41.1 |

密钥只通过环境变量注入（`.env` 亦可，见 §6），未写入任何仓库文件。

---

## 2. 成功路径（4 次真实调用）

| # | 问题 | 模式 | 拒答 | prompt | completion | total | 上下文估算 | 耗时 | 引用 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 试用期最长多久 | hybrid+rerank | 否 | 1307 | 58 | **1365** | 1724 | 1717 ms | `sample_handbook.md` 第 1 页 |
| 2 | 公司年会在哪个酒店举办 | hybrid+rerank | **是** | 1309 | 3 | 1312 | 1724 | 1658 ms | 无 |
| 3 | 那合同期限不满一年的呢（续会话） | hybrid+rerank | 否 | 1235 | 29 | **1264** | 1518 | 296 ms | `sample_handbook.md` 第 1 页 |
| 4 | 出差住宿标准是多少（API） | hybrid（默认） | 否 | 1334 | 56 | **1390** | 1751 | 1571 ms | `sample_travel_policy.txt` 第 1 页 |

### 2.1 第 1 次：正常问答 + 引用编号

```
答案：试用期最长不得超过六个月，适用于三年以上固定期限和无固定期限的劳动合同 [1]。
      具体分档：合同期限三个月以上不满一年的，试用期不得超过一个月；一年以上不满三年的，
      不得超过两个月 [1]。同一用人单位与同一劳动者只能约定一次试用期 [1]。
引用：[1] sample_handbook.md 第 1 页 …
用量：prompt 1307 + completion 58 = 1365 tokens
```

- `invalid_markers` 为空 → 模型给的 `[1]` 能被解析回真实 chunk，未出现"引用不存在的编号"。
- 答案里的**三档分档**在原文档里是分开写的，模型做了合并但没有跨段编造。

### 2.2 第 2 次：语料外问题 → 拒答

```
答案：未找到依据
拒答：是   引用：（无）   completion 3 tokens
```

- 走的是**第二道闸门**（LLM 判断）：证据过了 rerank 阈值（所以确实调了模型，prompt 1309），
  模型按 system prompt 输出拒绝标记 `未找到依据`，`refused=True`。
- 这说明"检索到东西" ≠ "有依据"，两道闸门的第二道在真实模型下有效。

### 2.3 第 3 次：多轮改写

```
问题：那合同期限不满一年的呢
改写：是   →  检索用问题：合同期限不满一年的，试用期最长多久？
答案：合同期限三个月以上不满一年的，试用期不得超过一个月 [1]。
      合同期限不满三个月的，参考资料未作规定，未找到依据。
```

- 改写**只用于检索**（生成时仍传原问题 + 历史），符合设计意图。
- 值得注意：模型对"未规定的部分"主动说明而不是硬编，说明拒答提示词在局部也生效。
- 第 3 次耗时 296 ms（前两次 1.6–1.7 s），说明调用延迟波动很大，不能用单次延迟做指标。

### 2.4 第 4 次：HTTP API（uvicorn）

```
GET  /health  → generation_enabled=true, vectors=6, index_version=20261213T085036-f131157c
POST /sessions → s_4e2892ccf180
POST /chat     → answer.usage.total_tokens=1390, model=deepseek-flash, citations=1
```

- `/health` 里 `generation_error=null`，说明 Key 装配成功。
- API 路径与 CLI 共用 `build_state()`，两条路径都验证过。

---

## 3. 失败路径（2 次真实调用）

| 场景 | 实际输出 | 退出码 | 判断 |
| --- | --- | --- | --- |
| Key 无效（`<replace-locally>`） | `[llm_error] LLM 请求失败：Error code: 401 - Authentication Fails…` | **2** | 401 属不可重试，未触发指数退避，直接抛 `LLMError` |
| 完全没有 Key | `[GENERATION_UNAVAILABLE] 缺少环境变量 OPENAI_API_KEY…` + 提示填 `.env` | **2** | 对应 API 的 `/chat` 503；检索接口不受影响 |

- 401 的 `request_id` 被原样带出（`18b10ef7-…`），排查时可用于找服务商对账。
- 没有 Key 时**不会**在 import/启动阶段炸，而是在装配生成能力时降级为 `generation_error`。

---

## 4. 一个观察：`context_tokens` 估算偏保守

| 请求 | `context_tokens`（估算，仅参考资料块） | 实际 `prompt_tokens`（全部消息） |
| --- | --- | --- |
| 1 | 1724 | 1307 |
| 2 | 1724 | 1309 |
| 3 | 1518 | 1235 |
| 4 | 1751 | 1334 |

`estimate_tokens()` 的规则是「CJK 1 token/字 + 其余 4 字符/token」（`src/rag/text_utils.py:27`），
而 DeepSeek 的中文分词把约 1.5 个汉字压成一个 token。结果是**估算值比实际 prompt 还高约 1.3 倍**
（注意：估算只算参考资料，实际 prompt 还包含 system prompt 与历史，说明真实偏差更大）。

影响与结论：

- 偏保守 = 不会被服务端截断，**当前 3000 token 预算下 6 条 chunk 全部装得下，没有发生截断**；
- 但代价是"预算"与"成本"不可互换：按估算做的成本核算会高估约 30%＋；
- 这不是 bug（函数注释已声明是"稳定预算口径"），但**如果要拿数字对外讲成本，应引用 `usage` 而不是 `context_tokens`**。

---

## 5. 未覆盖的部分（不要外推）

- **语料只有 2 篇文档 / 6 chunk**，上面的引用与拒答只能证明"链路通"，不能证明召回与生成质量；
- 每个场景只跑了 1–2 次，**没有做提示鲁棒性矩阵**（多语言、长上下文、对抗性提问、注入攻击）；
- 没有测并发与限流（DeepSeek 429 路径未触发过）；
- `stream: true` 配置项存在，但本项目 `OpenAICompatibleLLM.complete()` 走的是非流式 `create()`，
  流式并未接入 —— 字段是配置预留，不要当成已实现。

---

## 6. 复现

```bash
# 方式 A：写进项目根目录 .env（推荐；load_config 会自动读，不覆盖已导出的变量）
cp .env.example .env
#   OPENAI_BASE_URL=https://api.deepseek.com/v1
#   OPENAI_MODEL=deepseek-chat
#   OPENAI_API_KEY=""  # 仅在本地填写

# 方式 B：临时导出（CI 用）
export OPENAI_BASE_URL=https://api.deepseek.com/v1
export OPENAI_MODEL=deepseek-chat
export OPENAI_API_KEY=""  # 仅在本地填写

python scripts/ask.py --query "试用期最长多久" --mode hybrid+rerank
python scripts/ask.py --query "公司年会在哪个酒店举办"        # 期望 refused=True
python scripts/ask.py --session <session_id> --query "那合同期限不满一年的呢"  # 期望 rewritten=True
```

`RAG_ENV_FILE=path/to/other.env` 可指定别的密钥文件路径（实现见 `src/rag/config.py` 的
`load_env_file()`；默认路径 `PROJECT_ROOT/.env`）。

---

## 7. 本次改动

| 文件 | 改动 | 原因 |
| --- | --- | --- |
| `src/rag/config.py` | 新增 `load_env_file()` / `_parse_env_line()` / `_ensure_env_file_loaded()`；`load_config()` 在未注入 `environ` 时读一次 `.env` | README 让用户 `cp .env.example .env`，但此前**没有任何代码读它**，填了也不生效 |
| `scripts/ask.py` | 新增命令行问答入口（检索→生成→引用→落库，支持 `--session` 续聊、`--json` 落盘） | 之前只有检索 CLI，没有"提问拿答案"的可复现入口 |
| `tests/unit/test_env_file.py` | 新增 6 个用例（基本解析、不覆盖已有变量、`override`、文件缺失、坏行跳过、`RAG_ENV_FILE`） | 密钥加载属于"错了很难察觉"的逻辑，必须有测试 |
| `README.md` | 补 `.env` 自动读取说明、`ask.py` 用法；更新"生成链路"不足条目 | 与实际行为保持一致 |

测试：`pytest` **323 passed, 3 skipped**（原 317 + 新增 6）。
