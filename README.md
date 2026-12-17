# 企业技术支持与智能故障诊断系统 · RAG 服务

[Java 工单主平台](https://github.com/starrysky123321/enterprise-support-agent-v2) 的外接独立 Python RAG 检索、索引与离线评测服务。

**技术栈**：Python 3.12 · FastAPI · PostgreSQL（pgvector + FTS）· LangGraph · Qwen3 / BGE Embedding · Qwen / Ollama

## 核心能力

- **权限前置混合检索**：Dense（pgvector HNSW 迭代扫描 / 小集合自动精确扫描）+ PostgreSQL 全文检索，在召回前统一下推工作区权限与产品版本元数据过滤，RRF 融合候选。
- **逐分块证据校验与结构化拒答**：基于 LangGraph 编排有界重检与引用 ID 校验，校验通过后经 SSE 逐字流式输出；证据不足时返回结构化拒答。
- **内网契约接口**：暴露 `/internal/index`、`/internal/search`、`/internal/ask`、`/internal/health` 供 Java 主平台通过 `RagGateway`（三态熔断 + 重试 + 降级补偿）与 Kafka Worker 调用。
- **评测与压测套件**：内置 `eval/`（281 题混合检索、357 题拒答对比、Java v2 阶梯并发压测脚本）与 `tests/` 自动化测试。

## TechQA 离线评测

| 实验组 | Recall@5 | 严格正确率 | 含部分正确 | 不可答题作答率 ↓ |
| --- | ---: | ---: | ---: | ---: |
| A · BM25 | 57.99% | 37.04% | 59.88% | 55.83% |
| B · 加权 RRF + BGE 精排 | 70.90% | 43.62% | 70.37% | 64.58% |
| C · B 加入模拟历史工单 | 沿用 B 的文档候选 | 49.18% | 74.69% | 66.25% |

经验复用改善了可答题表现，同时增加了证据不足时继续作答的风险。[查看样本范围与逐题记录](eval/techqa/README.md)。

在仓库根目录使用 Python 3.10 及以上版本核算上述结果，无需模型、数据库或 API 密钥。

```bash
python3 eval/techqa/verify.py
```

## 其他独立评测

| 维度 | 场景 | 结果 |
| --- | --- | --- |
| **混合检索** | 281 题跨文档评测 | Hybrid Recall@5 **89.0%**（较单路 BM25 **+9.25 pp**） |
| **证据拒答** | 357 题拒答评测 + 48 题验证集 | 正确拒答 **20.3% → 100%**，验证集误拒 **0%**，越权 **0** |

## 配合主平台启动

在[主平台快速启动指南](https://github.com/starrysky123321/enterprise-support-agent-v2#快速启动)中生成数据库和内部调用凭据，再启用 `with-rag`。Compose 默认从主仓库的同级目录 `enterprise-rag-service/` 构建本服务，其他位置可指定 `RAG_SERVICE_DIR`。

## 本地验证

```bash
uv sync
uv run pytest -q
uv run ruff check src main.py scripts eval
```
