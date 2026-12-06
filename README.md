# Enterprise RAG Service

[企业级多租户工单与知识库后端平台](https://github.com/starrysky123321/enterprise-support-agent-v2) 的外接独立 Python RAG 检索、索引与离线评测服务。

**技术栈**：Python 3.12 · FastAPI · PostgreSQL（pgvector + FTS）· LangGraph · BGE Embedding · Qwen / Ollama

## 核心能力

- **权限前置混合检索**：Dense（pgvector HNSW 迭代扫描 / 小集合自动精确扫描）+ BM25（PG FTS），在召回前统一下推工作区权限与产品版本元数据过滤，RRF 融合候选。
- **逐分块证据校验与结构化拒答**：基于 LangGraph 编排有界重检与引用 ID 校验，校验通过后经 SSE 逐字流式输出；证据不足时返回结构化拒答。
- **内网契约接口**：暴露 `/internal/index`、`/internal/search`、`/internal/ask`、`/internal/health` 供 Java 主平台通过 `RagGateway`（三态熔断 + 重试 + 降级补偿）与 Kafka Worker 调用。
- **评测与压测套件**：内置 `eval/`（281 题混合检索、357 题拒答对比、Java v2 阶梯并发压测脚本）与 `tests/` 自动化测试。

## 实测指标

| 维度 | 场景 | 结果 |
| --- | --- | --- |
| **混合检索** | 281 题跨文档评测 | Hybrid Recall@5 **89.0%**（较单路 BM25 **+9.25 pp**） |
| **证据拒答** | 357 题拒答评测 + 48 题验证集 | 正确拒答 **20.3% → 100%**，验证集误拒 **0%**，越权 **0** |

## 配合主平台启动

将本仓库与主平台放在同级目录：

```bash
git clone https://github.com/starrysky123321/enterprise-support-agent-v2.git
git clone https://github.com/starrysky123321/enterprise-rag-service.git

cd enterprise-support-agent-v2
docker compose -f knowledge-compose.yml --profile with-rag up -d --build --wait
```

## 本地验证

```bash
uv sync
uv run pytest -q
uv run ruff check src main.py scripts eval
```
