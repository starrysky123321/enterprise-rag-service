# 工单检索与问答服务

这是[企业技术支持与智能故障诊断系统](https://github.com/starrysky123321/enterprise-support-agent-v2)的 Python 服务。工单流转由 Java 处理。这里负责把文档和已确认的工单建成索引，回答问题时返回引用，方便工程师核对原文。

举个例子，用户只说“升级后连不上了”，直接用这句话搜，很容易拿到其他产品的排障步骤。主平台补齐产品和版本后，会把这些条件和当前用户可读的文档范围一起传给检索服务。检索结果不足时，服务可以改写问题再查一次。

## 服务入口

- [FastAPI 接口](src/api/knowledge_index.py) 接收主平台的索引、检索和问答请求。
- [检索流程](src/rag/pipeline/services.py) 合并全文与向量检索结果，按配置进行精排。
- [LangGraph 问答流程](src/agents/langgraph_rag.py) 判断证据是否充分，决定重检、回答或拒答。
- [经验索引](src/infrastructure/experience_index.py) 处理工单方案的更新与撤销。

主平台通过 `index.Dockerfile` 启动 `src.api.knowledge_index:app`，使用 PostgreSQL 与 pgvector。仓库内的 `main.py` 和 `docker-compose.yml` 提供独立文档 API，使用单独的配置和数据存储。独立 API 的合成数据评测与下方的 TechQA 实验分开运行。

## 本地运行

要在工作台里体验问答，按[主平台快速启动指南](https://github.com/starrysky123321/enterprise-support-agent-v2#快速开始)启用 `with-rag`。默认配置使用本地哈希向量，精排关闭。下面的离线实验单独使用 Qwen3 Embedding 和 BGE Reranker。

只运行服务测试需要 Python 3.12 和 uv。在新克隆的仓库里执行以下命令。

```bash
cp -n .env.example .env
uv sync --frozen --dev
uv run pytest -q
```

使用仓库里的 uv 锁文件安装依赖。关于 Chroma 的 JSON 兼容处理和 `uv pip check` 提示，见[依赖说明](SECURITY.md#embedded-chroma-and-json-compatibility)。

## 历史工单对问答有什么帮助？

在 TechQA 上，我比较了三种检索方式。下表把可答题和不可答题分开统计，最后一列越低越好。

| 实验组 | Recall@5 | 严格正确率 | 含部分正确 | 不可答题作答率 ↓ |
| --- | ---: | ---: | ---: | ---: |
| A · BM25 | 57.99% | 37.04% | 59.88% | 55.83% |
| B · 加权 RRF + BGE 精排 | 70.90% | 43.62% | 70.37% | 64.58% |
| C · B 加入模拟历史工单 | 沿用 B 的文档候选 | 49.18% | 74.69% | 66.25% |

加入模拟工单后，486 道可答题里多了 21 道至少部分正确的回答。代价是另外 240 道不可答题里，模型又多回答了 4 道。对于重复故障，旧工单很有用。对于新问题，还需要判断旧方案是否适用。

[评测说明](eval/techqa/README.md)记录了样本划分、答案重叠和判分方法。用下面的命令可以从逐题记录重新算出表里的数字，只需要 Python 3.10 及以上版本。

```bash
python3 eval/techqa/verify.py
```
