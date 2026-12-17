# 加权检索和拒答回放

服务默认保留原嵌入模型、切片方式、等权融合和拒答逻辑。下面是可选的本地配置。启动时使用含 torch、transformers、tokenizers 的环境，Qwen3 需要支持其模型结构的 Transformers 版本及本地 safetensors 权重。文档库切换模型或分块时要使用隔离的新索引、重新导入文档，避免混用新旧模型、关键词库和向量库。PostgreSQL 部署请在独立测试库完成回归。

```dotenv
EMBEDDING_PROVIDER=qwen_local
EMBEDDING_MODEL=/path/to/Qwen3-Embedding-0.6B
RAG_TOKENIZER_FILE=/path/to/bge-small-en-v1.5/tokenizer.json
DEFAULT_CHUNKING_STRATEGY=token_window
RAG_CHUNK_SIZE=256
RAG_CHUNK_OVERLAP=48
DENSE_FETCH_K=100
BM25_FETCH_K=100
HYBRID_CANDIDATE_K=100
RRF_KEYWORD_WEIGHT=0.4
RRF_K=10
SECTION_SELECTION_ENABLED=true
RERANKER_ENABLED=false
KNOWLEDGE_INDEX_DIR=/path/to/new/local/index
```

切片边界沿用评测时的 BGE-small tokenizer，Qwen3 负责向量化，查询带检索指令。服务保留原始引用，不额外读取父文档全文。按最多五篇文档保留锚点，再从已召回、通过权限与版本过滤的同文档片段中补充原因或解决步骤。每片段最多 2000 字符，正文与分隔符合计最多 10000 字符。标题匹配为启发式。线上 PostgreSQL ts_rank_cd 与本地 SQLite FTS5 BM25 的分数和行为存在差异。

## 本地复跑

从 Python 仓库根目录执行，下方参数依次为既有融合实验输出目录、TechQA 原始数据、结果目录。不要将原始文档、模型和缓存提交到版本控制。

```bash
python -m eval.public_rag.answerability "$FUSION" "$TECHQA/train.json" "$OUT"
python -m eval.public_rag.service_replay "$FUSION" "$TECHQA" "$OUT"
```

answerability 先对开发集规范化去重，使用 179 条样本拟合带 L2 正则的平衡逻辑回归，只读前八项候选的余弦相似度、分数差距、两路重合程度及结果多样性。标签是题目是否可答，仅为证据充分性的近似。服务要求归一化嵌入和 1/(1+平方欧氏距离) 分数。实验性 ANSWERABILITY_GATE_FILE 可指向输出 gate.json，仅在独立业务校准和验证后才建议启用。本次两种阈值的权衡均未达到上线条件。service_replay 只重放首轮切片选择与本地抽取，省略查询改写、生成和后续验证。没有把知识库无答案标签当作应追问标签。
