# 数据说明

## 数据表结构

`documents` 表保存原始文档级数据。

- `document_id`：文档主键。优先使用采集器传入的 ID；没有时由 `url + title + body[:200]` 生成稳定哈希。
- `title`：文章、政策页面或价格记录标题。
- `url`：来源页面 URL。当前会原样保存采集到的 URL；价格 CSV 导入时可以为空。
- `source`：数据来源，例如 `mining.com`、`spglobal-metals`、`au-disr-critical-minerals`、`china-rare-earth-group`、`price-csv`。
- `published_at`：发布时间，统一使用 ISO-8601 格式。
- `body`：清洗后的正文文本。
- `metadata_json`：来源相关的结构化扩展字段，例如 `feed_url`、`seed_url`、`document_type`、`fetch_error`、价格字段等。

`chunks` 表保存检索用文本块。

- `chunk_id`：chunk 主键，由 `document_id + chunk_index + chunk_text` 生成稳定哈希。
- `document_id`：所属文档 ID。
- `chunk_index`：chunk 在文档中的顺序。
- `title`、`url`、`source`、`published_at`：冗余保存，方便 `/query` 直接返回引用信息。
- `text`：chunk 文本。
- `vector_json`：检索向量。配置 `DASHSCOPE_API_KEY` 时由 DashScope `text-embedding-v4` 生成；没有 key 时退回本地 hash embedding，主要用于离线开发验证。

## 采集字段

新闻和政策页面统一抽取以下字段：

- `title`：优先取 `h1`，其次取 HTML `<title>`。
- `published_at`：优先取 `<time datetime="">`，其次取 `article:published_time`、`date`、`pubdate`、`publishdate` 等 meta 字段。
- `body`：优先从 `article`、`main`、`[role=main]`、`.article-content`、`.entry-content`、`.content` 中抽取；如果页面结构不完整，则退回到 `body`。
- `metadata`：保存采集上下文和异常信息，例如 RSS 地址、seed URL、文档类型、请求错误。

价格数据不绕登录墙。当前代码提供合规 CSV 导入入口，转换为同样的 JSONL 文档格式后入库；如果后续接授权 API，应复用同一套 JSONL schema。

## 主键与去重策略

文档级去重：

- 当前优先使用原始 URL 作为唯一标识。
- 如果 URL 缺失或不稳定，则使用 `url + title + body[:200]` 生成 SHA-256 哈希。
- 同一次爬取内按原始 URL 去重，避免 RSS 和页面发现重复写入。

后续可增强为近重复去重：

- URL canonicalization，去掉无意义 query 参数。
- 标题归一化哈希。
- 正文 simhash/minhash，用于识别转载、聚合和 syndication 重复。
- 多来源重复时设置 source priority，例如官方政策页面优先于新闻转载。

## 登录墙与接口频控

项目不绕过登录墙、不破解验证码、不使用账号池规避限制。

当前处理策略：

- 公开页面：正常采集。
- 授权账号页面：允许通过 `--session-cookies` 传入合法登录态。
- 登录墙或无权限页面：记录为 `login_required` 或 `restricted`，后续默认跳过。
- 接口频控：按域名限速，遇到 `429` 优先读取 `Retry-After`，否则指数退避。
- 请求缓存：HTML/RSS 写入 `data/http_cache`，减少重复请求。
- 断点续爬：URL 状态写入 `data/crawl_state.sqlite3`，保存状态码、重试次数、错误、ETag、Last-Modified 和缓存路径。

## 检索策略

`/query` 使用多路召回后再重排序：

- `lexical`：词法召回，适合矿种、公司名、政策名、日期等精确匹配。
- `dense`：向量召回。配置 key 时使用 DashScope `text-embedding-v4`；没有 key 时使用本地 hash embedding。
- `recency`：时间新鲜度召回，适合新闻和政策变化问题。
- `RRF`：Reciprocal Rank Fusion，将多路召回结果按排名融合。
- `qwen3-rerank`：配置 `DASHSCOPE_API_KEY` 后，使用 Qwen reranker 对候选 chunk 精排。

最终 `/query` 返回答案、引用 contexts、每条 context 的最终排序分数和各路召回分数。未启用 Qwen reranker 时，最终分数是 RRF 融合分数；启用 Qwen reranker 后，最终分数会被替换为 reranker 的相关性分数，同时 `route_scores` 中保留原始召回分数和 `qwen_rerank` 分数。

## 问答与会话

后端 `/query` 已改为 LangChain 编排：

- 使用 Qwen chat 模型做意图识别，意图包括 `policy`、`news`、`price`、`source_check`、`general`。
- 使用最近 5 轮会话记忆辅助回答，按 `session_id` 隔离。
- 使用 rerank 后的 contexts 作为回答依据，要求模型只基于上下文回答。
- 如果 LLM 调用失败，会退回到模板化引用摘要，避免接口整体失败。

## 覆盖量验收

是否满足“近 30 天三类源各至少 200 条，合计至少 600 条”，以 `pipeline.source_audit` 的输出为准：

```powershell
python -m pipeline.source_audit --db data/rag.sqlite3 --days 30 --min-count 200 --min-total 600 --fail-under-target
```

统计按题目三类源分组：

- `news`：`mining.com`、`spglobal-metals`
- `policy`：`china-rare-earth-group`、`au-disr-critical-minerals`、`DISR`
- `price`：`LME`、`SHFE`、`MYSTEEL`、`price-csv`

当前项目不会假定数据已达标；必须完成全量爬取或接入授权数据源后，用该脚本验收。不达标时命令会以非零退出码失败。
