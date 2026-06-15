# Mining RAG Runbook

## 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Configure

Create `.env` from `.env.example`, then set:

```powershell
$env:DASHSCOPE_API_KEY="your_dashscope_key"
```

Do not commit `.env` or API keys.

Main model settings:

- `QWEN_CHAT_MODEL=qwen-plus`: natural-language answer generation and intent recognition.
- `QWEN_EMBEDDING_MODEL=text-embedding-v4`: chunk/query embedding.
- `QWEN_RERANK_MODEL=qwen3-rerank`: final reranking.

## 3. Ingest Sample Data

```powershell
python -m pipeline.ingest_jsonl data/sample_docs.jsonl --db data/rag.sqlite3
```

When `DASHSCOPE_API_KEY` is configured, ingestion writes DashScope `text-embedding-v4` vectors. Without a key, it falls back to local hash vectors for offline testing.

Input JSONL fields:

- `title`
- `url`
- `source`
- `published_at`
- `body`
- optional `metadata`

## 4. Crawl Public Sources

```powershell
python -m pipeline.crawl_sources --days 30 --per-source-limit 80 --include-undated --output data/crawled_docs.jsonl --ingest --db data/rag.sqlite3
```

For the interview requirement, run with the hard coverage gate:

```powershell
python -m pipeline.crawl_sources --days 30 --per-source-limit 250 --output data/crawled_docs.jsonl --ingest --db data/rag.sqlite3 --require-coverage --min-count-per-category 200 --min-total-count 600
```

This command exits non-zero if `news`, `policy`, or `price` has fewer than 200 dated documents in the recent 30-day window, or if the total is below 600.

The crawler currently collects:

- MINING.com RSS plus full article pages.
- S&P Global Energy metals RSS plus full article pages.
- 中国稀土集团官网 public news/policy-like pages discovered from the homepage.
- Australia DISR Critical Minerals Strategy public HTML page.

Crawler reliability controls:

- `--min-delay-seconds 1.0`: per-domain request spacing with jitter.
- `--max-retries 3`: retry transient network errors.
- `--cache-dir data/http_cache`: local HTML/RSS cache.
- `--state-db data/crawl_state.sqlite3`: URL status, retry count, errors, ETag and Last-Modified.
- `--no-cache`: force refetch.
- `--proxy http://host:port`: optional approved enterprise proxy.
- `--session-cookies data/session_authorized.json`: optional authorized cookies. Supports Playwright `storage_state` JSON or a flat cookie dict.

For authorized login-only sources, log in manually with a browser or Playwright, export `storage_state`, then pass it through `--session-cookies`. Do not bypass CAPTCHA, paywalls, account controls, or access limits.

Audit whether each source has at least 200 dated documents in the recent 30-day window:

```powershell
python -m pipeline.source_audit --db data/rag.sqlite3 --days 30 --min-count 200 --min-total 600 --fail-under-target
```

Price sources with login/licensed access should be imported from approved CSV/API exports:

```powershell
python -m pipeline.price_sources --csv data/prices.csv --output data/price_docs.jsonl
python -m pipeline.ingest_jsonl data/price_docs.jsonl --db data/rag.sqlite3
```

## 5. Start API

```powershell
uvicorn serve.main:app --reload --port 8000
```

## 6. Query

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/query `
  -ContentType "application/json" `
  -Body '{"question":"近 7 天澳洲锂出口政策有何变化?","session_id":"demo","top_k":5}'
```

The backend uses LangChain for:

- intent recognition;
- Qwen chat answer generation;
- DashScope embeddings during indexing/query embedding;
- recent 5-turn in-memory conversation history per `session_id`.

## 7. Eval

```powershell
python -m eval.run_eval --eval eval/ground_truth.jsonl --base-url http://127.0.0.1:8000
```

## Retrieval Design

The query path uses LangChain orchestration plus multi-route recall before reranking:

1. `lexical`: token and Chinese bigram overlap, similar to BM25 intent.
2. `dense`: DashScope `text-embedding-v4` vector recall when configured; local hash vectors only as offline fallback.
3. `recency`: fresh, topically related chunks for news and policy queries.
4. `rrf`: reciprocal rank fusion merges route rankings.
5. `qwen3-rerank`: final cross-encoder rerank through DashScope when `DASHSCOPE_API_KEY` is set.
6. `qwen-plus`: grounded Chinese answer generation from reranked contexts.

Reranker configuration:

- `DASHSCOPE_API_KEY`: required for Qwen chat, embedding, and reranking.
- `QWEN_CHAT_MODEL`: defaults to `qwen-plus`.
- `QWEN_EMBEDDING_MODEL`: defaults to `text-embedding-v4`.
- `QWEN_RERANK_MODEL`: defaults to `qwen3-rerank`.
- `QWEN_RERANK_URL`: defaults to `https://dashscope.aliyuncs.com/compatible-api/v1/reranks`.

For production, replace `dense_hash` with DashScope/OpenAI embeddings and move storage to pgvector, Milvus, or Elasticsearch.
