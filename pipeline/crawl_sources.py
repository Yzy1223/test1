from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

import feedparser
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

from pipeline.crawler_client import CrawlerClient, CrawlerClientError
from pipeline.ingest_jsonl import ingest
from pipeline.source_audit import audit_source_counts


DEFAULT_RSS_FEEDS = [
    ("mining.com", "https://www.mining.com/feed/"),
    ("spglobal-metals", "https://www.spglobal.com/energy/en/rss/metals"),
]

DEFAULT_POLICY_SEEDS = [
    ("china-rare-earth-group", "https://www.regcc.cn/"),
    ("au-disr-critical-minerals", "https://www.industry.gov.au/publications/critical-minerals-strategy-2023-2030"),
]

POLICY_LINK_KEYWORDS = (
    "稀土",
    "矿",
    "政策",
    "出口",
    "战略",
    "国资",
    "行业",
    "critical",
    "mineral",
    "strategy",
)

USER_AGENT = (
    "Mozilla/5.0 (compatible; MiningRAGBot/0.1; "
    "+https://example.local/mining-rag; respectful research crawler)"
)


@dataclass
class CrawlDocument:
    title: str
    url: str
    source: str
    published_at: str | None
    body: str
    metadata: dict[str, str | int | float | bool | None] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Collapse repeated whitespace so extracted text is stable and readable."""
    return re.sub(r"\s+", " ", text).strip()


def parse_date(value: str | None) -> str | None:
    """Parse RSS, meta, or free-form date strings into UTC ISO timestamps."""
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        try:
            dt = date_parser.parse(value, fuzzy=True)
        except (TypeError, ValueError, OverflowError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def is_recent(published_at: str | None, days: int, include_undated: bool) -> bool:
    """Decide whether a document falls inside the crawl window."""
    if not published_at:
        return include_undated
    try:
        dt = datetime.fromisoformat(published_at)
    except ValueError:
        return include_undated
    return dt >= datetime.now(timezone.utc) - timedelta(days=days)


async def fetch_text(client: CrawlerClient, url: str) -> str:
    """Fetch text through the shared crawler client."""
    result = await client.fetch_text(url)
    return result.text


def extract_article(html: str, url: str) -> tuple[str, str, str | None]:
    """Extract title, main body text, and publication date from an HTML page."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "form"]):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = normalize_text(soup.title.string)
    h1 = soup.find("h1")
    if h1:
        title = normalize_text(h1.get_text(" ", strip=True)) or title

    published_at = None
    time_tag = soup.find("time")
    if time_tag:
        published_at = parse_date(time_tag.get("datetime") or time_tag.get_text(" ", strip=True))
    if not published_at:
        for key in ("article:published_time", "date", "pubdate", "publishdate"):
            meta = soup.find("meta", attrs={"property": key}) or soup.find("meta", attrs={"name": key})
            if meta and meta.get("content"):
                published_at = parse_date(meta["content"])
                break

    content_nodes = []
    for selector in ("article", "main", "[role=main]", ".article-content", ".entry-content", ".content"):
        content_nodes = soup.select(selector)
        if content_nodes:
            break
    if not content_nodes:
        content_nodes = [soup.body or soup]

    body_parts: list[str] = []
    for node in content_nodes:
        for paragraph in node.find_all(["p", "li", "h2", "h3"]):
            text = normalize_text(paragraph.get_text(" ", strip=True))
            if len(text) >= 20:
                body_parts.append(text)

    body = normalize_text(" ".join(body_parts))
    return title or urlparse(url).netloc, body, published_at


async def fetch_full_article(client: CrawlerClient, url: str) -> tuple[str, str | None, str | None]:
    """Fetch an article URL and run HTML extraction on the response."""
    html = await fetch_text(client, url)
    title, body, published_at = extract_article(html, url)
    return title, body, published_at


async def crawl_rss_feed(
    client: CrawlerClient,
    source: str,
    feed_url: str,
    days: int,
    limit: int,
    include_undated: bool,
) -> list[CrawlDocument]:
    """Collect recent RSS entries and enrich each item with full article text."""
    feed_xml = await fetch_text(client, feed_url)
    feed = feedparser.parse(feed_xml)
    documents: list[CrawlDocument] = []

    for entry in feed.entries[:limit]:
        url = entry.get("link")
        if not url:
            continue
        published_at = parse_date(entry.get("published") or entry.get("updated"))
        if not is_recent(published_at, days, include_undated):
            continue

        title = normalize_text(entry.get("title") or "")
        summary = normalize_text(entry.get("summary") or "")
        try:
            full_title, body, html_date = await fetch_full_article(client, url)
            title = full_title or title
            published_at = published_at or html_date
        except CrawlerClientError as exc:
            body = summary
            documents.append(
                CrawlDocument(
                    title=title or url,
                    url=url,
                    source=source,
                    published_at=published_at,
                    body=body,
                    metadata={"feed_url": feed_url, "fetch_error": str(exc)},
                )
            )
            continue

        if len(body) < 80:
            body = summary
        if body:
            documents.append(
                CrawlDocument(
                    title=title or url,
                    url=url,
                    source=source,
                    published_at=published_at,
                    body=body,
                    metadata={"feed_url": feed_url},
                )
            )
    return documents


def discover_policy_links(html: str, base_url: str, limit: int) -> list[str]:
    """Find same-site policy-like links from a seed page."""
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    base_host = urlparse(base_url).netloc
    for anchor in soup.find_all("a", href=True):
        label = normalize_text(anchor.get_text(" ", strip=True)).lower()
        href = urljoin(base_url, anchor["href"])
        host = urlparse(href).netloc
        if host != base_host:
            continue
        if any(keyword.lower() in label or keyword.lower() in href.lower() for keyword in POLICY_LINK_KEYWORDS):
            if href not in links:
                links.append(href)
        if len(links) >= limit:
            break
    return links


async def crawl_policy_seed(
    client: CrawlerClient,
    source: str,
    seed_url: str,
    days: int,
    limit: int,
    include_undated: bool,
) -> list[CrawlDocument]:
    """Collect policy pages discovered from a public seed URL."""
    html = await fetch_text(client, seed_url)
    candidate_urls = [seed_url] + discover_policy_links(html, seed_url, limit=limit)
    documents: list[CrawlDocument] = []

    for url in candidate_urls[:limit]:
        try:
            title, body, published_at = await fetch_full_article(client, url)
        except CrawlerClientError as exc:
            documents.append(
                CrawlDocument(
                    title=url,
                    url=url,
                    source=source,
                    published_at=None,
                    body="",
                    metadata={"fetch_error": str(exc)},
                )
            )
            continue

        if not is_recent(published_at, days, include_undated):
            continue
        if len(body) < 80:
            continue
        documents.append(
            CrawlDocument(
                title=title,
                url=url,
                source=source,
                published_at=published_at,
                body=body,
                metadata={"seed_url": seed_url, "document_type": "policy"},
            )
        )
    return documents


async def crawl_all(
    days: int,
    per_source_limit: int,
    include_undated: bool,
    cache_dir: Path,
    state_db: Path,
    min_delay_seconds: float,
    max_retries: int,
    proxy: str | None,
    session_cookies: Path | None,
    no_cache: bool,
) -> list[CrawlDocument]:
    """Run all configured news and policy collectors concurrently."""
    async with CrawlerClient(
        cache_dir=cache_dir,
        state_db_path=state_db,
        user_agent=USER_AGENT,
        min_delay_seconds=min_delay_seconds,
        max_retries=max_retries,
        proxy=proxy,
        session_cookies_path=session_cookies,
        use_cache=not no_cache,
    ) as client:
        tasks = [
            crawl_rss_feed(client, source, url, days, per_source_limit, include_undated)
            for source, url in DEFAULT_RSS_FEEDS
        ]
        tasks.extend(
            crawl_policy_seed(client, source, url, days, per_source_limit, include_undated)
            for source, url in DEFAULT_POLICY_SEEDS
        )
        results = await asyncio.gather(*tasks, return_exceptions=True)

    documents: list[CrawlDocument] = []
    for result in results:
        if isinstance(result, Exception):
            documents.append(
                CrawlDocument(
                    title="crawler-error",
                    url="",
                    source="crawler",
                    published_at=datetime.now(timezone.utc).isoformat(),
                    body="",
                    metadata={"fetch_error": str(result)},
                )
            )
        else:
            documents.extend(result)
    return dedupe_documents(documents)


def dedupe_documents(documents: list[CrawlDocument]) -> list[CrawlDocument]:
    """Remove duplicate documents by URL or source-title fallback key."""
    seen: set[str] = set()
    unique: list[CrawlDocument] = []
    for document in documents:
        key = document.url or f"{document.source}:{document.title}"
        if key in seen:
            continue
        seen.add(key)
        unique.append(document)
    return unique


def write_jsonl(documents: list[CrawlDocument], output_path: Path) -> None:
    """Write non-empty crawl documents to a UTF-8 JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for document in documents:
            if not document.body:
                continue
            file.write(json.dumps(asdict(document), ensure_ascii=False) + "\n")


def main() -> None:
    """Parse CLI arguments, run the crawler, and optionally ingest results."""
    parser = argparse.ArgumentParser(description="Crawl public mining news and policy sources into JSONL.")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--per-source-limit", type=int, default=80)
    parser.add_argument("--output", type=Path, default=Path("data/crawled_docs.jsonl"))
    parser.add_argument("--ingest", action="store_true")
    parser.add_argument("--db", type=Path, default=Path("data/rag.sqlite3"))
    parser.add_argument("--include-undated", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/http_cache"))
    parser.add_argument("--state-db", type=Path, default=Path("data/crawl_state.sqlite3"))
    parser.add_argument("--min-delay-seconds", type=float, default=1.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--proxy")
    parser.add_argument("--session-cookies", type=Path)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--require-coverage", action="store_true")
    parser.add_argument("--min-count-per-category", type=int, default=200)
    parser.add_argument("--min-total-count", type=int, default=600)
    args = parser.parse_args()

    documents = asyncio.run(
        crawl_all(
            days=args.days,
            per_source_limit=args.per_source_limit,
            include_undated=args.include_undated,
            cache_dir=args.cache_dir,
            state_db=args.state_db,
            min_delay_seconds=args.min_delay_seconds,
            max_retries=args.max_retries,
            proxy=args.proxy,
            session_cookies=args.session_cookies,
            no_cache=args.no_cache,
        )
    )
    write_jsonl(documents, args.output)
    print(f"Wrote {len([doc for doc in documents if doc.body])} documents to {args.output}")
    if args.ingest:
        total = ingest(args.output, args.db)
        print(f"Ingested {total} documents into {args.db}")
        if args.require_coverage:
            audit = audit_source_counts(
                db_path=args.db,
                days=args.days,
                min_count=args.min_count_per_category,
                min_total=args.min_total_count,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            if not audit["coverage_passed"]:
                sys.exit(2)
    elif args.require_coverage:
        raise SystemExit("--require-coverage needs --ingest so the database can be audited.")


if __name__ == "__main__":
    main()
