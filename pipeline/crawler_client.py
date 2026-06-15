from __future__ import annotations

import asyncio
import hashlib
import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx


LOGIN_WALL_MARKERS = (
    "login to continue",
    "sign in to continue",
    "sign in to read",
    "subscribe to continue",
    "already a subscriber",
    "access denied",
    "unauthorized",
    "forbidden",
    "验证码",
    "请登录",
    "登录后查看",
    "订阅后继续",
)


@dataclass
class FetchResult:
    url: str
    text: str
    status_code: int
    from_cache: bool = False
    login_required: bool = False


class CrawlerClientError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        """Attach optional HTTP status metadata to crawler failures."""
        super().__init__(message)
        self.status_code = status_code


class CrawlStateStore:
    def __init__(self, db_path: Path) -> None:
        """Create or open the SQLite state database used for resumable crawling."""
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """Open a state database connection with dict-like row access."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create the fetch_state table and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS fetch_state (
                    url TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    status_code INTEGER,
                    etag TEXT,
                    last_modified TEXT,
                    fetched_at TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    cache_path TEXT,
                    login_required INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_fetch_state_status ON fetch_state(status);
                CREATE INDEX IF NOT EXISTS idx_fetch_state_fetched_at ON fetch_state(fetched_at);
                """
            )

    def get(self, url: str) -> sqlite3.Row | None:
        """Return the last recorded crawl state for a URL."""
        with self._connect() as conn:
            return conn.execute("SELECT * FROM fetch_state WHERE url = ?", (url,)).fetchone()

    def mark_success(
        self,
        url: str,
        status_code: int,
        cache_path: Path | None,
        etag: str | None,
        last_modified: str | None,
        login_required: bool = False,
    ) -> None:
        """Record a successful fetch and reset retry/error metadata."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fetch_state
                (url, status, status_code, etag, last_modified, fetched_at, retry_count, last_error, cache_path, login_required)
                VALUES (?, 'ok', ?, ?, ?, ?, 0, NULL, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    status='ok',
                    status_code=excluded.status_code,
                    etag=excluded.etag,
                    last_modified=excluded.last_modified,
                    fetched_at=excluded.fetched_at,
                    retry_count=0,
                    last_error=NULL,
                    cache_path=excluded.cache_path,
                    login_required=excluded.login_required
                """,
                (
                    url,
                    status_code,
                    etag,
                    last_modified,
                    now_iso(),
                    str(cache_path) if cache_path else None,
                    int(login_required),
                ),
            )

    def mark_failure(
        self,
        url: str,
        status: str,
        error: str,
        status_code: int | None = None,
        login_required: bool = False,
    ) -> None:
        """Record a failed or restricted fetch and increment its retry count."""
        existing = self.get(url)
        retry_count = int(existing["retry_count"]) + 1 if existing else 1
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fetch_state
                (url, status, status_code, fetched_at, retry_count, last_error, login_required)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    status=excluded.status,
                    status_code=excluded.status_code,
                    fetched_at=excluded.fetched_at,
                    retry_count=excluded.retry_count,
                    last_error=excluded.last_error,
                    login_required=excluded.login_required
                """,
                (url, status, status_code, now_iso(), retry_count, error[:1000], int(login_required)),
            )


class DomainRateLimiter:
    def __init__(self, min_delay_seconds: float) -> None:
        """Configure per-domain spacing between outbound requests."""
        self.min_delay_seconds = min_delay_seconds
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_request_at: dict[str, float] = {}

    async def wait(self, url: str) -> None:
        """Delay until the target domain is allowed to receive another request."""
        domain = urlparse(url).netloc
        lock = self._locks.setdefault(domain, asyncio.Lock())
        async with lock:
            loop = asyncio.get_running_loop()
            last_request_at = self._last_request_at.get(domain)
            if last_request_at is not None:
                elapsed = loop.time() - last_request_at
                jitter = random.uniform(0, self.min_delay_seconds * 0.25)
                wait_seconds = self.min_delay_seconds + jitter - elapsed
                if wait_seconds > 0:
                    await asyncio.sleep(wait_seconds)
            self._last_request_at[domain] = loop.time()


class CrawlerClient:
    def __init__(
        self,
        *,
        cache_dir: Path = Path("data/http_cache"),
        state_db_path: Path = Path("data/crawl_state.sqlite3"),
        user_agent: str,
        min_delay_seconds: float = 1.0,
        timeout_seconds: float = 25.0,
        max_retries: int = 3,
        proxy: str | None = None,
        session_cookies_path: Path | None = None,
        use_cache: bool = True,
    ) -> None:
        """Create a respectful HTTP client with caching, retries, and state tracking."""
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.state = CrawlStateStore(state_db_path)
        self.rate_limiter = DomainRateLimiter(min_delay_seconds)
        self.max_retries = max_retries
        self.use_cache = use_cache
        self._client = httpx.AsyncClient(
            headers={
                "User-Agent": user_agent,
                "Accept": "text/html,application/rss+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            timeout=httpx.Timeout(timeout_seconds),
            proxy=proxy,
            follow_redirects=True,
        )
        self._load_session_cookies(session_cookies_path)

    async def __aenter__(self) -> "CrawlerClient":
        """Return the client for async context manager usage."""
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        """Close network resources when leaving an async context manager."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def fetch_text(self, url: str, *, use_cache: bool | None = None) -> FetchResult:
        """Fetch a URL as text with cache reuse, rate limiting, retries, and state updates."""
        should_use_cache = self.use_cache if use_cache is None else use_cache
        state = self.state.get(url)
        if should_use_cache and state:
            previous_status = state["status"]
            if previous_status in {"login_required", "restricted"}:
                raise CrawlerClientError(
                    f"Skipping previously restricted or login-required URL: {url}",
                    status_code=state["status_code"],
                )
            if previous_status == "error" and int(state["retry_count"]) >= self.max_retries:
                raise CrawlerClientError(f"Skipping repeatedly failing URL: {url}", status_code=state["status_code"])

        cached = self._read_cache(url) if should_use_cache else None
        if cached is not None:
            return FetchResult(url=url, text=cached, status_code=200, from_cache=True)

        headers: dict[str, str] = {}
        if state:
            if state["etag"]:
                headers["If-None-Match"] = state["etag"]
            if state["last_modified"]:
                headers["If-Modified-Since"] = state["last_modified"]

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            await self.rate_limiter.wait(url)
            try:
                response = await self._client.get(url, headers=headers)
                if response.status_code == 304:
                    cached_text = self._read_cache(url)
                    if cached_text is not None:
                        return FetchResult(url=url, text=cached_text, status_code=304, from_cache=True)

                if response.status_code == 429:
                    retry_after = parse_retry_after(response.headers.get("Retry-After"))
                    await asyncio.sleep(retry_after or min(60.0, 2.0**attempt + random.random()))
                    continue

                login_required = self._looks_like_login_wall(response)
                if response.status_code in {401, 403} or login_required:
                    self.state.mark_failure(
                        url,
                        status="login_required" if login_required else "restricted",
                        error=response.text[:1000],
                        status_code=response.status_code,
                        login_required=login_required,
                    )
                    raise CrawlerClientError(
                        f"Restricted or login-required response from {url}: HTTP {response.status_code}",
                        status_code=response.status_code,
                    )

                response.raise_for_status()
                cache_path = self._write_cache(url, response.text)
                self.state.mark_success(
                    url=url,
                    status_code=response.status_code,
                    cache_path=cache_path,
                    etag=response.headers.get("ETag"),
                    last_modified=response.headers.get("Last-Modified"),
                    login_required=False,
                )
                return FetchResult(url=url, text=response.text, status_code=response.status_code)
            except (httpx.HTTPError, CrawlerClientError) as exc:
                last_error = exc
                if isinstance(exc, CrawlerClientError):
                    raise
                if attempt >= self.max_retries:
                    self.state.mark_failure(url, "error", str(exc), getattr(exc, "status_code", None))
                    break
                await asyncio.sleep(min(30.0, 2.0**attempt + random.random()))

        raise CrawlerClientError(f"Failed to fetch {url}: {last_error}") from last_error

    def _cache_path(self, url: str) -> Path:
        """Map a URL to a stable host-scoped cache file path."""
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        host = urlparse(url).netloc.replace(":", "_")
        return self.cache_dir / host / f"{digest}.html"

    def _read_cache(self, url: str) -> str | None:
        """Read cached response text for a URL when available."""
        cache_path = self._cache_path(url)
        if not cache_path.exists():
            return None
        return cache_path.read_text(encoding="utf-8", errors="replace")

    def _write_cache(self, url: str, text: str) -> Path:
        """Persist response text to the local HTTP cache."""
        cache_path = self._cache_path(url)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
        return cache_path

    def _load_session_cookies(self, session_cookies_path: Path | None) -> None:
        """Load authorized cookies from Playwright storage_state or a flat JSON dict."""
        if not session_cookies_path or not session_cookies_path.exists():
            return
        data = json.loads(session_cookies_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("cookies"), list):
            for cookie in data["cookies"]:
                self._client.cookies.set(
                    cookie["name"],
                    cookie["value"],
                    domain=cookie.get("domain"),
                    path=cookie.get("path", "/"),
                )
        elif isinstance(data, dict):
            for name, value in data.items():
                self._client.cookies.set(name, str(value))
        else:
            raise ValueError("Session cookies must be a Playwright storage_state JSON or a flat cookie dict.")

    def _looks_like_login_wall(self, response: httpx.Response) -> bool:
        """Detect explicit login or subscription walls without trying to bypass them."""
        if response.status_code in {401, 403}:
            return True
        body = response.text[:3000].lower()
        return any(marker.lower() in body for marker in LOGIN_WALL_MARKERS)


def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header into seconds."""
    if not value:
        return None
    if value.isdigit():
        return float(value)
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
