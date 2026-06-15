from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


SOURCE_CATEGORY_MAP = {
    "mining.com": "news",
    "spglobal-metals": "news",
    "china-rare-earth-group": "policy",
    "au-disr-critical-minerals": "policy",
    "DISR": "policy",
    "LME": "price",
    "SHFE": "price",
    "MYSTEEL": "price",
    "price-csv": "price",
    "lme": "price",
    "shfe": "price",
    "mysteel": "price",
}

REQUIRED_CATEGORIES = ("news", "policy", "price")


def parse_datetime(value: str | None) -> datetime | None:
    """Parse an ISO timestamp from the document store."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def source_category(source: str | None) -> str:
    """Map a raw source name to the interview's required source category."""
    if not source:
        return "unknown"
    return SOURCE_CATEGORY_MAP.get(source, SOURCE_CATEGORY_MAP.get(source.lower(), "unknown"))


def audit_source_counts(db_path: Path, days: int, min_count: int, min_total: int) -> dict[str, object]:
    """Count recent documents by source/category and report whether targets are met."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    counts: defaultdict[str, int] = defaultdict(int)
    undated_counts: defaultdict[str, int] = defaultdict(int)
    category_counts: defaultdict[str, int] = defaultdict(int)
    category_undated_counts: defaultdict[str, int] = defaultdict(int)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT source, published_at FROM documents").fetchall()

    for row in rows:
        source = row["source"] or "unknown"
        category = source_category(source)
        published_at = parse_datetime(row["published_at"])
        if not published_at:
            undated_counts[source] += 1
            category_undated_counts[category] += 1
            continue
        if published_at >= cutoff:
            counts[source] += 1
            category_counts[category] += 1

    sources = sorted(set(counts) | set(undated_counts))
    source_reports = [
        {
            "source": source,
            "recent_count": counts[source],
            "undated_count": undated_counts[source],
            "required_count": min_count,
            "passed": counts[source] >= min_count,
        }
        for source in sources
    ]
    category_reports = [
        {
            "category": category,
            "recent_count": category_counts[category],
            "undated_count": category_undated_counts[category],
            "required_count": min_count,
            "passed": category_counts[category] >= min_count,
        }
        for category in REQUIRED_CATEGORIES
    ]
    unknown_recent = category_counts["unknown"]
    unknown_undated = category_undated_counts["unknown"]
    if unknown_recent or unknown_undated:
        category_reports.append(
            {
                "category": "unknown",
                "recent_count": unknown_recent,
                "undated_count": unknown_undated,
                "required_count": 0,
                "passed": False,
            }
        )

    total_recent = sum(category_counts[category] for category in REQUIRED_CATEGORIES)
    categories_passed = all(item["passed"] for item in category_reports if item["category"] in REQUIRED_CATEGORIES)
    return {
        "db_path": str(db_path),
        "days": days,
        "required_categories": list(REQUIRED_CATEGORIES),
        "required_count_per_category": min_count,
        "required_total_count": min_total,
        "total_recent_count": total_recent,
        "total_passed": total_recent >= min_total,
        "categories_passed": categories_passed,
        "coverage_passed": categories_passed and total_recent >= min_total,
        "categories": category_reports,
        "sources": source_reports,
    }


def main() -> None:
    """Parse CLI arguments and print source coverage metrics as JSON."""
    parser = argparse.ArgumentParser(description="Audit recent document counts by source.")
    parser.add_argument("--db", type=Path, default=Path("data/rag.sqlite3"))
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--min-count", type=int, default=200)
    parser.add_argument("--min-total", type=int, default=600)
    parser.add_argument("--fail-under-target", action="store_true")
    args = parser.parse_args()
    result = audit_source_counts(args.db, args.days, args.min_count, args.min_total)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.fail_under_target and not result["coverage_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
