from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


PRICE_SOURCE_NOTES = {
    "lme": "LME official real-time and historical data often requires licensed access. Use an approved vendor/API key in production.",
    "shfe": "SHFE pages and bulletins should be collected through published files or an approved data API.",
    "mysteel": "Mysteel/上海钢联 data is commonly behind login/subscription controls; do not bypass access controls.",
}


def csv_prices_to_jsonl(csv_path: Path, output_path: Path) -> int:
    """Convert an approved price CSV export into ingestible JSONL documents."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as src, output_path.open("w", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        for row in reader:
            commodity = row.get("commodity") or row.get("品种")
            date = row.get("date") or row.get("日期")
            price = row.get("price") or row.get("价格")
            if not commodity or not date or not price:
                continue
            document = {
                "title": f"{commodity} price on {date}",
                "url": row.get("url") or "",
                "source": row.get("source") or "price-csv",
                "published_at": parse_date(date),
                "body": f"{date} {commodity} price is {price}. Source: {row.get('source') or 'price-csv'}.",
                "metadata": row,
            }
            dst.write(json.dumps(document, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_date(value: str) -> str:
    """Parse a CSV date field into an ISO timestamp, falling back to now."""
    try:
        return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).isoformat()
    except ValueError:
        return datetime.now(timezone.utc).isoformat()


def main() -> None:
    """Parse CLI arguments and convert price CSV data into JSONL."""
    parser = argparse.ArgumentParser(description="Convert approved price CSV exports into RAG JSONL documents.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/price_docs.jsonl"))
    parser.add_argument("--notes", action="store_true")
    args = parser.parse_args()

    if args.notes:
        print(json.dumps(PRICE_SOURCE_NOTES, ensure_ascii=False, indent=2))

    count = csv_prices_to_jsonl(args.csv, args.output)
    print(f"Wrote {count} price documents to {args.output}")


if __name__ == "__main__":
    main()
