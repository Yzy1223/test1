from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from serve.retrieval import tokenize


async def evaluate(eval_path: Path, base_url: str) -> dict[str, float]:
    """Run ground-truth questions against the API and compute simple eval metrics."""
    cases = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recall_hits = 0
    faithful_hits = 0

    async with httpx.AsyncClient(timeout=30.0) as client:
        for case in cases:
            response = await client.post(
                f"{base_url.rstrip('/')}/query",
                json={"question": case["question"], "top_k": 5},
            )
            response.raise_for_status()
            result = response.json()
            urls = {context.get("url") for context in result.get("contexts", [])}
            expected_sources = set(case.get("expected_sources", []))
            if expected_sources & urls:
                recall_hits += 1

            answer = result.get("answer", "")
            expected_terms = set(tokenize(case.get("expected_answer", "")))
            answer_terms = set(tokenize(answer))
            if expected_terms and len(expected_terms & answer_terms) / len(expected_terms) >= 0.25:
                faithful_hits += 1

    total = max(1, len(cases))
    return {
        "cases": len(cases),
        "recall@5": recall_hits / total,
        "answer_faithfulness_proxy": faithful_hits / total,
    }


def main() -> None:
    """Parse CLI arguments and print evaluation metrics as JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", type=Path, default=Path("eval/ground_truth.jsonl"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.eval, args.base_url)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
