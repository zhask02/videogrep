"""Create a deterministic clip-level dev/test split from available queries.

Regenerate this split only when new queries are added, and before any fusion
numbers are seen. Stratification by query type is deferred until spoken queries
exist, as specified in the project plan.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = ROOT / "data" / "eval" / "queries_available.jsonl"
SPLIT_PATH = ROOT / "data" / "eval" / "split.json"
DEV_FRACTION = 0.4
SEED = 0


def load_queries(path: Path) -> list[dict]:
    """Read available queries and check the fields required for splitting."""
    if not path.is_file():
        raise SystemExit(f"Query file not found: {path}")

    queries = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not queries:
        raise SystemExit(f"No queries found in {path}")

    required_fields = {"clip_id", "query_type"}
    for line_number, query in enumerate(queries, start=1):
        missing_fields = required_fields - query.keys()
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise SystemExit(f"Query row {line_number} is missing fields: {missing}")

    return queries


def make_split(clip_ids: list[str]) -> dict[str, list[str]]:
    """Split distinct clip IDs deterministically, with about 40% for dev."""
    shuffled = sorted(set(clip_ids))
    random.Random(SEED).shuffle(shuffled)
    dev_count = round(len(shuffled) * DEV_FRACTION)
    return {
        "dev": sorted(shuffled[:dev_count]),
        "test": sorted(shuffled[dev_count:]),
    }


def print_query_counts(queries: list[dict], split: dict[str, list[str]]) -> None:
    """Print query totals and observed query-type counts for each split."""
    split_by_clip = {
        clip_id: name
        for name, clip_ids in split.items()
        for clip_id in clip_ids
    }
    for name, clip_ids in split.items():
        assigned = [query for query in queries if query["clip_id"] in clip_ids]
        type_counts = Counter(query["query_type"] for query in assigned)
        print(f"{name}: {len(clip_ids)} clips, {len(assigned)} queries")
        for query_type, count in sorted(type_counts.items()):
            print(f"  {query_type}: {count}")

    if len(split_by_clip) != sum(len(clip_ids) for clip_ids in split.values()):
        raise RuntimeError("A clip appears in more than one split.")


def main() -> None:
    queries = load_queries(QUERIES_PATH)
    split = make_split([query["clip_id"] for query in queries])

    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(
        json.dumps(split, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_query_counts(queries, split)
    print(f"Wrote {SPLIT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
