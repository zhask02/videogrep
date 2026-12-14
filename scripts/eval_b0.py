"""Evaluate pooled CLIP retrieval against the available visual queries."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.search_clip import INDEX_DIR, SearchEngine
from videogrep.eval.metrics import (
    clip_recall_at_k,
    moment_hit,
    ndcg_at_k,
    percentiles,
    recall_at_k,
    temporal_iou,
)

QUERY_PATH = ROOT / "data" / "eval" / "queries_available.jsonl"
SPLIT_PATH = ROOT / "data" / "eval" / "split.json"
RESULT_PATH = ROOT / "results" / "b0.json"
FRAME_EMBEDDINGS_PATH = INDEX_DIR / "frame_embeddings.npy"
FRAME_RECORDS_PATH = INDEX_DIR / "frames.jsonl"
TOP_K = 10
RECALL_KS = (1, 5, 10)
FOOTAGE_HOURS = 3.125


def read_jsonl(path: Path) -> list[dict]:
    """Read a UTF-8 JSON Lines file."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.relative_to(ROOT)}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_frame_data() -> tuple[np.ndarray, list[dict], dict[str, tuple[int, int]]]:
    """Load stored frame vectors and validate their clip/time row mapping."""
    for path in (FRAME_EMBEDDINGS_PATH, FRAME_RECORDS_PATH):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path.relative_to(ROOT)}. "
                "Run scripts/build_clip_index.py first."
            )

    embeddings = np.load(FRAME_EMBEDDINGS_PATH, mmap_mode="r")
    frames = read_jsonl(FRAME_RECORDS_PATH)
    if embeddings.ndim != 2 or len(frames) != embeddings.shape[0]:
        raise ValueError("Frame embeddings and frames.jsonl row counts do not match.")

    frame_ranges = {}
    clips = read_jsonl(INDEX_DIR / "clips.jsonl")
    for clip in clips:
        start = int(clip["frame_start_index"])
        end = int(clip["frame_end_index"])
        clip_id = clip["clip_id"]
        if not 0 <= start < end <= len(frames):
            raise ValueError(f"Invalid frame range for clip {clip_id}.")
        if any(frame["clip_id"] != clip_id for frame in frames[start:end]):
            raise ValueError(f"Frame rows do not match clip range for {clip_id}.")
        if clip_id in frame_ranges:
            raise ValueError(f"Duplicate clip metadata for {clip_id}.")
        frame_ranges[clip_id] = (start, end)

    return embeddings, frames, frame_ranges


def frame_grid_hit(
    timestamps: Sequence[float], windows: Sequence[Sequence[float]], tolerance_s: float
) -> bool:
    """Return whether any sampled frame falls inside a tolerated labeled window."""
    return any(
        start - tolerance_s <= timestamp <= end + tolerance_s
        for timestamp in timestamps
        for start, end in windows
    )


def best_frame_time(
    query_embedding: np.ndarray,
    clip_id: str,
    embeddings: np.ndarray,
    frames: list[dict],
    frame_ranges: dict[str, tuple[int, int]],
) -> float:
    """Choose the stored frame with highest query cosine similarity in one clip."""
    try:
        start, end = frame_ranges[clip_id]
    except KeyError as exc:
        raise ValueError(f"No stored frame vectors for clip {clip_id}.") from exc

    scores = embeddings[start:end] @ query_embedding[0]
    best_index = start + int(np.argmax(scores))
    return float(frames[best_index]["timestamp_seconds"])


def mean(values: Sequence[float]) -> float:
    """Compute a stable arithmetic mean for a non-empty sequence."""
    if not values:
        raise ValueError("Cannot average an empty sequence.")
    return math.fsum(values) / len(values)


def evaluate_split(
    name: str,
    queries: list[dict],
    engine: SearchEngine,
    frame_embeddings: np.ndarray,
    frames: list[dict],
    frame_ranges: dict[str, tuple[int, int]],
) -> dict:
    """Evaluate one split and return query means plus latency percentiles."""
    metrics: dict[str, list[float]] = {
        "frame_grid_ceiling": [],
        "point_in_window_rate": [],
        "ndcg_at_10": [],
    }
    metrics.update({f"clip_recall_at_{k}": [] for k in RECALL_KS})
    metrics.update({f"moment_recall_at_{k}": [] for k in RECALL_KS})
    latency_samples: dict[str, list[float]] = {
        "encode_ms": [],
        "search_ms": [],
        "frame_pick_ms": [],
        "total_ms": [],
    }

    for query in queries:
        total_started = time.perf_counter()
        query_embedding, encode_ms = engine._embed_query(query["query"])

        search_started = time.perf_counter()
        count = min(TOP_K, engine.index.ntotal)
        scores, indices = engine.index.search(query_embedding, count)
        search_ms = (time.perf_counter() - search_started) * 1000

        frame_pick_started = time.perf_counter()
        ranked_clip_ids = []
        ranked_times = []
        for index in indices[0].tolist():
            if index < 0:
                continue
            clip_id = engine.clips[index]["clip_id"]
            ranked_clip_ids.append(clip_id)
            ranked_times.append(
                best_frame_time(
                    query_embedding,
                    clip_id,
                    frame_embeddings,
                    frames,
                    frame_ranges,
                )
            )
        frame_pick_ms = (time.perf_counter() - frame_pick_started) * 1000
        total_ms = (time.perf_counter() - total_started) * 1000

        del scores
        windows = query["windows"]
        tolerance_s = float(query["tolerance_s"])
        moment_hits = [
            moment_hit(timestamp, windows, tolerance_s) for timestamp in ranked_times
        ]

        for k in RECALL_KS:
            metrics[f"clip_recall_at_{k}"].append(
                clip_recall_at_k(ranked_clip_ids, query["clip_id"], k)
            )
            metrics[f"moment_recall_at_{k}"].append(recall_at_k(moment_hits, k))

        if ranked_times:
            metrics["point_in_window_rate"].append(
                temporal_iou(ranked_times[0], windows)
            )
        else:
            metrics["point_in_window_rate"].append(0.0)

        start, end = frame_ranges.get(query["clip_id"], (0, 0))
        query_frame_times = [
            float(frame["timestamp_seconds"]) for frame in frames[start:end]
        ]
        metrics["frame_grid_ceiling"].append(
            float(frame_grid_hit(query_frame_times, windows, tolerance_s))
        )
        metrics["ndcg_at_10"].append(
            ndcg_at_k([float(hit) for hit in moment_hits], 10)
        )

        latency_samples["encode_ms"].append(encode_ms)
        latency_samples["search_ms"].append(search_ms)
        latency_samples["frame_pick_ms"].append(frame_pick_ms)
        latency_samples["total_ms"].append(total_ms)

    if not queries:
        raise ValueError(f"No queries found for split {name}.")

    latency = {
        key: {
            f"p{int(percentile)}": round(value, 3)
            for percentile, value in percentiles(samples, [50, 95]).items()
            if value is not None
        }
        for key, samples in latency_samples.items()
    }
    return {
        "split": name,
        "query_count": len(queries),
        "mean_metrics": {key: round(mean(values), 6) for key, values in metrics.items()},
        "latency_ms": latency,
    }


def format_table(rows: list[dict], index_mb_per_hour: float) -> str:
    """Format the required result and latency tables for console output."""
    metric_columns = [
        "split",
        "n",
        "clip R@1",
        "clip R@5",
        "clip R@10",
        "moment R@1",
        "moment R@5",
        "moment R@10",
        "grid ceiling",
        "point-in-window",
        "nDCG@10",
    ]
    lines = [
        "B0 recall and ranking (mean over queries)",
        "| " + " | ".join(metric_columns) + " |",
        "| " + " | ".join(["---"] * len(metric_columns)) + " |",
    ]
    for row in rows:
        values = row["mean_metrics"]
        cells = [
            row["split"],
            str(row["query_count"]),
            f"{values['clip_recall_at_1']:.3f}",
            f"{values['clip_recall_at_5']:.3f}",
            f"{values['clip_recall_at_10']:.3f}",
            f"{values['moment_recall_at_1']:.3f}",
            f"{values['moment_recall_at_5']:.3f}",
            f"{values['moment_recall_at_10']:.3f}",
            f"{values['frame_grid_ceiling']:.3f}",
            f"{values['point_in_window_rate']:.3f}",
            f"{values['ndcg_at_10']:.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "Latency percentiles (ms per query); model/index loading excluded",
            "| split | encode p50/p95 | search p50/p95 | frame-pick p50/p95 | total p50/p95 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        latency = row["latency_ms"]
        cells = [row["split"]]
        for key in ("encode_ms", "search_ms", "frame_pick_ms", "total_ms"):
            values = latency[key]
            cells.append(f"{values['p50']:.3f}/{values['p95']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "Moment relevance applies the stipulated timestamp-within-window test to each ranked clip; clip identity is reported separately.",
            f"Index size: {index_mb_per_hour:.3f} MB/hour; indexing speed: not measured.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="all",
        help="Evaluate one split, or all three rows (default: all).",
    )
    args = parser.parse_args()

    queries = read_jsonl(QUERY_PATH)
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    split_clip_ids = {name: set(clip_ids) for name, clip_ids in split.items()}

    selected_names = ["test", "dev", "all"] if args.split == "all" else [args.split]
    queries_by_split = {
        name: (
            queries
            if name == "all"
            else [query for query in queries if query["clip_id"] in split_clip_ids[name]]
        )
        for name in selected_names
    }

    engine = SearchEngine()
    frame_load_started = time.perf_counter()
    frame_embeddings, frames, frame_ranges = load_frame_data()
    frame_data_load_ms = (time.perf_counter() - frame_load_started) * 1000

    warmup_text = queries[0]["query"] if queries else None
    if warmup_text is None:
        raise SystemExit(f"No queries found in {QUERY_PATH.relative_to(ROOT)}")
    engine._embed_query(warmup_text)  # Discard warmup output and timing.

    rows = [
        evaluate_split(
            name,
            queries_by_split[name],
            engine,
            frame_embeddings,
            frames,
            frame_ranges,
        )
        for name in selected_names
    ]

    index_size_bytes = sum(
        path.stat().st_size for path in INDEX_DIR.rglob("*") if path.is_file()
    )
    index_size_mb = index_size_bytes / (1024**2)
    index_mb_per_hour = index_size_mb / FOOTAGE_HOURS
    result = {
        "method": (
            "Pooled CLIP/FAISS clip ranking; per ranked clip, choose the frame "
            "with highest query cosine similarity and use its timestamp."
        ),
        "model_id": engine.summary["model_id"],
        "warmup": {
            "count": 1,
            "used_existing_query_text": True,
            "excluded_from_results_and_latency": True,
        },
        "setup_load_ms_excluded_from_latency": {
            "index_load_ms": round(engine.index_load_s * 1000, 3),
            "model_load_ms": round(engine.model_load_s * 1000, 3),
            "frame_data_load_ms": round(frame_data_load_ms, 3),
        },
        "footage_hours": FOOTAGE_HOURS,
        "index_size_bytes": index_size_bytes,
        "index_size_mb": round(index_size_mb, 6),
        "index_size_mb_per_hour": round(index_mb_per_hour, 6),
        "indexing_speed_x_realtime": "not measured",
        "frame_sampling_interval_s": 5.0,
        "frame_grid_ceiling_definition": (
            "Fraction of queries with at least one stored sampled frame timestamp "
            "within a labeled window expanded by tolerance_s."
        ),
        "moment_relevance_definition": (
            "For each ranked clip, hit if its best-frame timestamp falls within a "
            "query window expanded by tolerance_s; clip identity is reported "
            "separately by clip recall."
        ),
        "ndcg_relevance_definition": (
            "The same moment-hit booleans, in pooled clip ranking order."
        ),
        "point_in_window_definition": (
            "Mean temporal_iou for the top-ranked clip's best-frame timestamp; "
            "reported as point-in-window, without tolerance."
        ),
        "splits": {row["split"]: row for row in rows},
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(format_table(rows, index_mb_per_hour))
    print(f"Results written to {RESULT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
