# Existing codebase map

Recon for T0. This map describes the current scripts and `.gitignore` as read on 2026-12-15. The design document is [`design.md`](design.md).

## Shared search/index facts

- **Image and text model:** `openai/clip-vit-base-patch32` through Hugging Face Transformers (`CLIPModel`, `AutoProcessor`). Images and text are L2-normalized. The pooled index uses exact FAISS `IndexFlatIP`; the inner product of normalized vectors is cosine similarity.
- **Frame sampling and timestamps:** `scripts/extract_frames.py` defaults to one frame every 5 seconds. It records `timestamp_seconds = frame_index * interval_seconds`, starting at 0 and relative to the downloaded clip. One local metadata example has 30 frames at 0, 5, …, 145 seconds. Frame filenames are `frame_%06d.jpg` and map to the same zero-based sample index. These are clip-relative seconds, not original source-video seconds.
- **Vectors:** `scripts/build_clip_index.py` stores one normalized mean-pooled vector per clip for retrieval and also retains one vector per sampled frame. The pooled vector is the normalized mean of that clip's normalized frame vectors.
- **Index files:** `data/cache/clip_index/clip_index.faiss` is the pooled FAISS index; `clips.jsonl` maps its rows to clip metadata; `frame_embeddings.npy` holds the frame vectors and `frames.jsonl` maps them to clip IDs, frame paths, and clip-relative timestamps. `summary.json` records model and build metadata. The entire `data/cache/` tree is ignored by Git.
- **Current search result object:** `SearchEngine.search(query, top_k=5)` returns a dictionary with `query`, `top_k`, `timings`, and `results`. `timings` contains `encode_ms`, `search_ms`, `prepare_ms`, `total_ms`, and `unaccounted_ms`. Each ranked result has `rank` (1-based), `clip_id`, `score` (cosine similarity, not a probability), `video_path`, `video_exists`, and `frame_count`. Results are ordered by descending pooled-clip cosine similarity. They identify clips only; there is no predicted frame or timestamp in this response. Timing units are milliseconds. Model and index loading times are separately printed by the CLI in seconds.

## Scripts

| Script | Purpose and CLI arguments | Inputs and outputs |
| --- | --- | --- |
| `scripts/build_clip_index.py` | Builds a pooled CLIP baseline index and retains frame vectors. Args: `--batch-size` (default 8), `--limit-clips` (optional positive smoke-test limit). | Reads `data/cache/frames/*/metadata.json` and existing frame images. Loads `openai/clip-vit-base-patch32`. Writes `data/cache/clip_index/{frame_embeddings.npy,clip_embeddings.npy,frames.jsonl,clips.jsonl,clip_index.faiss,summary.json}`. Similarity is exact inner product over L2-normalized pooled vectors (cosine similarity). |
| `scripts/convert_qvhighlights.py` | Converts QVHighlights validation annotations. Args: `--n-videos` (default 60), `--raw` (default `data/raw/qvh_val.jsonl`), `--out-dir` (default `data/eval`). | Reads the raw JSONL, downloading it from the script's fixed GitHub URL if absent. Selects clip IDs with Python `random.Random(seed=0)`. Writes `queries.jsonl` with `query_id`, `clip_id`, `query`, `windows`, `query_type`, `tolerance_s`, `source`, plus `videos.txt`. The annotation windows are preserved as clip-relative seconds. It does not embed or rank queries. |
| `scripts/download_videos.py` | Downloads and validates labeled video sections. Args: `--input` (default `data/eval/videos.txt`), `--output-dir` (default `data/videos`), `--limit` (optional), `--cookies-from-browser` (optional). | Reads clip IDs formatted `<video_id>_<start>_<end>`, downloads sections using `yt-dlp`, validates with `ffprobe`, and writes MP4s plus `data/eval/download_manifest.jsonl` and `data/eval/download_failures.jsonl`. No embedding model or similarity function. |
| `scripts/extract_frames.py` | Extracts uniformly sampled, downscaled frames. Args: `--interval` (default 5.0 seconds), `--limit` (default 0 = all), `--force`. | Reads supported video files from `data/videos/`. Uses FFmpeg `fps=1/<interval>` and scales the width to at most 384 px. Writes JPEGs and each clip's `metadata.json` under `data/cache/frames/<clip_id>/`, and a run manifest at `data/cache/frame_manifest.jsonl`. Timestamps are sample index times interval in clip-relative seconds. No embedding model or similarity function. |
| `scripts/filter_available_queries.py` | Filters annotations to downloaded videos; no CLI args. | Reads `data/videos/*.mp4` and `data/eval/queries.jsonl`. Writes `data/eval/queries_available.jsonl` and `data/eval/coverage_report.json`. No embedding model or similarity function. |
| `scripts/search_clip.py` | Searches pooled CLIP clip vectors. CLI: positional `query`, `--top-k` (default 5). Its module API also exposes `SearchEngine` and cached `search(query, k=5)`. | Loads the FAISS index, clip metadata and summary from `data/cache/clip_index/`, plus the CLIP model. Returns the result object described above; the CLI prints results and timing breakdown. Ranking is descending cosine similarity; result time units do not apply because search currently returns no timestamp. |
| `scripts/test_clip.py` | One-frame/one-text smoke check; no CLI args. Uses the fixed text `a person in a video`. | Reads the first available `data/cache/frames/*/frame_*.jpg`, loads CLIP, and prints normalized embedding shapes, cosine similarity, and device. It does not write output files or perform retrieval. |

## `.gitignore`

Ignores `.venv/`, Python bytecode/cache, `.env`, raw data, videos, cached frames/indexes, and common video/model/index extensions (`.mp4`, `.mkv`, `.mov`, `.npy`, `.faiss`, `.pt`, `.safetensors`). It does **not** currently ignore audio or transcripts as directories/extensions.

## Plan assumptions checked

- Confirmed: frame timestamps and QVHighlights `windows` are clip-relative seconds; one sampled clip's metadata starts at 0 and has its final 5-second sample at 145.
- Confirmed: the pooled CLIP and FAISS search implementation exists, and per-frame vectors are also retained. `search_clip.py` itself has not been shown here to have been evaluated.
- Corrected: the plan refers to `VideoGrep_Design_Document.md`; the repository's design document is `docs/design.md`.
- Corrected: the current `search_clip.py` output is clip-level, with no timestamp or moment field. Moment predictions must be derived from frame-level data by a later evaluation task.
- Confirmed from the current data files: the available-query sample row is `query_type="visual"` with source `qvhighlights-val`. This is only a sample check, not a verified count of all query types.
- No other known-facts assumption was contradicted by the files inspected for T0. Corpus counts and all-query type counts were not recomputed as they are outside this recon artifact's scope.

## Design-doc mapping

This recon supports the measured video-search problem in `docs/design.md` Section 1. Its timestamp, frame, and vector findings relate to Sections 5.1 and 5.3; the baseline and evaluation context relates to Section 6.
