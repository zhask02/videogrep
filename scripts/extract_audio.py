"""Extract mono 16 kHz MP3 audio from each local video clip."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "videos"
AUDIO_DIR = ROOT / "data" / "audio"


def extract_audio(video_path: Path, output_path: Path) -> tuple[bool, str | None]:
    """Extract one clip, returning success and the failure reason if any."""
    if output_path.is_file() and output_path.stat().st_size > 0:
        return True, None

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "32k",
        str(output_path),
    ]

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        output_path.unlink(missing_ok=True)
        return False, str(exc)

    if result.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
        return True, None

    output_path.unlink(missing_ok=True)
    stderr_lines = result.stderr.strip().splitlines()
    reason = stderr_lines[-1] if stderr_lines else "ffmpeg produced no non-empty output"
    return False, reason


def main() -> None:
    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    if not videos:
        raise SystemExit(f"No MP4 files found in {VIDEO_DIR}")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    failed = 0

    for video_path in videos:
        output_path = AUDIO_DIR / f"{video_path.stem}.mp3"
        success, reason = extract_audio(video_path, output_path)
        if success:
            ok += 1
        else:
            failed += 1
            print(f"{video_path.stem}: failed: {reason}")

    print(f"done: {ok} ok, {failed} failed")


if __name__ == "__main__":
    main()
