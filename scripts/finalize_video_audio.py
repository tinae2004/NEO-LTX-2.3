#!/usr/bin/env python3
"""Mux a prepared Shona WAV onto a generated NEO video and verify the final MP4."""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
from pathlib import Path


def probe(path: Path) -> dict:
    command = [
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,size:stream=codec_type,codec_name,duration",
        "-of", "json", str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    return json.loads(result.stdout)


def mux(video: Path, audio: Path, output: Path) -> dict:
    video, audio, output = video.resolve(), audio.resolve(), output.resolve()
    if not video.is_file() or video.stat().st_size == 0:
        raise FileNotFoundError(f"Generated video is missing or empty: {video}")
    if not audio.is_file() or audio.stat().st_size < 44:
        raise FileNotFoundError(f"Prepared WAV is missing or empty: {audio}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required for final media assembly.")
    output.parent.mkdir(parents=True, exist_ok=True)
    before = probe(video)
    if not any(s.get("codec_type") == "video" for s in before.get("streams", [])):
        raise RuntimeError("Input MP4 contains no video stream.")
    command = [
        "ffmpeg", "-y", "-i", str(video), "-i", str(audio),
        "-filter_complex", "[1:a]apad[a]",
        "-map", "0:v:0", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=900)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("FFmpeg did not create a non-empty final MP4.")
    after = probe(output)
    stream_types = [s.get("codec_type") for s in after.get("streams", [])]
    if "video" not in stream_types or "audio" not in stream_types:
        raise RuntimeError(f"Final MP4 must contain video and audio streams; got {stream_types}.")
    manifest = {
        "status": "verified",
        "input_video": str(video),
        "input_audio": str(audio),
        "output_video": str(output),
        "output_bytes": output.stat().st_size,
        "input_video_probe": before,
        "final_probe": after,
        "audio_method": "Free Piper English TTS WAV muxed as AAC; no lip-sync claim",
    }
    output.with_suffix(".validation.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = mux(args.video, args.audio, args.output)
    print("FINAL_MEDIA_VERIFIED=" + str(args.output.resolve()), flush=True)
    print("FINAL_MEDIA_BYTES=" + str(result["output_bytes"]), flush=True)
    print("FINAL_MEDIA_STREAMS=video,audio", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
