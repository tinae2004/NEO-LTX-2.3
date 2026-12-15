#!/usr/bin/env python3
"""English-first TTS adapter for NEO African AI Stories.

This is an optional audio stage. It does not import or modify Hunyuan/LTX.
The provider/model are configurable so the backend can be migrated without
changing story-generation code.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests

DEFAULT_API_URL = "https://api.openai.com/v1/audio/speech"
DEFAULT_MODEL = "gpt-4o-mini-tts"
DEFAULT_VOICE = "marin"
DEFAULT_INSTRUCTIONS = (
    "Speak clearly in natural, warm, expressive English suitable for an "
    "African cinematic story. Use a measured pace and pronounce names carefully."
)


class EnglishTtsError(RuntimeError):
    """Raised when the English speech provider fails or returns invalid audio."""


def generate_english_tts(
    text: str,
    output_path: Path,
    *,
    api_key: str,
    voice: str = DEFAULT_VOICE,
    model: str = DEFAULT_MODEL,
    instructions: str = DEFAULT_INSTRUCTIONS,
    base_url: str = DEFAULT_API_URL,
    timeout_seconds: int = 180,
) -> Path:
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("English dialogue cannot be empty.")
    if len(clean_text) > 4096:
        raise ValueError("Dialogue is too long for this smoke-test adapter (max 4096 characters).")
    if not api_key.strip():
        raise ValueError("OPENAI_API_KEY is required for English TTS.")
    if not voice.strip() or not model.strip():
        raise ValueError("TTS voice and model must not be empty.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    payload = {
        "model": model.strip(),
        "voice": voice.strip(),
        "input": clean_text,
        "instructions": instructions,
        "response_format": "mp3",
    }
    try:
        response = requests.post(
            base_url,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            json=payload,
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise EnglishTtsError(f"English TTS request failed: {exc}") from exc

    if not response.ok:
        detail = response.text[:500] if response.text else "No error details returned."
        raise EnglishTtsError(
            f"English TTS returned HTTP {response.status_code}: {detail}"
        )

    content_type = response.headers.get("Content-Type", "").lower()
    audio = response.content
    # MP3 files commonly begin with an ID3 tag or an MPEG audio frame sync.
    looks_like_mp3 = audio.startswith(b"ID3") or (
        len(audio) >= 2 and audio[0] == 0xFF and (audio[1] & 0xE0) == 0xE0
    )
    if "audio" not in content_type and not looks_like_mp3:
        raise EnglishTtsError(
            "Provider response was not audio/MP3. "
            f"Content-Type={content_type or 'missing'}"
        )
    if len(audio) < 128:
        raise EnglishTtsError("Provider returned an empty or truncated MP3.")

    target = output_path.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(audio)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an English MP3 voice track for an African AI Story."
    )
    parser.add_argument("--text", required=True, help="Exact English dialogue/narration.")
    parser.add_argument("--output", type=Path, required=True, help="Output MP3 path.")
    parser.add_argument("--voice", default=os.getenv("ENGLISH_TTS_VOICE", DEFAULT_VOICE))
    parser.add_argument("--model", default=os.getenv("ENGLISH_TTS_MODEL", DEFAULT_MODEL))
    parser.add_argument("--timeout", type=int, default=180)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = generate_english_tts(
            args.text,
            args.output,
            api_key=os.getenv("OPENAI_API_KEY", ""),
            voice=args.voice,
            model=args.model,
            timeout_seconds=args.timeout,
        )
    except (EnglishTtsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"ENGLISH_AUDIO_READY={result}", flush=True)
    print("AI-generated voice: disclose this to viewers/listeners.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
