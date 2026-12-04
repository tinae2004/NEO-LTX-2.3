"""Experimental F5-TTS inference adapter for Shona narration.

This adapter deliberately loads the public checkpoint only at runtime. It does not
bundle model weights or imply that the checkpoint is cleared for commercial service.
"""
from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

MODEL_ID = "multilingual-tts/F5-TTS-OpenBible-Shona"


def validate_tts_inputs(reference_audio: str | Path, reference_text: str, target_text: str) -> None:
    """Validate user inputs before loading the large speech model."""
    audio_path = Path(reference_audio)
    if not audio_path.is_file():
        raise ValueError("Reference audio file does not exist.")
    if not reference_text or not reference_text.strip():
        raise ValueError("Enter the exact transcript of the reference recording.")
    if not target_text or not target_text.strip():
        raise ValueError("Enter the Shona text to narrate.")
    if len(target_text.strip()) > 2000:
        raise ValueError("Keep each narration request at 2,000 characters or fewer.")
    if audio_path.stat().st_size == 0:
        raise ValueError("Reference audio file is empty.")


@lru_cache(maxsize=1)
def _load_shona_model():
    """Load model, config, vocabulary and vocoder once per app process."""
    try:
        import torch
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from huggingface_hub import hf_hub_download
        from hydra.utils import get_class
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise RuntimeError(
            'Install the optional Shona runtime: pip install -e ".[shona-tts]"'
        ) from exc

    checkpoint = hf_hub_download(MODEL_ID, "model_last.pt")
    vocabulary = hf_hub_download(MODEL_ID, "vocab.txt")
    config_path = hf_hub_download(MODEL_ID, "F5-TTS_OpenBible_Shona.yaml")
    config = OmegaConf.load(config_path)
    model_class = get_class(f"f5_tts.model.{config.model.backbone}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)
    model = load_model(
        model_class,
        config.model.arch,
        checkpoint,
        mel_spec_type="vocos",
        vocab_file=vocabulary,
        use_ema=True,
        device=device,
    )
    return model, vocoder, device


def generate_shona_audio(
    reference_audio: str | Path,
    reference_text: str,
    target_text: str,
) -> str:
    """Generate a WAV file using a short, transcribed Shona voice reference."""
    validate_tts_inputs(reference_audio, reference_text, target_text)
    try:
        import soundfile as sf
        from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text
    except ImportError as exc:
        raise RuntimeError(
            'Install the optional Shona runtime: pip install -e ".[shona-tts]"'
        ) from exc

    model, vocoder, device = _load_shona_model()
    processed_audio, processed_text = preprocess_ref_audio_text(
        str(reference_audio), reference_text.strip()
    )
    waveform, sample_rate, _ = infer_process(
        processed_audio,
        processed_text,
        target_text.strip(),
        model,
        vocoder,
        mel_spec_type="vocos",
        device=device,
    )
    output_dir = Path(tempfile.mkdtemp(prefix="neo-shona-"))
    output_path = output_dir / "narration.wav"
    sf.write(output_path, waveform, sample_rate)
    return str(output_path)
