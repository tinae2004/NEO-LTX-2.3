# African AI Stories: Shona audio + lip-sync (v1)

Optional post-processing for the existing HunyuanVideo 1.5 worker. It does
not modify Hunyuan, LTX-2.3, their checkpoints, or their Python dependencies.

## Pipeline
1. Generate a silent Hunyuan MP4.
2. Generate Shona WAV with Shona Voice Studio, or supply a recorded WAV.
3. Run MuseTalk 1.5 in its own environment.
4. Mux the exact Shona WAV into the generated video with FFmpeg.

The default TTS adapter follows the published Shona Voice Studio portal API:
POST /api/v1/portal/tts with bearer API key and JSON fields text, voice,
format=wav, prepare=true. Set SHONA_TTS_BASE_URL for another compatible
provider. Keep SHONA_API_KEY private and out of source control.

## Generate Shona speech only

    export SHONA_API_KEY="your-provider-key"
    export SHONA_TTS_VOICE="rufaro"
    python scripts/african_story_audio.py \
      --text "Mhoroi, makadii henyu?" \
      --output /workspace/neo-data/outputs/hunyuan/shona_test.wav

Audio-only mode does not require a GPU or MuseTalk.

You can bypass TTS and use a recorded WAV:

    python scripts/african_story_audio.py \
      --audio /workspace/neo-data/outputs/hunyuan/dialogue.wav \
      --output /workspace/neo-data/outputs/hunyuan/test.mp4 \
      --video /workspace/neo-data/outputs/hunyuan/silent_scene.mp4

## Install MuseTalk separately

Use a separate cloud worker or separate virtual environment. Do not install
MuseTalk packages into the NEO_DATA_DIR/venv used by Hunyuan. The upstream
MuseTalk guide recommends Python 3.10, CUDA 11.7/11.8, and PyTorch 2.0.1.
The existing Hunyuan worker checks for PyTorch 2.6+, so sharing its environment
would create a dependency conflict.

On a dedicated Linux GPU worker, follow the upstream environment setup:

    conda create -n MuseTalk python==3.10 -y
    conda activate MuseTalk
    pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
    git clone https://github.com/TMElyralab/MuseTalk.git
    cd MuseTalk
    pip install -r requirements.txt
    pip install --no-cache-dir -U openmim
    mim install mmengine
    mim install "mmcv==2.0.1"
    mim install "mmdet==3.1.0"
    mim install "mmpose==1.1.0"
    sudo apt-get update
    sudo apt-get install -y ffmpeg
    sh ./download_weights.sh

The weight script downloads the MuseTalk 1.5 UNet plus supporting VAE,
Whisper, DWPose, SyncNet and face-parsing assets. These downloads are large;
use persistent storage and do not run them on the Hunyuan worker's environment.

Required checkout layout:
- scripts/inference.py
- models/musetalkV15/unet.pth
- models/musetalkV15/musetalk.json

Install FFmpeg. MuseTalk normal inference uses python -m scripts.inference,
--version v15, and a YAML config with task_0.video_path and task_0.audio_path.
The adapter creates that YAML per job.

Official guide: https://github.com/TMElyralab/MuseTalk

## Lip-sync a Hunyuan scene

    export MUSETALK_DIR="/workspace/neo-data/repos/MuseTalk"
    export MUSETALK_PYTHON="/workspace/neo-data/venvs/musetalk/bin/python"
    export SHONA_API_KEY="your-provider-key"

    python scripts/african_story_audio.py \
      --text "Mhoroi, makadii henyu?" \
      --voice rufaro \
      --seed 42 \
      --video /workspace/neo-data/outputs/hunyuan/silent_scene.mp4 \
      --output /workspace/neo-data/outputs/hunyuan/african_story_test.mp4

Or pass --audio dialogue.wav instead of --text. The script normalizes source
video to 25 fps, invokes MuseTalk 1.5 using the isolated Python executable,
then muxes the original dialogue WAV into the final MP4. Intermediate files
are removed unless --keep-workdir is supplied.

## First test checklist
- Use one front-facing character with a clearly visible mouth.
- Start with one short Shona sentence (3–5 seconds).
- Check pronunciation before lip-sync; lip-sync cannot fix TTS pronunciation.
- Check mouth timing, face stability, audio/video duration, and subtitle timing.
- Shona support is not explicitly certified by MuseTalk upstream. Treat sync
  quality as an experiment and compare another engine if it fails.

## Limitations
- This adapter does not generate subtitles yet.
- TTS is metered; check quota and plan before batch production.
- It does not rent or terminate GPUs. Run MuseTalk on a separately managed
  worker and do not extend Hunyuan rental time without a budget change.
- Confirm commercial rights on the TTS plan before monetized production.
