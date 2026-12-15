# African AI Stories: free local English audio

English is the default narration/dialogue language for new global-facing stories.
The English voice stage uses **Kokoro-82M through Kokoro-ONNX**. Inference runs
locally on CPU or GPU; NEO does not call OpenAI, ElevenLabs, or another paid
speech API, and no API key is required.

The model is downloaded from the public upstream release on first use and
cached locally. Keep the model files in the cache rather than committing the
large binary weights into this repository.

## Generate an English voice sample

Open the [Free local English TTS smoke test](https://github.com/tinae2004/NEO-LTX-2.3/actions/workflows/english-tts-smoke-test.yml),
tap **Run workflow**, choose dialogue/voice/speed, and download the
neo-free-english-tts-sample artifact when it completes. This does not need
OPENAI_API_KEY.

## Full video + English speech + lip-sync

The new orchestration command connects the local Kokoro voice generator to
the existing MuseTalk 1.5 runner. It creates the WAV, passes the WAV and
input Hunyuan/LTX MP4 to MuseTalk, then muxes the same generated English WAV
into the final MP4. Temporary generated WAV files are deleted after success
or failure; a WAV supplied with --audio is never deleted.

Example with narration text:

    python -m pip install -r requirements-english-audio.txt
    python scripts/english_story_pipeline.py       --video hunyuan-output/hunyuan_t2v.mp4       --text "The village is waking. The last rain is coming."       --voice af_heart       --speed 1.0       --musetalk-dir /opt/MuseTalk       --musetalk-python /opt/musetalk-venv/bin/python       --output african_story_english_lipsynced.mp4

Example with an already generated WAV:

    python scripts/english_story_pipeline.py       --video hunyuan-output/hunyuan_t2v.mp4       --audio english_story_sample.wav       --musetalk-dir /opt/MuseTalk       --musetalk-python /opt/musetalk-venv/bin/python       --output african_story_english_lipsynced.mp4

The MuseTalk checkout must already be prepared and contain
scripts/inference.py, models/musetalkV15/unet.pth, and
models/musetalkV15/musetalk.json. ffmpeg and the selected MuseTalk Python
environment must be installed. This repository does not silently install
MuseTalk or download its weights during an ordinary story run, because that
would add large downloads, environment conflicts, and GPU costs.

## Run the offline integration tests

Open the [English TTS to MuseTalk pipeline tests](https://github.com/tinae2004/NEO-LTX-2.3/actions/workflows/english-pipeline-tests.yml)
and tap **Run workflow**. These tests mock TTS and MuseTalk; they verify the
orchestration contract without a GPU, paid API, or model downloads. They do
not claim that a real lip-sync render has completed.

## Voices

The adapter defaults to af_heart. Other available preset voices include
af_bella, af_nicole, af_sarah, am_fenrir, am_michael, and am_puck.
Results vary by line and pronunciation, so listen before batch production.
Use scene-sized narration chunks for long stories rather than one enormous
request. The voice list and model card are maintained upstream:
https://huggingface.co/hexgrad/Kokoro-82M

## Licensing and honest cost boundaries

The Kokoro-82M model weights are published under Apache-2.0. The
kokoro-onnx inference package is MIT-licensed. Review upstream notices and
model terms before distributing weights or building a commercial release.

This removes per-character hosted TTS API charges, but it does not make every
part of video production free. Model downloads use internet data; inference
uses CPU/GPU compute; MuseTalk lip-sync requires a prepared environment and
GPU resources for practical speed. Renting a GPU or exceeding a GitHub Actions
quota can cost money.

## Shona remains preserved

The existing scripts/african_story_audio.py file and its MuseTalk lip-sync
logic are unchanged. Its Shona TTS route still uses the configured Shona
Studio endpoint when SHONA_API_KEY is supplied. The new English pipeline
reuses only its run_musetalk function; it does not call Shona TTS or alter
Shona behavior.

## Scope

This English adapter generates narration and connects it to video lip-sync.
It does not yet alter the Hunyuan/LTX generation command to auto-create
English dialogue for every generated video. That should be a separate opt-in
integration after the real MuseTalk environment has been validated.
AI-generated voices should be disclosed to viewers/listeners.
