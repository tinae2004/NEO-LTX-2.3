# African AI Stories: free local English audio

English is the default narration/dialogue language for new global-facing stories.
The English voice stage uses **Kokoro-82M through Kokoro-ONNX**. Inference runs
locally on CPU or GPU; NEO does not call OpenAI, ElevenLabs, or another paid
speech API, and no API key is required.

The model is downloaded from the public upstream release on first run and
cached locally. Keep the model files in the cache rather than committing the
large binary weights into this repository.

## Run from GitHub Actions on a phone

1. Open the [Free local English TTS smoke test](https://github.com/tinae2004/NEO-LTX-2.3/actions/workflows/english-tts-smoke-test.yml).
2. Tap **Run workflow**.
3. Keep the sample dialogue or enter your own short line.
4. Pick a voice (start with af_heart) and speed (1.0).
5. Run the workflow. When it succeeds, open the run and download the
   neo-free-english-tts-sample artifact. It contains a WAV file.

No OPENAI_API_KEY or SHONA_API_KEY secret is used by this English workflow.
The workflow downloads the model once for that runner, generates speech on
the runner's CPU, and uploads the WAV. GitHub Actions usage is subject to the
repository/account's included minutes and usage limits; a paid runner is not
required by this workflow.

## Local usage

Install the pinned dependencies:

    python -m pip install -r requirements-english-audio.txt

Generate a voice track:

    python scripts/english_story_audio.py \
      --text "The last rain is coming. We must save our village." \
      --voice af_heart \
      --speed 1.0 \
      --output english_story_sample.wav

On the first run, the two Kokoro model files are downloaded into
~/.cache/neo-kokoro (or the folder named by NEO_TTS_CACHE_DIR). Later runs
reuse the cached files. You can also supply existing files with --model-path
and --voices-path.

## Voices

The adapter defaults to af_heart. Other tested-in-workflow choices include
af_bella, af_nicole, af_sarah, am_fenrir, am_michael, and am_puck.
These are preset English voices from the Kokoro voice pack. Results can vary
by line and pronunciation, so listen to the sample before batch production.
Use scene-sized narration chunks for long stories rather than one enormous
request. The voice list and model card are maintained upstream:
https://huggingface.co/hexgrad/Kokoro-82M

## Licensing and honest cost boundaries

The Kokoro-82M model weights are published under Apache-2.0. The
kokoro-onnx inference package is MIT-licensed. Review upstream notices and
model terms before distributing weights or building a commercial release.

This removes per-character hosted TTS API charges, but it does not make every
part of video production free. Model downloads use internet data, and inference
uses CPU/GPU compute. If NEO runs TTS on an already available local or included
runner, there is no separate TTS API bill. Renting a GPU or exceeding an
Actions quota can still cost money.

## Shona remains preserved

The existing scripts/african_story_audio.py file and its MuseTalk lip-sync
logic are unchanged. That script currently calls the configured Shona Studio
endpoint when SHONA_API_KEY is supplied, so the Shona route is not yet a
zero-cost local route. This change makes English local/API-free without
silently replacing or damaging the existing Shona implementation.

## Scope

This adapter generates WAV narration/audio only. It does not by itself write
stories, render video, generate subtitles, or run lip-sync. The existing
Hunyuan/LTX generation path is left untouched. AI-generated voices should be
disclosed to viewers/listeners.
