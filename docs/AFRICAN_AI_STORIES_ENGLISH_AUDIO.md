# African AI Stories: English-first audio

English is the default narration/dialogue language for new global-facing stories.
The existing Shona adapter remains available as an optional language path.
This audio stage is separate from HunyuanVideo and LTX-2.3: it does not change
their code, weights, Python environments, GPU requirements, or generation flow.

## Quick smoke test (no GPU)

1. Add an API key named `OPENAI_API_KEY` in GitHub:
   Repository Settings -> Secrets and variables -> Actions -> New repository secret.
2. Open Actions -> English TTS smoke test -> Run workflow.
3. Enter a short English line and select a voice. `marin` is the default.
4. After the workflow finishes, open its Artifacts section and download
   `neo-english-tts-sample` to listen to the MP3.

Never paste the API key into a workflow input, source file, commit, or chat.
The workflow does not print the key and does not rent a GPU.

## Local usage

Install the lightweight dependency if it is not already installed:

    python -m pip install requests

Set the key in the environment, then run:

    export OPENAI_API_KEY="your-api-key"
    python scripts/english_story_audio.py \
      --text "The last rain is coming. We must save our village." \
      --voice marin \
      --output english_story_sample.mp3

The provider, model, voice, and request timeout are configurable through
`ENGLISH_TTS_BASE_URL` (future provider adapter work), `ENGLISH_TTS_MODEL`,
`ENGLISH_TTS_VOICE`, and command-line arguments. The current script uses
the OpenAI Speech API URL and model defaults.

## Provider lifecycle warning

OpenAI currently lists `gpt-4o-mini-tts` and the older `tts-1` models as
deprecated, with shutdown scheduled for January 6, 2027. OpenAI points to
`gpt-realtime-2.1-mini` through the Realtime API, but that is not a
drop-in replacement for the file-based Speech API. This adapter is therefore
a short-lived smoke-test integration, not a production lock-in. Before
production, select and test a supported file-based TTS provider or implement
the Realtime migration and verify that it reads story dialogue accurately.

## Production notes

- Treat English as the default for new global-facing story output.
- Keep Shona available for local-language versions and culturally grounded
  dialogue; do not delete the existing Shona script, tests, or workflow.
- The generated voice is AI-generated. Clearly disclose this to viewers/listeners.
- Check current API prices, quotas, and commercial-use terms before batch
  production. A ChatGPT subscription does not include API usage credit.
- This adapter creates audio only. It does not perform lip-sync, subtitles,
  video rendering, or GPU provisioning.
