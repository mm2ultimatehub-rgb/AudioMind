# AudioMind v0.3.0

**Listen. Understand. Transcribe.** AudioMind is a web and Android audio transcription workspace. It sends recordings to a self-hosted FastAPI service powered by faster-whisper and displays segment and word-level timestamps that can be selected to seek through the audio.

## Project layout
- `apps/web` — React + TypeScript + Vite
- `apps/mobile` — Expo SDK 58 + React Native
- `services/api` — FastAPI + faster-whisper + FFmpeg

## Features
- Drag/drop and device file upload; audio playback and timestamp seeking.
- Speech and music/vocal transcription modes.
- Automatic language detection or manual choice (Azerbaijani, Turkish, English, Russian, and other Whisper-supported languages).
- Word-level timestamps, segment timestamps, TXT and SRT export on web.
- English translation mode.
- Temporary upload processing; no permanent transcript history.

## Run the API
Requires Python 3.10+ and FFmpeg on PATH.
```bash
cd services/api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
First transcription downloads the configured Whisper model. `small` is the default. Use `WHISPER_MODEL=base` for lower resource usage, or `medium` / `large-v3` for potentially better accuracy with higher memory and compute demand.

Health: `/health`; interactive API documentation: `/docs`.

## Run the web app
```bash
cd apps/web
cp .env.example .env
npm install
npm run dev
```
Set `VITE_API_URL` to the API base URL. For production, run `npm run build` and publish `apps/web/dist` as a static site.

## Run Android
Install Node.js 22.13+.
```bash
cd apps/mobile
npm install
npx expo start
```
Set `EXPO_PUBLIC_API_URL` to a reachable API URL. On a physical phone, do not use `localhost`: use your computer's LAN IP during local development, or the deployed HTTPS API URL. `10.0.2.2` is the Android emulator alias for the host machine.

## API
`POST /api/transcribe` accepts multipart form fields:
- `file` (required)
- `language` (`auto`, `tr`, `az`, `en`, `ru`, etc.; defaults to auto)
- `task` (`transcribe` or `translate`)
- `mode` (`speech` or `music`)

The response contains `language`, `duration`, `text`, `segments`, and `model`. Each segment contains `start`, `end`, `text`, and `words`; each word includes its own start and end in seconds.

## Deployment
The repository includes a Render Docker Blueprint in `render.yaml`. Review the service plan and any expected cost before applying. Whisper needs meaningful CPU and memory; a low-resource instance can be slow or run out of memory. After API deployment, configure the public HTTPS URL in the web and Android environment variables.

Android preview APK:
```bash
cd apps/mobile
npx eas-cli@latest build --platform android --profile preview
```

## Hosted preview

- Web app: https://audiomind-web.onrender.com
- API health: https://audiomind-api-70a1.onrender.com/health
- API docs: https://audiomind-api-70a1.onrender.com/docs

The hosted API currently uses the Render Free plan and the Whisper `tiny` fallback model to stay within its memory allowance. Free web services can spin down after 15 minutes without traffic and may take about a minute to wake; the first transcription can also take longer while the model initializes.

## Accuracy and privacy
Whisper transcribes audible speech and singing; it is not a guaranteed lyric detector and does not identify songs by title or artist. Instrumental audio has no lyrics to recover. Word timestamps are estimates and may drift with music, backing vocals, overlapping speakers, noise, or low-quality recordings.

Uploads are written to a temporary file and deleted after each request; transcripts are not persisted. Before public use, configure an explicit `CORS_ORIGINS` allowlist, authentication, rate limiting, request/time limits and a privacy notice. Default upload limit: 200 MB.

## Hybrid status
The initial mobile/web MVP uses on-device playback and file handling with remote Whisper inference. A true offline local Whisper model (WASM on web / native local model on Android) is planned as a separate engine integration; it is not yet included in this release.


## High-accuracy music engine (Qwen3-ASR)

AudioMind now contains a separate GPU worker in `services/qwen` built around Qwen3-ASR-1.7B and Qwen3-ForcedAligner-0.6B. Qwen3-ASR supports singing voice and songs with background music across 30 languages; the forced aligner returns word/character timestamps for 11 languages. The worker analyzes short independent song windows so mixed-language verses can receive separate language decisions.

The existing Render API stays lightweight. To activate the new engine, deploy the Docker worker from `services/qwen` on an NVIDIA GPU with 24 GB VRAM, then set `QWEN_ASR_URL` and `QWEN_ASR_API_KEY` on the Render API service. Set the matching `QWEN_API_TOKEN` on the GPU worker. Never put these secrets in the web app or source control. The worker is not automatically provisioned and will incur provider charges while running; see `services/qwen/README.md` before creating a GPU resource.

Automatic language detection and supported manual Qwen languages use the GPU model. Translation requests and manual language selections outside Qwen's supported list continue to use the Whisper fallback. Qwen errors are returned clearly rather than silently presenting a low-resource fallback as a high-quality result.
