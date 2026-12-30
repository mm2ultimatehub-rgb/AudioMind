# AudioMind

**Listen. Understand. Transcribe.** AudioMind is a hybrid audio transcription workspace for web and Android. The apps send recordings to a self-hosted FastAPI service powered by faster-whisper, then show segment and word-level timestamps that can be selected to seek through audio.

## Structure
- `apps/web` — React + TypeScript + Vite
- `apps/mobile` — Expo + React Native
- `services/api` — FastAPI + faster-whisper + FFmpeg

## Run API locally
Requires Python 3.10+ and FFmpeg on PATH.
```bash
cd services/api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
The first request downloads the Whisper model. `small` is the default; use `base` to reduce resource usage or `medium` / `large-v3` for potentially higher accuracy with higher memory/compute costs. CPU works but can be slow.

Health: `/health`. Interactive API docs: `/docs`.

## Run web
```bash
cd apps/web
cp .env.example .env
npm install
npm run dev
```
Set `VITE_API_URL` to the API base URL. Production bundle: `npm run build`, publish `apps/web/dist`.

## Run Android
```bash
cd apps/mobile
npm install
npx expo start
```
Set `EXPO_PUBLIC_API_URL` to a reachable API URL. On a physical phone, use your computer's LAN IP for local development or the deployed HTTPS API URL; `10.0.2.2` is the Android emulator host alias.

## API
`POST /api/transcribe` accepts multipart fields: `file` (required), `language` (`auto`, `tr`, `az`, `en`, `ru`, etc.), `task` (`transcribe` or `translate`), `mode` (`speech` or `music`). Each segment includes `start`, `end`, `text`, and `words`; each word has its own start/end seconds.

## Deploy
The repository contains a Render Docker Blueprint at `render.yaml`. Review the service plan and expected cost before applying it. Whisper needs meaningful memory and CPU; a small free container may be too limited or slow for the `small` model. Configure API URLs in both apps after deployment.

Android preview APK:
```bash
cd apps/mobile
npx eas-cli@latest build --platform android --profile preview
```

## Accuracy and privacy
Whisper transcribes audible speech and singing; it is not a guaranteed lyric detector and does not identify songs by title or artist. Instrumental audio has no lyrics to recover. Word timestamps are model estimates and may drift with music, backing vocals, overlapping voices, noise or low-quality recordings.

Uploads are processed in a temporary file and deleted after each request; transcripts are not persisted. Before public use, configure explicit `CORS_ORIGINS`, authentication, rate limits, request/time limits and a privacy notice. Default upload cap: 200 MB.
