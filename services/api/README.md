# AudioMind API service

This FastAPI service is the public upload/job API. It supports a no-GPU, free-first transcription setup.

## Free high-quality option: Groq Whisper Large v3

Set `GROQ_API_KEY` in the Render API service environment. Create a free GroqCloud account and generate an API key from https://console.groq.com/keys. Do not paste the key into the website, GitHub source code, or a public chat.

When configured, music transcription uses `whisper-large-v3` through Groq's hosted API. Audio is converted to short 90-second sections so language changes can be detected more often; word-level timestamps are requested for Motion Lyrics. Groq currently documents a free plan with per-model limits; the exact limits for the account are shown in the Groq console. Requests that hit a quota or provider error fall back to local Faster-Whisper. Translation continues to use the local Whisper path.

Groq's free API currently documents a 25 MB upload limit and word/segment timestamp support. Audio is split and converted to 16 kHz mono FLAC before upload. This sends the uploaded audio to Groq for processing; do not use this route for recordings you do not want to share with that provider.

Check `/health`: `groq_configured: true` means the server has a key configured; it does not prove that the free quota is currently available. The API must never be upgraded to a paid tier without explicit approval.

## Optional Qwen GPU engine

The separate experimental Qwen worker is in `../qwen`. It requires a separately hosted NVIDIA GPU and is not part of the free configuration. Do not set `QWEN_ASR_URL` unless a GPU worker has been provisioned and approved.

## Local fallback

If `GROQ_API_KEY` is absent or the free quota is exhausted, the API falls back to the configured Faster-Whisper model. On Render Free this should remain a small model to avoid memory exhaustion. This fallback is less accurate for singing than the hosted Large v3 model.
