# AudioMind API service

This FastAPI service is the public upload/job API. It intentionally remains lightweight on Render Free and keeps Faster-Whisper as a fallback engine.

## Optional high-accuracy Qwen GPU engine

The separate Qwen worker is in `../qwen`. To enable it, configure these variables on this Render service:

- `QWEN_ASR_URL`: HTTPS base URL of the running Qwen GPU worker.
- `QWEN_ASR_API_KEY`: a long random secret matching `QWEN_API_TOKEN` on the worker.
- `QWEN_ASR_TIMEOUT_SECONDS`: optional; defaults to 900.

Set `QWEN_API_TOKEN` only on the GPU worker. Never put either token in the website environment, public repository, or mobile app.

When Qwen is configured, automatic detection and supported manually selected languages use Qwen3-ASR-1.7B for speech/music transcription. Translation requests and manually selected languages outside Qwen's 30-language catalog use the existing Whisper fallback. A failed Qwen request is shown as a failed analysis; the API does not silently claim a low-resource fallback is a high-quality Qwen result.

Check `/health` after configuration. It reports `qwen_configured: true` only when the worker URL is set. This confirms configuration, not a successful model load; check the GPU worker `/health` and perform a real sample transcription as a final smoke test.

The Render Free API service cannot host the 1.7B model reliably. Deploy the worker separately on an NVIDIA GPU, then add the two service-side secrets in Render's Environment settings.
