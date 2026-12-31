# AudioMind Qwen GPU Engine

This is the high-accuracy music transcription worker used by the AudioMind API.

## Models

- Qwen/Qwen3-ASR-1.7B — primary multilingual speech, singing and music-with-background-music recognition.
- Qwen/Qwen3-ForcedAligner-0.6B — word/character timestamps for the 11 languages supported by the aligner.

The worker splits music into short independent windows so each verse gets a fresh language decision. This helps tracks that switch between supported languages. Word timings are returned only when the aligner produces them; unsupported languages still receive transcript segments without fabricated word timestamps.

## GPU deployment

Use an NVIDIA GPU with 24 GB VRAM (recommended: NVIDIA L4). Build this directory as a Docker image and run one worker process:

    docker build -t audiomind-qwen services/qwen
    docker run --gpus all -p 8000:8000 \
      -e QWEN_API_TOKEN="replace-with-a-long-random-secret" \
      -e MAX_UPLOAD_MB=200 \
      audiomind-qwen

The first inference downloads both model checkpoints from Hugging Face. Keep a persistent volume mounted at /models to avoid downloading weights after every restart.

## Connect the existing API

Set these environment variables on the existing Render API service:

- QWEN_ASR_URL — base URL of this worker, for example https://your-gpu-worker.example.com.
- QWEN_ASR_API_KEY — the same secret used for QWEN_API_TOKEN on the GPU worker.
- QWEN_ASR_TIMEOUT_SECONDS=900.

When connected, AudioMind uses Qwen3-ASR for supported languages and transcription. Translation requests and manually selected languages outside Qwen's language list retain the existing Whisper path. A Qwen service error is shown rather than silently pretending the low-resource Whisper fallback produced the high-quality result.

## Security and operating cost

Keep both secrets private. Do not put the GPU token in the web app or commit it to Git. Restrict the worker to HTTPS and, where possible, allow requests only from the API service.

A dedicated GPU endpoint has an ongoing cost while running. Hugging Face Inference Endpoints currently lists an AWS NVIDIA L4 24 GB instance at $0.80/hour (billing per minute); check the provider's live pricing and stop the endpoint when it is not needed. This repository does not create a paid GPU resource automatically.
