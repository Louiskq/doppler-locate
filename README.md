# geo-locator (`doppler-locate`)

Estimate where an audio/video recording was made by matching the Doppler curves of passing
aircraft heard in it against historical ADS-B flight tracks.

Status: **Stage 1 of 7** (audio extraction and spectrogram).

## Quick start
```bash
uv sync
uv run doppler-locate spectrogram recording.mp4 -o out/ --duration 600
uv run pytest
```
