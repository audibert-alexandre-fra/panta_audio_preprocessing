# 🎙️ panta_audio_preprocessing

> A modular audio processing pipeline combining VAD, speaker diarization, transcription, and music detection — with persistent database storage.

---

## 📦 Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Sync project dependencies
uv sync

# Install the project in editable mode
uv pip install -e .

# Manual install — required due to package manager conflict
uv pip install 'nemo-toolkit[all]'
```

> **Note:** `nemo-toolkit` must be installed manually because of a known incompatibility with the automatic dependency resolver.

---

## 🔄 Pipeline Overview

The pipeline processes raw audio files through the following stages, in order:

```
Input Audio
    │
    ▼
┌─────────────────────────────┐
│  1. VAD                     │  silero
│     Voice Activity Detection│
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  2. Diarization             │  pyannote
│     Speaker segmentation    │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  3. Transcription           │  openai/whisper-large-v3-turbo
│                             │  nvidia/canary-1b-v2
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  4. Music Detection         │  ina-foss/ssl-music-detection-music2vec
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  5. Storage                 │  Database + file output
└─────────────────────────────┘
```

---

## 🧩 Components

### 1. Voice Activity Detection — `silero`
Detects speech segments in the audio stream, filtering out silence and background noise before further processing.

### 2. Speaker Diarization — `pyannote`
Identifies and segments individual speakers, answering *"who spoke when?"*

### 3. Transcription
Dual-model transcription strategy:
- **[`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo)** — Fast, general-purpose multilingual ASR
- **[`nvidia/canary-1b-v2`](https://huggingface.co/nvidia/canary-1b-v2)** — High-accuracy model, especially suited for noisy or technical speech

### 4. Music Detection — `ina-foss/ssl-music-detection-music2vec`
Detects and segments music passages within the audio using self-supervised learning on audio representations.

### 5. Storage
Processed results (transcriptions, diarization segments, music timestamps) are persisted to a local database with associated output files.

---

## 🛠️ Requirements

- Python ≥ 3.10
- `uv` package manager
- GPU recommended for transcription and diarization models

---