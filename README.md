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

## 🧠 Pre-trained models

The pipeline loads **every model locally** from
`src/panta_audio_preprocessing/pre_trained_weights/` (nothing is downloaded at run time, which is
required on clusters without internet access such as Jean Zay). This folder is git-ignored, so it
must be filled once:

```bash
# pyannote is gated: accept its conditions on Hugging Face, then log in
huggingface-cli login

# Download everything (≈ 10 GB)
uv run python scripts/download_models.py

# ...or only some models
uv run python scripts/download_models.py whisper canary
```

Expected layout:

| Key | Model | Folder / file in `pre_trained_weights/` | Used by |
|---|---|---|---|
| `vad` | [silero-vad](https://github.com/snakers4/silero-vad) (copied from the `silero-vad` pip package) | `silero/silero_vad.jit` | `vad/vad.py` |
| `diarization` | [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) (gated) | `pyannote_sd/models--pyannote--speaker-diarization-community-1/snapshots/3533c8cf…/` | `speaker_segmentation/speaker_segmentation.py` |
| `whisper` | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | `whisper_local/` | `transcriber/french_transcriber.py` |
| `canary` | [`nvidia/canary-1b-v2`](https://huggingface.co/nvidia/canary-1b-v2) | `canary-1b-v2.nemo` | `transcriber/transcriber_canary.py` |
| `music` | [`ina-foss/ssl-music-detection-music2vec`](https://huggingface.co/ina-foss/ssl-music-detection-music2vec) | `ssl-music-detection-music2vec/` | `filter/music_filter.py` |
| `gpt` | [`asi/gpt-fr-cased-small`](https://huggingface.co/asi/gpt-fr-cased-small) (optional) | `gpt-fr-cased-small/` | dataset building scripts only (perplexity filtering) |

> **Note:** the diarization snapshot hash is hard-coded in `speaker_segmentation.py`; the download
> script pins the same revision. The WER metric (`evaluate`) must also be in the Hugging Face cache
> when running offline.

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
Processed results (transcriptions, diarization segments, music timestamps) are persisted to a local SQLite database (`<input>_processed.db`) with the audio segments written next to it (`<input>_processed/`).

---

## 🚀 Usage

```bash
# Process a tar archive of audio files
uv run python process.py --tar_path my_audios.tar [--sub_folder a b]
```

Segmentation is global (see `constant.py`); task-specific selection (speech-to-text,
text-to-speech, …) is done at export time with `export/task_filter.py`.

---

## 📁 Repository layout

```
src/panta_audio_preprocessing/   # the library (vad, diarization, transcriber, filter, bdd, export, pipeline)
process.py                       # entry point: run the pipeline on a tar archive
scripts/download_models.py       # download pre-trained weights
scripts/dataset/                 # one-off scripts to build fine-tuning datasets from the DB
scripts/jean_zay/                # cluster helpers (job launcher, offline WER check, JSON export)
build_json_file/, data/*.py      # dataset JSON builders and statistics
tests/                           # pytest suite
```

Data, archives (`*.tar`), databases (`*.db`) and weights are git-ignored.

---

## 🛠️ Requirements

- Python 3.11
- `uv` package manager
- GPU recommended for transcription and diarization models

---