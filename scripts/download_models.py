"""Download every pre-trained model the pipeline needs into
``src/panta_audio_preprocessing/pre_trained_weights``.

The pipeline only loads weights from this folder (no download at run time),
so run this script once on a machine with internet access, then copy the
folder to the compute cluster if needed.

Usage:
    python scripts/download_models.py               # every model
    python scripts/download_models.py whisper vad   # only some of them

pyannote/speaker-diarization-community-1 is gated: accept its conditions on
Hugging Face and log in first (``huggingface-cli login`` or ``HF_TOKEN``).
"""
import argparse
import importlib.resources
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "src" / "panta_audio_preprocessing" / "pre_trained_weights"

# Snapshot hard-coded in speaker_segmentation/speaker_segmentation.py
PYANNOTE_REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"


def download_vad() -> None:
    """silero VAD: the TorchScript model shipped with the silero-vad package."""
    target = WEIGHTS_DIR / "silero"
    target.mkdir(parents=True, exist_ok=True)
    data = importlib.resources.files("silero_vad") / "data"
    for name in ("silero_vad.jit", "silero_vad.pt"):
        src = data / name
        if src.is_file():
            with importlib.resources.as_file(src) as path:
                shutil.copy(path, target / name)


def download_diarization() -> None:
    """pyannote diarization, stored in the Hugging Face cache layout."""
    snapshot_download(
        "pyannote/speaker-diarization-community-1",
        revision=PYANNOTE_REVISION,
        cache_dir=WEIGHTS_DIR / "pyannote_sd",
    )


def download_whisper() -> None:
    snapshot_download("openai/whisper-large-v3-turbo", local_dir=WEIGHTS_DIR / "whisper_local")


def download_canary() -> None:
    hf_hub_download("nvidia/canary-1b-v2", "canary-1b-v2.nemo", local_dir=WEIGHTS_DIR)


def download_music() -> None:
    snapshot_download(
        "ina-foss/ssl-music-detection-music2vec",
        local_dir=WEIGHTS_DIR / "ssl-music-detection-music2vec",
    )


def download_gpt() -> None:
    """French GPT, only used by the dataset building scripts (not the pipeline)."""
    snapshot_download("asi/gpt-fr-cased-small", local_dir=WEIGHTS_DIR / "gpt-fr-cased-small")


MODELS = {
    "vad": download_vad,
    "diarization": download_diarization,
    "whisper": download_whisper,
    "canary": download_canary,
    "music": download_music,
    "gpt": download_gpt,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help=f"models to download among {list(MODELS)} (default: all)")
    args = parser.parse_args()
    unknown = set(args.models) - set(MODELS)
    if unknown:
        parser.error(f"unknown model(s): {sorted(unknown)}, choose among {list(MODELS)}")
    for name in args.models or MODELS:
        print(f"Downloading {name} into {WEIGHTS_DIR} ...")
        MODELS[name]()
    print("Done.")
