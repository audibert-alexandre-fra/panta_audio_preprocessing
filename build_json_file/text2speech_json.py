from pathlib import Path
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.export.task_filter import TTS_PROFILE, select_segments
import json
import os
import re
import unicodedata
import random
import argparse


def normalize_text(text: str) -> str:
    """Normalize text for ASR.

    Args:
        text (str): text as input

    Returns:
        str: normalized text
    """
    text = text.lower()  # 1. lowercase
    text = ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )  # 2. remove accents / diacritics
    text = re.sub(r"[^\w\s.!?]", "", text)  # 3. remove special characters
    text = re.sub(r"\s+", " ", text).strip()  # 4. normalize whitespace
    return text


def process_dataset(path_db: str):
    print("PATH TO process:", path_db)
    path_to_data = Path(path_db).resolve()
    db = PantaDB(path_db)

    segments = select_segments(db, TTS_PROFILE)
    all_output = []
    all_duration = 0

    for segment in segments:
        rand_1, rand_2 = random.random(), random.random()

        if rand_1 < 0.5 and segment.transcription_whisper:
            transcription = segment.transcription_whisper
        else:
            transcription = segment.transcription_canary

        if rand_2 < 0.1:
            transcription = normalize_text(transcription)

        all_duration += segment.duration
        all_output.append(
            {
                "speech_path": str(path_to_data.parent / segment.name_file),
                "text": transcription,
            }
        )

    print(f"Total duration: {all_duration / 3600:.2f}h")
    print("nb file: ", len(all_output))

    output_path = path_to_data.parent / "text2speech.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_output, f, indent=4, ensure_ascii=False)

    print(f"Output saved to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Process audio dataset and generate a text2speech JSON file."
    )
    parser.add_argument(
        "path_db",
        type=str,
        help="Path to the .db file to process."
    )
    args = parser.parse_args()
    process_dataset(args.path_db)