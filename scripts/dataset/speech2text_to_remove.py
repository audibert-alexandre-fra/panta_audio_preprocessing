from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from panta_audio_preprocessing.bdd.bdd import PantaDB
import json
import argparse
import torch


def process_dataset(path_db: str):
    print("PATH TO process:", path_db)
    path_to_data = Path(path_db).resolve()
    db = PantaDB(path_db)

    # Read data from our bdd
    data = db.conn.execute("""
        SELECT name_file, duration, transcription_canary
        FROM segments
        WHERE score_transcription < 0.05
    """).fetchall()

    transcription_canary = [d[2] for d in data]
    duration = [d[1] for d in data]
    data_path = [d[0] for d in data]

    print(f"Total duration au debut: {sum(duration) / 3600:.2f}h")

    all_output = []
    all_duration = 0

    for transcription_c, single_path, d in zip(transcription_canary, data_path, duration):
        all_duration += d
        all_output.append(
            {
                "speech_path": str(path_to_data.parent / single_path),
                "text": transcription_c,
            }
        )

    print(f"Total duration: {all_duration / 3600:.2f}h")
    print("nb file: ", len(all_output))

    output_path = path_to_data.parent / "speech2text_long_ft.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_output, f, indent=4, ensure_ascii=False)

    print(f"Output saved to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Process audio dataset and generate a speech2text JSON file."
    )
    parser.add_argument(
        "path_db",
        type=str,
        help="Path to the .db file to process."
    )
    args = parser.parse_args()
    process_dataset(args.path_db)