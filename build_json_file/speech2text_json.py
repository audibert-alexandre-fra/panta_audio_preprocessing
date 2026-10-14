from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.export.task_filter import STT_PROFILE, select_segments
import json
import argparse
import torch

THRESHOLD = 300
MIN_WORDS_FOR_PERPLEXITY = 4 # perplexity is meaningless on very short texts ("oui", "d'accord")
path_to_model = str(Path(__file__).resolve().parent.parent / "src" / "panta_audio_preprocessing" / "pre_trained_weights" / "gpt-fr-cased-small")
tokenizer = AutoTokenizer.from_pretrained(path_to_model)
model = AutoModelForCausalLM.from_pretrained(path_to_model)
model.eval()

def perplexity(text: str) -> float:
    """Plus la perplexité est basse, meilleure est la qualité du texte."""
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        loss = model(**inputs, labels=inputs["input_ids"]).loss
    return torch.exp(loss).item()

def process_dataset(path_db: str):
    print("PATH TO process:", path_db)
    path_to_data = Path(path_db).resolve()
    db = PantaDB(path_db)

    segments = select_segments(db, STT_PROFILE)

    all_output = []
    all_duration = 0

    for segment in segments:
        transcription_c = segment.transcription_canary
        if len(transcription_c.split()) >= MIN_WORDS_FOR_PERPLEXITY and perplexity(transcription_c) >= THRESHOLD:
            continue
        all_duration += segment.duration
        all_output.append(
            {
                "speech_path": str(path_to_data.parent / segment.name_file),
                "text": transcription_c,
            }
        )

    print(f"Total duration: {all_duration / 3600:.2f}h")
    print("nb file: ", len(all_output))

    output_path = path_to_data.parent / "speech2text.json"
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