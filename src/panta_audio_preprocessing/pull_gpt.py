from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import argparse

MODEL_NAME = "asi/gpt-fr-cased-small"


def download_model(save_path: str):
    save_path = Path(save_path).resolve()
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading model '{MODEL_NAME}' to {save_path}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    tokenizer.save_pretrained(save_path)
    model.save_pretrained(save_path)
    print(f"Model saved to {save_path}")


if __name__ == '__main__':
    download_model("gpt-fr-cased-small")