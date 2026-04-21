import sqlite3
from panta_audio_preprocessing.bdd.bdd import PantaDB
import json
import os
import evaluate
import re
import unicodedata
print("MLS dataset Speech2text")


def normalize_text(text: str) -> str:
    """ Normalize text for Asr

    Args:
        text (str): text as input

    Returns:
        str: return text
    """
    text = text.lower() # 1. lowercase
    text = ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )# 2. remove accents / diacritics
    text = re.sub(r"[^\w\s]", " ", text) # 3. remove punctuation
    text = re.sub(r"\s+", " ", text).strip()# 4. normalize whitespace
    words = text.split()
    words = [w[:-1] if w.endswith('s') else w for w in words]# 5. remove trailing 's' (plural normalization)
    return " ".join(words)


wer_metric = evaluate.load("/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface/modules/evaluate_modules/metrics/evaluate-metric--wer/e41eaa77ca7152430cd94704de20946c1b004b5b488ab5d20b26fb81c6c15506/wer.py")
db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/audio_processed.db")
# Read data from our bdd
data = db.conn.execute("""
            SELECT name_file, duration, transcription_whisper FROM segments
            WHERE music_detection = 1
            AND score_transcription < 0.1
""").fetchall()


transcription = [d[2] for d in data]
duration = [d[1] for d in data]
data_path = [d[0] for d in data]
print("MLS dataset: speech2text duration, ", sum(duration) / 3600)

with open("/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/transcribe.json", "r") as f:
    data_ground_true = json.load(f)

build_dict_ground_true = {}
for data in data_ground_true:
    build_dict_ground_true[data["audio_path"]] =  data['text']


all_output = []
all_duration = 0
for transcripts, singe_path, d in zip(transcription, data_path, duration):
    true_transcription = build_dict_ground_true[singe_path]
    true_transcription_normalize = normalize_text(true_transcription)
    whisper_normalize = normalize_text(transcripts)
    score_compute = wer_metric.compute(predictions=[true_transcription_normalize], references=[whisper_normalize])
    if score_compute < 0.1:
        all_duration += d
        all_output.append(
            {
                "speech_path": os.path.join("/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/", singe_path),
                "text": build_dict_ground_true[singe_path]
            }    
        )
    else:
        print(f"======={score_compute}=======")
        print(transcripts)
        print(true_transcription)
print(all_duration/3600)
print("nb file: ", len(all_output))
with open("mls_dataset_speech2text.json", "w", encoding="utf-8") as f:
    json.dump(
        all_output,
        f,
        indent=4,
        ensure_ascii=False
    )
