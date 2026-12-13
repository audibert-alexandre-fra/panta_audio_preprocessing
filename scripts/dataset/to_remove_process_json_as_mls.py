from pathlib import Path
import sqlite3
from panta_audio_preprocessing.bdd.bdd import PantaDB
import json
import os
import evaluate
import re
import unicodedata
print("MLS dataset Speech2text")

current_path = str(Path(__file__).resolve().parent)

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


wer_metric = evaluate.load("wer")
db = PantaDB("data_ft_short_processed.db")
# Read data from our bdd
data = db.conn.execute("""
            SELECT name_file, duration, transcription_whisper FROM segments
            WHERE score_transcription < 0.1
""").fetchall()


transcription = [d[2] for d in data]
duration = [d[1] for d in data]
data_path = [d[0] for d in data]
print("FT dataset dataset: speech2text duration, ", sum(duration) / 3600)

with open("data_ft_processed.json", "r") as f:
    data_ground_true = json.load(f)

build_dict_ground_true = {}
for data in data_ground_true:
    print(data["speech_path"].split("/")[-1])
    build_dict_ground_true[data["speech_path"].split("/")[-1]] =  data['text']


all_output = []
all_duration = 0
for transcripts, singe_path, d in zip(transcription, data_path, duration):
    # try:
    try:
        print(singe_path)
        list_to_merge = singe_path.split("/")[-1].split('_')[:-2]
        final_merge = []
        for element in list_to_merge:
            if element != "":
                final_merge.append(element)
        path = "_".join(final_merge) + ".wav"
        print(path)
        true_transcription = build_dict_ground_true[path]
        true_transcription_normalize = normalize_text(true_transcription)
        whisper_normalize = normalize_text(transcripts)
        score_compute = wer_metric.compute(predictions=[true_transcription_normalize], references=[whisper_normalize])
        print(score_compute, "1")
        if score_compute < 0.05:
            all_duration += d
            all_output.append(
                {
                    "speech_path": os.path.join(current_path, singe_path),
                    "text": transcripts
                }    
            )
    except Exception as e:
        print(singe_path, e)
        print('_'.join(singe_path.split("/")[-1].split('_')[:-2]) + singe_path.split('_')[-1])
        print("======================")
        raise

print(all_duration/3600)
print("nb file: ", len(all_output))
with open("data_ft_final_short.json", "w", encoding="utf-8") as f:
    json.dump(
        all_output,
        f,
        indent=4,
        ensure_ascii=False
    )
