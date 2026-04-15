import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.pipeline.pipeline import normalize_text
import matplotlib.pyplot as plt
import shutil
import os
wer_metric = evaluate.load("/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface/modules/evaluate_modules/metrics/evaluate-metric--wer/e41eaa77ca7152430cd94704de20946c1b004b5b488ab5d20b26fb81c6c15506/wer.py")


with open("/lustre/fsn1/projects/rech/oou/uid39ok/train/train.json", "r", encoding="utf-8") as fichier:
    data = json.load(fichier)
new_dict = {}

for value in data.values():
    new_dict['/'.join(value["path"].split("/")[2:])] = value["trans"]

db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/train/audio_processed.db")
dict_build = db.get_all_files_unique_transcribe()

all_score = []
for index, key in enumerate(dict_build):
    score = wer_metric.compute(predictions=[normalize_text(dict_build[key][0])], references=[normalize_text(new_dict[key])])
    all_score.append(score)
    # shutil.copy(os.path.join("/lustre/fsn1/projects/rech/oou/uid39ok/train", dict_build[key][1]), ".")
    # print(f"================== {key}: {all_score[-1]} ==================")
    # print(dict_build[key][0])
    # print(new_dict[key])
    if index > 10000:
        break

print("mean score", sum(all_score) / len(all_score))
plt.figure(figsize=(10, 10))
plt.xlim(left=0, right=1)  # borne max à 1
plt.hist(all_score, bins=1000)
plt.savefig("score.png")

