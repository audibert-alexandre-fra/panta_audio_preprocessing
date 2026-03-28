import json
import sqlite3

import evaluate

from panta_audio_preprocessing.bdd.bdd import PantaDB
wer_metric = evaluate.load("/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface/modules/evaluate_modules/metrics/evaluate-metric--wer/e41eaa77ca7152430cd94704de20946c1b004b5b488ab5d20b26fb81c6c15506/wer.py")

with open("/lustre/fsn1/projects/rech/oou/uid39ok/train/train.json", "r", encoding="utf-8") as fichier:
    data = json.load(fichier)
new_dict = {}
for value in data.values():
    print(value["path"], '/'.join(value["path"][2:]))
    new_dict['/'.join(value["path"][2:])] = value["trans"]
db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/train/audio_processed.db")
dict_build = db.get_all_files_unique_transcribe()

for key in dict_build:
    print("======", key)
    print(dict_build[key])
    print(new_dict[key])
