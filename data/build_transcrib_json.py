import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.pipeline.pipeline import normalize_text
import matplotlib.pyplot as plt
import shutil
import os


path_to_json = "/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/train.json"
with open(path_to_json, "r", encoding="utf-8") as fichier:
    data = json.load(fichier)


all_data_processed = []
for value in data.values():
    single_dict = {}
    single_dict['text'] = value["trans"]
    # for path remove the first folders
    single_dict["audio_path"] = '/'.join(value["path"].split("/")[2:])
    all_data_processed.append(single_dict)

path_to_save = "/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/transcribe.json"
with open(path_to_save, "w", encoding="utf-8") as f:
    json.dump(
        all_data_processed,
        f,
        indent=4,
        ensure_ascii=False
    )