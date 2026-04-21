import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.pipeline.pipeline import normalize_text
import matplotlib.pyplot as plt
import shutil
import os
wer_metric = evaluate.load("/lustre/fswork/projects/rech/oou/uid39ok/.cache/huggingface/modules/evaluate_modules/metrics/evaluate-metric--wer/e41eaa77ca7152430cd94704de20946c1b004b5b488ab5d20b26fb81c6c15506/wer.py")



db = PantaDB("/lustre/fsstor/projects/rech/oou/commun/data_model_generatif/aligned/mls_dataset/audio_processed.db")
data = db.conn.execute("SELECT transcription_whisper, transcription_canary, score_transcription FROM segments").fetchall()
nb_exemple = 0
for transcription_1, transcription_2, error in data:
    if error > 0.05 and error < 0.1:
        print(f"Exemple {nb_exemple}")
        print("Whisper :", transcription_1)
        print("Canary :",  transcription_2)
        nb_exemple += 1

    if nb_exemple > 5:
        break