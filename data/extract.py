import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.pipeline.pipeline import normalize_text
import matplotlib.pyplot as plt
import shutil
import os


db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/audiocite/wavs_processed.db")

all_file = db.conn.execute("SELECT name_file, score_transcription, transcription_canary FROM segments").fetchall()

path_to_data = "/lustre/fsn1/projects/rech/oou/uid39ok/audiocite/"

nb_to_remove = 0
for file in all_file:
    if file[1] < 0.05:
        print(f"File {file[0]} with score {file[1]} and transcription {file[2]}")
        raise
