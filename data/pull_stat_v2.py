import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.pipeline.pipeline import normalize_text
import matplotlib.pyplot as plt
import shutil
import os


db = PantaDB("/lustre/fsstor/projects/rech/oou/commun/data_model_generatif/aligned/jodas_1/yodas2_fr000_processed.db")
data = db.conn.execute('SELECT name_file, duration, transcription_canary, score_transcription  FROM segments')
all_durations = data.fetchall()
nb = 0
for index, data in enumerate(all_durations):
    if data[-1] < 0.1:
        nb += 1
        print(data)
    if nb > 5:
        break
    



