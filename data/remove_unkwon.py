import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.pipeline.pipeline import normalize_text
import matplotlib.pyplot as plt
import shutil
import os


db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/audiocite/wavs_processed.db")

all_file = db.conn.execute("SELECT name_file FROM segments").fetchall()
all_file = [f[0] for f in all_file]

path_to_data = "/lustre/fsn1/projects/rech/oou/uid39ok/audiocite/"
print("starting to check files")
nb_to_remove = 0
for file in all_file:
    if not os.path.exists(os.path.join(path_to_data, file)):
        print(f"File {file} does not exist, removing from database")
        nb_to_remove += 1

print(f"Number of file to remove: {nb_to_remove}")
