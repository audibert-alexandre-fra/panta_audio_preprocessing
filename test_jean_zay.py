import json
import sqlite3

from panta_audio_preprocessing.bdd.bdd import PantaDB


with open("/lustre/fsn1/projects/rech/oou/uid39ok/train/train.json", "r", encoding="utf-8") as fichier:
    data = json.load(fichier)

    

db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/train/audio_processed.db")
print(db.get_all_files_unique_transcribe())