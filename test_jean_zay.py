import json
import sqlite3

from panta_audio_preprocessing.bdd.bdd import PantaDB


with open("/lustre/fsn1/projects/rech/oou/uid39ok/train/train.json", "r", encoding="utf-8") as fichier:
    data = json.load(fichier)

key = list(data.keys())[0]
print(data[key])

i = 0
duration = 0
nb_not_json = 0
for key in data:
    print(data[key]["duration"])
    

conn = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/train/audio_processed.db")