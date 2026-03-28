import json
import sqlite3


with open("/lustre/fsn1/projects/rech/oou/uid39ok/train/train.json", "r", encoding="utf-8") as fichier:
    data = json.load(fichier)

key = list(data.keys())[0]
print(data[key])

i = 0
duration = 0
nb_not_json = 0
for key in data:
    print(data[key]["duration"])
    

conn = sqlite3.connect("/lustre/fsn1/projects/rech/oou/uid39ok/train/audio_processed.db")
conn.execute("""
    DELETE FROM segments
    WHERE name_file LIKE '%.flac%'
""")
conn.commit()