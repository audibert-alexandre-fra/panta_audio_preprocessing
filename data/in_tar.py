import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.pipeline.pipeline import normalize_text
import matplotlib.pyplot as plt
import shutil
import os
import tarfile

db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/jodas_1/yodas2_fr000_processed.db")

all_file = db.conn.execute("SELECT name_file FROM segments").fetchall()
all_file = [f[0] for f in all_file]
# open tar 
path_to_data_tar = "/lustre/fsn1/projects/rech/oou/uid39ok/jodas_1/yodas2_fr000_processed.tar"
tar = tarfile.open(path_to_data_tar, "r")
# créer un index des fichiers du tar
names_in_tar = [m.name for m in tar.getmembers()]

nb_to_remove = 0
for file in all_file:
    if file not in names_in_tar:
        print(f"File {file} does not exist, removing from database")
        nb_to_remove += 1
        # db.conn.execute("DELETE FROM segments WHERE name_file = ?", (file,))
        # db.conn.commit()

print(f"Number of file to remove: {nb_to_remove}")
