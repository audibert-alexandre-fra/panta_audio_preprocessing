import json
import sqlite3
import evaluate
from panta_audio_preprocessing.bdd.bdd import PantaDB

db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/train/audio_processed.db")
db.build_json_for_preprocessing(path_to_tar="/lustre/fsn1/projects/rech/oou/uid39ok/train/audio_processed.tar", name="mls_dataset")
