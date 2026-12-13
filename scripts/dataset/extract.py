from pathlib import Path
import shutil
from panta_audio_preprocessing.bdd.bdd import PantaDB
import json
import random
import argparse


def process_dataset(path_db: str):
    print("PATH TO process:", path_db)
    path_to_data = Path(path_db).resolve()
    db = PantaDB(path_db)

    # Read data from our bdd
    data = db.conn.execute("""
        SELECT name_file, duration
        FROM segments
    """).fetchall()
    durations = [d[1] for d in data]
    data_paths = [d[0] for d in data]
    all_output = []
    all_duration = 0
    for path, duration in zip(data_paths, durations):
        if duration > 6:
            print(path)
            shutil.copy(path, "data_ft_tokenizer")


if __name__ == '__main__':
    process_dataset(path_db="data_ft_audio_processed.db")
