from panta_audio_preprocessing.bdd.bdd import PantaDB
import json

db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/audio_processed.db")
json_manual = "/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/train.json"
with open(json_manual, "r") as f:
    data_manual = json.load(f)

all_file = db.conn.execute("SELECT name_file FROM segments").fetchall()
all_file = [f[0] for f in all_file]
all_transcription = []
for f in all_file:
    name = '_'.join(f.split("/")[-1].split("_")[:-2])
    single_input = {}
    print(f, name)
    single_input["text"] = data_manual[name]["trans"]
    single_input["audio_path"] = f
    all_transcription.append(single_input)


with open("/lustre/fsn1/projects/rech/oou/uid39ok/mls_dataset/transcribe.json", "w", encoding="utf-8") as f:
    json.dump(all_transcription, f, indent=4)


