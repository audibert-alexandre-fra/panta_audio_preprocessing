import json


with open("/lustre/fsn1/projects/rech/oou/uid39ok/train/train.json", "r", encoding="utf-8") as fichier:
    data = json.load(fichier)

key = list(data.keys())[0]
print(data[key])

i = 0
duration = 0
nb_not_json = 0
for key in data:
    if data[key]["duration"] > 6:
        i += 1
        duration += data[key]["duration"]
    if not data[key]["path"].endswith(".json"):
        print(data[key]["path"])
    

print(i, duration, )