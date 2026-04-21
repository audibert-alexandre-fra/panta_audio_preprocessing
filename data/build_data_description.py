from panta_audio_preprocessing.bdd.bdd import PantaDB


db = PantaDB("/lustre/fsn1/projects/rech/oou/uid39ok/epac/EPAC_flowbert_processed.db")

all_file = db.conn.execute("SELECT name_file FROM segments").fetchall()
print("Number of file in database: ", len(all_file))

score = db.conn.execute("SELECT score_transcription FROM segments").fetchall()
print("Average score transcription: ", sum([s[0] for s in score]) / len(score))

# Pourcentage of score lower than 0.05
score_lower_005 = len([s for s in score if s[0] < 0.05]) / len(score)
print("Percentage of score lower than 0.05: ", score_lower_005)

# Pourcentage under 0.1 
score_lower_01 = len([s for s in score if s[0] < 0.1]) / len(score)
print("Percentage of score lower than 0.1: ", score_lower_01)

# Pourcentage under 0.2
score_lower_02 = len([s for s in score if s[0] < 0.2]) / len(score)

# Music detection
music_detection = db.conn.execute("SELECT music_detection FROM segments").fetchall()
music_detection_true = len([m for m in music_detection if m[0]]) / len(music_detection)
print("Percentage of music detection: ", music_detection_true)

# Durée en heures
duration = db.conn.execute("SELECT duration FROM segments").fetchall()
total_duration = sum([d[0] for d in duration]) / 3600
print("Total duration in hours: ", total_duration)