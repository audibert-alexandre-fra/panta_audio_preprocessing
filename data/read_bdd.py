import sqlite3
import matplotlib.pyplot as plt

conn = sqlite3.connect("test_archi_v2_processed.db")
result = conn.execute("""
    SELECT SUM(DURATION)
    FROM segments
""").fetchone()

print(result[0]/60)

results = result = conn.execute("""
    SELECT DURATION
    FROM segments
""").fetchall()

time = [data[0] for data in results]
print("nb_file", len(time))
plt.figure(figsize=(10, 10))
plt.hist(time, bins=20)
plt.savefig("time.png")

results = result = conn.execute("""
    SELECT score_transcription
    FROM segments
""").fetchall()
score = [data[0] for data in results]
plt.figure(figsize=(10, 10))
plt.hist(score, bins=20)
plt.savefig("score.png")

results = result = conn.execute("""
    SELECT music_detection
    FROM segments
""").fetchall()
score = [data[0] for data in results]
print("musique", sum(score)/len(score))

