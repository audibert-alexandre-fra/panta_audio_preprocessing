import sqlite3

conn = sqlite3.connect("/lustre/fsn1/projects/rech/oou/uid39ok/audiocite/wavs_processed.db")
cursor = conn.cursor()

rows = cursor.execute("SELECT rowid, name_file FROM segments").fetchall()
print(rows[:10])

# for rowid, path in rows:
#     if "yodas2_fr103/" in path:
#         new_path = "yodas2_fr103_processed/" + path.split("yodas2_fr103/")[1]

#         cursor.execute(
#             "UPDATE segments SET name_file = ? WHERE rowid = ?",
#             (new_path, rowid)
#         )

# conn.commit()
# conn.close()