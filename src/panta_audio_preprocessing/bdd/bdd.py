


from pathlib import Path
import sqlite3

from panta_audio_preprocessing.panta_audio.panta_audio import SegmentRecord


class PantaDB:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self._create_tables()
    
    def _create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS segments (
                id                  TEXT PRIMARY KEY,
                name_file           TEXT,
                transcription_whisper   TEXT,
                transcription_kyutai    TEXT,
                duration            FLOAT,
                start_time          FLOAT,
                score_transcription FLOAT,
                music_detection    BOOLEAN
            )
        """)
        self.conn.commit()

    def insert(self, segment: SegmentRecord):
        self.conn.execute("""
            INSERT INTO segments VALUES (
                :id,
                :name_file,
                :transcription_whisper,
                :transcription_kyutai,
                :duration,
                :start_time,
                :score_transcription,
                :music_detection
            )
        """, segment.__dict__)
        self.conn.commit()


if __name__ == '__main__':
    PantaDB(db_path='test.db')