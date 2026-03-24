""" Simple Data Base """
from pathlib import Path
import sqlite3
from panta_audio_preprocessing.panta_audio.panta_audio import SegmentRecord


class PantaDB:
    def __init__(self, db_path: str | Path) -> None:
        """ Constructor of our database0"""
        self.db_path: Path = Path(db_path)
        self.conn: sqlite3.Connection = sqlite3.connect(self.db_path)
        self._create_tables()
    
    def _create_tables(self) -> None:
        """ Construction of our table called segments """
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS segments (
                id                  TEXT PRIMARY KEY,
                name_file           TEXT,
                transcription_whisper   TEXT,
                transcription_canary    TEXT,
                duration            FLOAT,
                start_time          FLOAT,
                score_transcription FLOAT,
                music_detection    BOOLEAN
            )
        """)
        self.conn.commit() # Commit the change

    def insert(self, segment: SegmentRecord) -> None:
        """ Insert a new element in the table """
        self.conn.execute("""
            INSERT INTO segments VALUES (
                :id,
                :name_file,
                :transcription_whisper,
                :transcription_canary,
                :duration,
                :start_time,
                :score_transcription,
                :music_detection
            )
        """, segment.__dict__)
        self.conn.commit()

    def get_all_files(self) -> list:
        files = self.conn.execute("""
            SELECT name_file
            FROM segments
        """).fetchall()
        files = [file[0] for file in files]
        all_name_file_process = ['_'.join(file.split("_")[:-2]) + file.split("_")[-1] for file in files]
        return list(set(all_name_file_process))