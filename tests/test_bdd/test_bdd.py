""" Simple test to build and insert element in db"""
from pathlib import Path

from panta_audio_preprocessing.bdd.bdd import PantaDB
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta


def test_build_bdd():
    PantaDB("test.db")


def test_intert_new_audio():
    path = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "2.mp3"
    audio = AudioPanta.from_file(file=path)
    current_path =  Path(__file__).resolve().parent
    data_base = PantaDB(str( current_path / "test.db"))
    data_base.insert(audio.build_segment_record())
