

from pathlib import Path

from panta_audio_preprocessing.pipeline.pipeline import Pipeline
import logging

logging.basicConfig(level=logging.INFO)


def test_pipline():
    path = Path(__file__).parent.parent.parent / "data" / "test_archi_v2"
    pipeline = Pipeline()
    pipeline.process_folder_transcription(path)

if __name__ == "__main__":
    test_pipline()