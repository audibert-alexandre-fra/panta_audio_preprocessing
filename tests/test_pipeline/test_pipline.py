from pathlib import Path
from time import time

from panta_audio_preprocessing.pipeline.pipeline import Pipeline
import logging

logging.basicConfig(level=logging.INFO)


def test_pipline():
    path = Path(__file__).parent.parent.parent / "data" / "test_archi_v2"
    pipeline = Pipeline()
    pipline_start = time()
    pipeline.process_folder_transcription(path)
    print(time() - pipline_start)

def test_pipline_tar():
    path = Path(__file__).parent.parent.parent / "data" / "test_archi_tar.tar"
    pipeline = Pipeline()
    pipline_start = time()
    pipeline.process_folder_transcription(path)
    print(time() - pipline_start)

if __name__ == "__main__":
    test_pipline_tar()