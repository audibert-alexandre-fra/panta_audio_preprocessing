from pathlib import Path
from time import time

from panta_audio_preprocessing.pipeline.pipeline import Pipeline


def process_tar(tar_path: str):
    pipeline = Pipeline()
    pipline_start = time()
    pipeline.process_folder_transcription(tar_path)
    print(time() - pipline_start)

if __name__ == "__main__":
    name_file = Path(__file__).parent / "data" / "test_archi_tar.tar"
    process_tar(tar_path=str(name_file))