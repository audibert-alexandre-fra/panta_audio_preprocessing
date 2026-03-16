from pathlib import Path

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.vad.vad import Vad


def test_init_vad():
    vad = Vad()
    assert isinstance(vad, Vad)
    

def test_vad():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "2.mp3"
    audio = AudioPanta.from_file(str(path_to_data), strict=False)
    vad = Vad()
    print(vad(audio))

if __name__ == '__main__':
    test_vad()