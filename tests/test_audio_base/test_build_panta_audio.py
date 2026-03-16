import os
from pathlib import Path

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta

def test_init_model():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "2.mp3"
    audio = AudioPanta.from_file(str(path_to_data), strict=False)
    print(audio.duration)
    print(audio.sampling_rate)

def test_save_audio():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "2.mp3"
    audio = AudioPanta.from_file(str(path_to_data), strict=False)
    audio.save("test.wav")
    assert Path("test.wav").exists()
    os.remove("test.wav")

def test_good_sampling_rate():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "2.mp3"
    audio = AudioPanta.from_file(str(path_to_data), strict=False)
    assert audio.sampling_rate == 16_000

    audio.save("test.wav")
    audio = AudioPanta.from_file("test.wav", strict=False)
    assert audio.sampling_rate == 16_000

    os.remove("test.wav")

if __name__ == "__main__":
    test_save_audio()