
from pathlib import Path

from panta_audio_preprocessing.filter.music_filter import MusicDetector
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.pipeline.pipeline import Pipeline


def test_music():
    path = Path(__file__).parent.parent.parent / "data" / "audios" / "100.wav"
    audio = AudioPanta.from_file(path, strict=False)
    model = MusicDetector()
    model(audio)
    print(audio.music_detection)
    assert audio.music_detection is not None


if __name__ == "__main__":
    test_music()