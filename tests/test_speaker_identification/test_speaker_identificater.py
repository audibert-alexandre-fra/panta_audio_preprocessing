

from pathlib import Path

from panta_audio_preprocessing.constant import MIN_SEGMENT_DURATION
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.speaker_segmentation.speaker_segmentation import SpeakerIdentificater


def test_speaker_identifateur():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "test_archi" / "audios" /"103.wav"
    model = SpeakerIdentificater()
    data = AudioPanta.from_file(str(path_to_data), strict=False)
    all_data = model(audios=[data])
    # test the sum of duration should be lower than the classical one
    max_duration = data.duration
    sum_duration = 0
    for audio in all_data:
        sum_duration += audio.duration
        assert audio.duration > MIN_SEGMENT_DURATION
    print(sum_duration, max_duration)
    assert sum_duration < max_duration



if __name__ == "__main__":
    test_speaker_identifateur()