

from time import time
from pathlib import Path

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.transcriber.transcriber_canary import CanaryTranscriber



def test_transcripter_canary():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "100.wav"
    data = AudioPanta.from_file(str(path_to_data), strict=False)
    model = CanaryTranscriber()
    a = time()
    model.get_transcribe(audio=data)
    print(time() - a)
    print(data.transcription_canary)


def test_transcripter_canary_batch():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "100.wav"
    path_to_data_2 = Path(__file__).resolve().parent.parent.parent / "data" / "audios" / "101.wav"
    data = AudioPanta.from_file(str(path_to_data), strict=False)
    data_2 = AudioPanta.from_file(str(path_to_data_2), strict=False)
    model = CanaryTranscriber()
    a = time()
    model.get_transcribe_batch(audios=[data, data_2])
    print(time() - a)
    print(data.transcription_canary)
    assert data.transcription_canary != None
    assert data_2.transcription_canary != None
    assert data.transcription_canary != data_2.transcription_canary

if __name__ == '__main__':
    test_transcripter_canary_batch()
