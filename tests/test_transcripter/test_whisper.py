

from time import time
from pathlib import Path

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.transcriber.french_transcriber import WhisperTranscriber



def test_transcripter_whisper_single():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "100.wav"
    data = AudioPanta.from_file(str(path_to_data), strict=False)
    model = WhisperTranscriber()
    a = time()
    model.get_transcribe(audio=data)
    print(time() - a)
    print(data.transcription_whisper)


def test_transcripter_whisper_batch():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "100.wav"
    path_to_data_2 = Path(__file__).resolve().parent.parent.parent / "data" / "audios" / "101.wav"
    data = AudioPanta.from_file(str(path_to_data), strict=False)
    data_2 = AudioPanta.from_file(str(path_to_data_2), strict=False)
    model = WhisperTranscriber()
    a = time()
    model.get_transcribe_batch(audios=[data, data_2])
    print(time() - a)
    print(data.transcription_whisper)
    assert data.transcription_whisper != None
    assert data_2.transcription_whisper != None
    assert data.transcription_whisper != data_2.transcription_whisper




if __name__ == '__main__':
    test_transcripter_whisper_batch()
