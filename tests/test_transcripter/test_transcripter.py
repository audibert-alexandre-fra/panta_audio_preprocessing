

from time import time
from pathlib import Path

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.transcriber.transcriber_canary import CanaryTranscriber



def test_transcripter_v2():
    path_to_data = Path(__file__).resolve().parent.parent.parent / "data" / "data_develop" / "100.wav"
    data = AudioPanta.from_file(str(path_to_data), strict=False)
    model = CanaryTranscriber()
    a = time()
    model.get_transcribe(data=data)
    print(time() - a)
    print(data.transcription_kyutai)

if __name__ == '__main__':
    test_transcripter_v2()
