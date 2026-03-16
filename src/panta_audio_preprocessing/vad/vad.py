from pathlib import Path

import torch
from silero_vad import get_speech_timestamps
from panta_audio_preprocessing.constant import MAX_BLANKS_DURATION, MIN_DURATION, SAMPLING_RATE
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
import torch


class Vad:
    def __init__(self):
        jit_path = Path(__file__).parent / "silero_vad.jit"
        self.model = torch.jit.load(str(jit_path))
    
    def __call__(self, audio: AudioPanta) -> list[AudioPanta] | None:
        audio_array = audio.audio_array
        assert audio_array.ndim == 1
        assert audio.sampling_rate == SAMPLING_RATE

        detected_voice = get_speech_timestamps(
            model=self.model,
            audio=torch.tensor(audio_array),
            sampling_rate=SAMPLING_RATE,
            min_speech_duration_ms=MIN_DURATION * 1_000,
            min_silence_duration_ms=MAX_BLANKS_DURATION * 1_000
        )
        
        if len(detected_voice) == 0:
            return None
        return [
            AudioPanta(audio_array[meta_info_va["start"]: meta_info_va["end"]], SAMPLING_RATE, audio.format, audio.name_file, audio.start_time + meta_info_va["start"] / SAMPLING_RATE, audio.transcription)
            for meta_info_va in detected_voice
    ]