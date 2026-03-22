""" Voice Activity Detection """
from pathlib import Path

import torch
from silero_vad import get_speech_timestamps
from panta_audio_preprocessing.constant import MAX_BLANKS_DURATION, MIN_DURATION, SAMPLING_RATE
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
import torch


class Vad:
    """ Voice Activity Detection """
    def __init__(self) -> None:
        """ Constructor """
        super().__init__()
        jit_path: Path = Path(__file__).parent.parent / "pre_trained_weights" / "silero"/ "silero_vad.jit"
        self.model: torch.jit = torch.jit.load(str(jit_path))
    
    def __call__(self, audio: AudioPanta) -> list[AudioPanta] | None:
        """ Return a list of audio if a voice is detected

        Args:
            audio (AudioPanta): Single PantaAudio

        Returns:
            list[AudioPanta] | None: List of PantaAudio is a speech is detected
        """
        audio_array = audio.audio_array # Catch the array
        assert audio_array.ndim == 1 # Check that the audio is mono sanity check
        assert audio.sampling_rate == SAMPLING_RATE # Check that the sampling rate is the same

        detected_voice = get_speech_timestamps(
            model=self.model,
            audio=torch.tensor(audio_array),
            sampling_rate=SAMPLING_RATE,
            min_speech_duration_ms=MIN_DURATION * 1_000,
            min_silence_duration_ms=MAX_BLANKS_DURATION * 1_000
        ) # Get the detected voice
        if len(detected_voice) == 0:
            return None # No voice detected
        return [
            AudioPanta
            (
                audio_array=audio_array[meta_info_va["start"]: meta_info_va["end"]],
                sampling_rate=SAMPLING_RATE,
                format=audio.format,
                name_file=audio.name_file,
                start_time=audio.start_time + meta_info_va["start"] / SAMPLING_RATE,
                transcription_whisper=audio.transcription_whisper,
                transcription_kyutai=audio.transcription_kyutai
            )
        for meta_info_va in detected_voice
        ]