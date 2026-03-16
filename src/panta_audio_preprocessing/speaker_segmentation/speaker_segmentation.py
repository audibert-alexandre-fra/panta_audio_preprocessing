import math
from pathlib import Path

from pyannote.audio import Pipeline
import torch

from panta_audio_preprocessing.constant import MIN_DURATION
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta

model_path = Path(__file__).parent / "pyannote_sd/models--pyannote--speaker-diarization-community-1/snapshots/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
class SpeakerIdentificater:
    def __init__(self):
        self.pipeline = Pipeline.from_pretrained(str(model_path))
        self.pipeline.to(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    

    def __call__(self, audios: list[AudioPanta] | None) -> list[AudioPanta] | None:
        if audios is None:
            return None
        all_output: list[AudioPanta] = []
        for audio in audios:
            waveform = torch.from_numpy(audio.audio_array).reshape(1, -1)
            inputs = {
                "waveform": waveform,
                "sample_rate": audio.sampling_rate
            }
            output = self.pipeline(inputs, preload=False)
            previous_speaker = None
            start = None
            end = None
            sr = audio.sampling_rate
            audio_len = len(audio.audio_array)
            for turn, speaker in output.speaker_diarization:
                if start is None:
                    start = turn.start
                    end = turn.end
                    previous_speaker = speaker
                    continue
                # speaker change → save previous segment
                if speaker != previous_speaker:
                    start_idx = max(0, int(start * sr))
                    end_idx = min(int(end * sr), audio_len)
                    if end_idx > start_idx:
                        audio_save = AudioPanta(
                            audio_array=audio.audio_array[start_idx:end_idx],
                            sampling_rate=sr,
                            format=audio.format,
                            name_file=audio.name_file,
                            start_time=audio.start_time + start,
                            transcription=audio.transcription
                        )
                        if audio_save.duration > MIN_DURATION:
                            all_output.append(audio_save)
                    start = turn.start
                    previous_speaker = speaker
                end = turn.end
            # save last segment
            if start is not None:
                start_idx = max(0, int(start * sr))
                end_idx = audio_len
                if end_idx > start_idx:
                    audio_save = AudioPanta(
                        audio_array=audio.audio_array[start_idx:end_idx],
                        sampling_rate=sr,
                        format=audio.format,
                        name_file=audio.name_file,
                        start_time=audio.start_time + start,
                        transcription=audio.transcription
                    )
                    if audio_save.duration > MIN_DURATION:
                        all_output.append(audio_save)
        return all_output