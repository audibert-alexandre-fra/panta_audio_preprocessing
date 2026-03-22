import json
import tempfile
from pathlib import Path
 
import soundfile as sf
import torch
from nemo.collections.asr.models import EncDecMultiTaskModel
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
 
 
class CanaryTranscriber:
    MODEL_ID = "nvidia/canary-1b-flash"
 
    def __init__(self) -> None:
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = EncDecMultiTaskModel.from_pretrained('nvidia/canary-1b-v2', map_location=self.device)
 
        # greedy decoding (beam_size=1 is fastest)
        decode_cfg = self.model.cfg.decoding
        decode_cfg.beam.beam_size = 1
        self.model.change_decoding_strategy(decode_cfg)
 

    def get_transcribe(self, audio: AudioPanta) -> None:
        transcript = self.model.transcribe(
            audio=audio.audio_array,
            batch_size=1,
            source_lang='fr',	# en: English, es: Spanish, fr: French, de: German
            target_lang='fr',	# should be same as "source_lang" for 'asr'
        )
        audio.transcription_kyutai = transcript[0].text



if __name__ == "__main__":
    CanaryTranscriber()