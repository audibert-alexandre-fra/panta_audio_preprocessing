""" Canary Model for transcription"""
from pathlib import Path
import logging
import soundfile as sf
import torch
logging.info("load as model in import")
from nemo.collections.asr.models import EncDecMultiTaskModel
logging.info("end load as model in import")
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta

 
class CanaryTranscriber:
    def __init__(self) -> None:
        path_to_checkpoints = str(Path(__file__).resolve().parent.parent / 'pre_trained_weights' / 'canary-1b-v2.nemo')
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu' # search device
        logging.info("load model canary")
        self.model = EncDecMultiTaskModel.restore_from(path_to_checkpoints, map_location=self.device) # init Model
        logging.info("end load model canary")
        # Set Greedy deocoding
        decode_cfg = self.model.cfg.decoding
        decode_cfg.beam.beam_size = 1
        self.model.change_decoding_strategy(decode_cfg)
        if torch.cuda.is_available():
            self.model = torch.compile(self.model, mode="reduce-overhead") # compile seem to be better
 
    @torch.inference_mode()
    def get_transcribe(self, audio: AudioPanta) -> None:
        """ get a single transcription for a givent Audio Panta"""
        transcript = self.model.transcribe(
            audio=audio.audio_array,
            batch_size=1,
            source_lang='fr',	# en: English, es: Spanish, fr: French, de: German
            target_lang='fr',	# should be same as "source_lang" for 'asr'
        )
        audio.transcription_canary = transcript[0].text

    @torch.inference_mode()
    def get_transcribe_batch(
        self, audios: list[AudioPanta]
    ) -> None:
        """ Transcribe a batch of AudioPanta objects """


        # Convert AudioPanta -> list of np.ndarray
        audio_arrays = [a.audio_array for a in audios]

        # Call NeMo batch transcribe
        transcripts = self.model.transcribe(
            audio=audio_arrays,
            batch_size=len(audio_arrays),
            source_lang='fr',
            target_lang='fr',
        )

        # Assign transcriptions back to AudioPanta objects
        for audio_obj, hyp in zip(audios, transcripts):
            # `hyp` can be a string or Hypothesis object depending on NeMo version
            audio_obj.transcription_canary = hyp.text if hasattr(hyp, "text") else hyp



if __name__ == "__main__":
    CanaryTranscriber()