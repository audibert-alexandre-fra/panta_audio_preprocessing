""" Whisper Speech Transcriber """

from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq
from torch import Tensor
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from transformers import WhisperProcessor
import logging


class WhisperTranscriber:
    def __init__(self) -> None:
        """ Constructor for our whisper model"""
        super().__init__()
        current_path = Path(__file__).parent # Catch the local path of the model
        model_id = str(current_path.parent / "pre_trained_weights" / "whisper_local") # Path to whisper large turbo v3
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu" # gpu
        self.torch_dtype = torch.float32 # gpu
        logging.info("load wisper")
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            local_files_only=True
        ) # Build Model
        logging.info("end load_whisper")
        self.model.to(self.device) # Set the model to right device
        if torch.cuda.is_available():
            self.model = torch.compile(self.model, mode="reduce-overhead") # compile seem to be better
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model.eval()

    @torch.inference_mode()
    def get_transcribe(self, audio: AudioPanta) -> None:
        assert audio.sampling_rate == 16_000
        inputs = self.processor(
            audio.audio_array,
            return_tensors="pt",
            sampling_rate=16000,
            return_attention_mask=True
        )
        inputs = {k: v.to(device=self.device, dtype=self.torch_dtype) for k, v in inputs.items()}
        outputs = self.model.generate(
            **inputs,
            return_dict_in_generate=True,
            task="transcribe",
            do_sample=False
        )
        text = self.processor.decode(outputs["sequences"][0], skip_special_tokens=True).strip()
        audio.transcription_whisper = text

    @torch.inference_mode()
    def get_transcribe_batch(self, audios: list[AudioPanta]) -> None:
        """
        Transcribe a list of AudioPanta objects using batching.

        Args:
            audios (List[AudioPanta]): List of AudioPanta objects to transcribe.
        """
        assert all(audio.sampling_rate == 16_000 for audio in audios), "All audios must be 16kHz"

        # Préparer la liste des arrays
        audio_arrays = [audio.audio_array for audio in audios]

        # Tokenization / processing avec padding automatique
        inputs = self.processor(
            audio_arrays,
            return_tensors="pt",
            sampling_rate=16000,
            return_attention_mask=True
        )
        # Envoyer tout sur le GPU
        inputs = {k: v.to(device=self.device, dtype=self.torch_dtype) for k, v in inputs.items()}

        # Génération
        outputs = self.model.generate(
            **inputs,
            return_dict_in_generate=True,
            task="transcribe",
            do_sample=False
        )

        # Décodage des séquences
        sequences = outputs["sequences"]
        for audio, seq in zip(audios, sequences):
            text = self.processor.decode(seq, skip_special_tokens=True).strip()
            audio.transcription_whisper = text



if __name__ == "__main__":
    WhisperTranscriber()