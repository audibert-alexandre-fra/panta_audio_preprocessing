""" French Speech Transcriber """
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from torch import Tensor
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.transcriber.utils import find_split_points
from transformers import WhisperProcessor



class WhisperTranscriber:
    def __init__(self) -> None:
        super().__init__()
        current_path = Path(__file__).parent
        model_id = str(current_path.parent / "pre_trained_weights" / "whisper_local") # Path to whisper large turbo v3
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu" # gpu
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32 # gpu
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=self.torch_dtype, low_cpu_mem_usage=True, 
        )
        self.model.to(self.device)
        self.model.generation_config.suppress_tokens = self.model.generation_config.suppress_tokens or []
        self.model.generation_config.begin_suppress_tokens = self.model.generation_config.begin_suppress_tokens or []
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model.eval()

    @torch.no_grad()
    def get_transcribe(self, audio: AudioPanta) -> None:
        inputs = self.processor(audio.audio_array, return_tensors="pt", sampling_rate=16000, return_attention_mask=True)
        inputs = {k: v.to(device=self.device, dtype=self.torch_dtype) for k, v in inputs.items()}
        outputs = self.model.generate(
            **inputs,
            return_dict_in_generate=True,
            task="transcribe",
            do_sample=False
        )
        # logits = torch.stack(outputs["scores"]).cpu()
        # score = torch.softmax(logits, dim=-1).max(dim=-1)[0].mean().item()
        text = self.processor.decode(outputs["sequences"][0], skip_special_tokens=True).strip()
        audio.transcription_whisper = text



if __name__ == "__main__":
    WhisperTranscriber()