from pathlib import Path
 
import torch
from transformers import (
    KyutaiSpeechToTextForConditionalGeneration,
    KyutaiSpeechToTextProcessor,
)
 
# Assuming AudioPanta is defined elsewhere in your project
# from your_module import AudioPanta
 
 
class KyutaiTranscriber:
    MODEL_ID = "kyutai/stt-1b-en_fr-trfs"
    SAMPLING_RATE = 24_000
 
    def __init__(self) -> None:
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
 
        self.model = KyutaiSpeechToTextForConditionalGeneration.from_pretrained(
            self.MODEL_ID,
            torch_dtype=self.torch_dtype,
        )
        self.model.to(self.device)
        self.model.eval()
 
        # torch.compile gives ~20-40% speedup after first warmup call (PyTorch 2.0+)
        if torch.cuda.is_available():
            self.model = torch.compile(self.model, mode="reduce-overhead")
 
        self.processor = KyutaiSpeechToTextProcessor.from_pretrained(self.MODEL_ID)
 
    @torch.inference_mode()  # faster than @torch.no_grad()
    def get_transcribe(self, audio) -> None:  # audio: AudioPanta
        original_rate = audio.sampling_rate  # save original rate to avoid double-resample
 
        audio.resample(new_sampling_rate=self.SAMPLING_RATE)
 
        inputs = self.processor(
            audio.audio_array,
            return_tensors="pt",
            sampling_rate=self.SAMPLING_RATE,
        )
        inputs = {
            k: v.to(device=self.device, dtype=self.torch_dtype)
            for k, v in inputs.items()
        }
 
        # autocast for extra speed on GPU (safe even with float16 weights)
        if torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = self.model.generate(**inputs, do_sample=False)
        else:
            outputs = self.model.generate(**inputs, do_sample=False)
 
        text = self.processor.batch_decode(outputs, skip_special_tokens=True)
        audio.transcription_kyutai = text[0]
 
        # only resample back if the original rate was different
        if original_rate != self.SAMPLING_RATE:
            audio.resample(new_sampling_rate=original_rate)



if __name__ == "__main__":
    KyutaiTranscriber()