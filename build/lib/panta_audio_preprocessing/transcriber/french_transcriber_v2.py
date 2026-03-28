from dataclasses import dataclass
import time
import sentencepiece
import sphn
import textwrap
import torch

from moshi.models import loaders, MimiModel, LMModel, LMGen
from dataclasses import dataclass

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from panta_audio_preprocessing.transcriber.utils import find_split_points


@dataclass
class InferenceState:
    mimi: MimiModel
    text_tokenizer: sentencepiece.SentencePieceProcessor
    lm_gen: LMGen

    def __init__(
        self,
        mimi: MimiModel,
        text_tokenizer: sentencepiece.SentencePieceProcessor,
        lm: LMModel,
        batch_size: int,
        device: str | torch.device,
    ):
        self.mimi = mimi
        self.text_tokenizer = text_tokenizer
        self.lm_gen = LMGen(lm, temp=0, temp_text=0, use_sampling=False)
        self.device = device
        self.frame_size = int(self.mimi.sample_rate / self.mimi.frame_rate)
        self.batch_size = batch_size
        self.mimi.streaming_forever(batch_size)
        self.lm_gen.streaming_forever(batch_size)

    def run(self, in_pcms: torch.Tensor):
        ntokens = 0
        first_frame = True 
        chunks = [
            c
            for c in in_pcms.split(self.frame_size, dim=2)
            if c.shape[-1] == self.frame_size
        ]
        start_time = time.time()
        all_text = []
        for chunk in chunks:
            codes = self.mimi.encode(chunk)
            if first_frame:
                # Ensure that the first slice of codes is properly seen by the transformer
                # as otherwise the first slice is replaced by the initial tokens.
                tokens = self.lm_gen.step(codes)
                first_frame = False
            tokens = self.lm_gen.step(codes)
            if tokens is None:
                continue
            assert tokens.shape[1] == 1
            one_text = tokens[0, 0].cpu()
            if one_text.item() not in [0, 3]:
                text = self.text_tokenizer.id_to_piece(one_text.item())
                text = text.replace("▁", " ")
                all_text.append(text)
            ntokens += 1
        dt = time.time() - start_time
        print(all_text)
        return "".join(all_text)


class FrenchSpeechTranscriberv2:
    def __init__(self, model_id = "kyutai/stt-1b-en_fr", batch_size: int = 4) -> None:
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        checkpoint_info = loaders.CheckpointInfo.from_hf_repo(model_id)
        self.stt_config = checkpoint_info.stt_config
        self.mimi = checkpoint_info.get_mimi(device=self.device)
        self.text_tokenizer = checkpoint_info.get_text_tokenizer()
        self.lm = checkpoint_info.get_moshi(device=self.device)
        self.model = InferenceState(self.mimi, self.text_tokenizer, self.lm, batch_size=1, device=self.device)

    @torch.no_grad()
    def get_transcribe(self, audio: AudioPanta) -> None:
        pad_left = int(self.stt_config.get("audio_silence_prefix_seconds", 0.0) * 24000)
        pad_right = int((self.stt_config.get("audio_delay_seconds", 0.0) + 1.0) * 24000)
        in_pcms = torch.nn.functional.pad(torch.from_numpy(audio.audio_array).to(self.device), (pad_left, pad_right), mode="constant")
  
        if in_pcms.dim() == 1:
            in_pcms = in_pcms.unsqueeze(0).unsqueeze(0)  # (1, 1, samples)

        text = self.model.run(in_pcms)
        print(text)


    def process_audio_panta(self, audio: AudioPanta) -> list[AudioPanta] | None:
        split_points = find_split_points(audio.audio_array, audio.sampling_rate)
        all_audios = []
        start = 0
        for end in split_points:
            new_audio = AudioPanta(
                audio_array=audio.audio_array[start:end],
                sampling_rate=audio.sampling_rate,
                format=audio.format,
                name_file=audio.name_file,
                start_time=audio.start_time + start / audio.sampling_rate,
                transcription=None
            )
            all_audios.append(new_audio)
            start = end
    
        for audio in all_audios:
            self.get_transcribe(audio)
                   
        return all_audios
    

