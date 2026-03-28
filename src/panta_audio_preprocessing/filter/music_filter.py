""" Musique filtering using L'ina model"""
import torch
from transformers import AutoModel
from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta
from pathlib import Path


class MusicDetector():
    def __init__(self) -> None:
        """ Constructor of Music Detector """
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu" # gpu
        path_to_checkpoints = str(Path(__file__).resolve().parent.parent / 'pre_trained_weights' / 'ssl-music-detection-music2vec')
        self.model = AutoModel.from_pretrained(
            path_to_checkpoints,
            trust_remote_code=True,
            local_files_only=True
        )
        self.model.to(device=self.device)
    
    def __call__(self, audio: AudioPanta) -> None:
        """ Call of the function set in place the label

        Args:
            audio (AudioPanta): Audio panta
        """
        assert audio.sampling_rate == 16_000
        output = self.model(
            audio=audio.audio_array,
            sampling_rate=audio.sampling_rate
        )
        if len(output) == 0:
            audio.music_detection = False
        else:
            audio.music_detection = any([data['label'] for data in output])


if __name__ == '__main__':
    MusicDetector()

        

