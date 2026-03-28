import torch
import torch.nn.functional as F
from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

from panta_audio_preprocessing.panta_audio.panta_audio import AudioPanta

class SonarFilter:
    def __init__(self):
        self.s2vec_model = SpeechToEmbeddingModelPipeline(encoder="sonar_speech_encoder_fra")
        self.t2vec_model = TextToEmbeddingModelPipeline(
            encoder="text_sonar_basic_encoder",
            tokenizer="text_sonar_basic_encoder"
        )

    def sonar_score(self, text: str, audio: AudioPanta) -> float:
        text_embedding = self.t2vec_model.predict([text], source_lang="fra_Latn")
        audio_tensor = torch.tensor(audio.audio_array).unsqueeze(0)  # (1, samples)
        audio_embedding = self.s2vec_model.predict([audio_tensor])
        return F.cosine_similarity(text_embedding, audio_embedding).item()