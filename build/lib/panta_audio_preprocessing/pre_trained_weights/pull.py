from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
import torch

model_id = "openai/whisper-large-v3-turbo"

device = "cuda:0" if torch.cuda.is_available() else "cpu"

model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)

# Sauvegarde locale
save_path = "./pre_trained_weights/whisper_local"

model.save_pretrained(save_path)
processor.save_pretrained(save_path)