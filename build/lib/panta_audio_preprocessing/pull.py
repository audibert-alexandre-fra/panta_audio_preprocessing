""" Dirty pulling model"""
import torch
from transformers import AutoModel, AutoModelForSpeechSeq2Seq, AutoProcessor
from nemo.collections.asr.models import EncDecMultiTaskModel

# Pull whisper
model_id = "openai/whisper-large-v3-turbo"
device = "cuda:0" if torch.cuda.is_available() else "cpu"

model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)

# pulling INA
model = AutoModel.from_pretrained(
    'ina-foss/ssl-music-detection-music2vec',
    trust_remote_code=True
)

# Pulling EncDec
MODEL_ID = "nvidia/canary-1b-v2"
model = EncDecMultiTaskModel.from_pretrained(MODEL_ID, map_location="cpu", ) # init Model
