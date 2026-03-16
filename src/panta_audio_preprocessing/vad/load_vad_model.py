import torch

model, utils = torch.hub.load(
    "snakers4/silero-vad",
    "silero_vad"
)

torch.save(model.state_dict(), "silero_vad.pt")