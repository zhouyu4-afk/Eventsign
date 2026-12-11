"""Sec. 6.2 / 6.3: CNN-BiLSTM encoders (password content and behavior)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Full fp32: TF32 convolutions (PyTorch's cuDNN default) shift embeddings by ~1e-4 depending on the
# batch, enough to move a score across a floor set at the lowest calibration genuine score.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


class CNNBiLSTMBackbone(nn.Module):
    """Conv1d k=7 and k=5 (64 ch) -> 2-layer BiLSTM (64 per direction) -> mean+max pooling."""

    def __init__(self, input_dim: int, conv_channels: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv1d(input_dim, conv_channels, kernel_size=7, padding=3), nn.BatchNorm1d(conv_channels), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2), nn.BatchNorm1d(conv_channels), nn.GELU(), nn.Dropout(dropout),
        )
        self.recurrent = nn.LSTM(conv_channels, hidden_size, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.0,
                                 bidirectional=True, batch_first=True)
        self.output_dim = hidden_size * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.recurrent(self.convolution(x.transpose(1, 2)).transpose(1, 2))
        return torch.cat([sequence.mean(dim=1), sequence.amax(dim=1)], dim=-1)


class Encoder(nn.Module):
    """Backbone + fully connected projection to a 128-D L2-normalized embedding."""

    def __init__(self, input_dim=9, embedding_dim=128, dropout=0.2, conv_channels=64, hidden_size=64, num_layers=2, **_):
        super().__init__()
        self.backbone = CNNBiLSTMBackbone(input_dim, conv_channels, hidden_size, num_layers, dropout)
        d = self.backbone.output_dim
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, embedding_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), p=2, dim=-1)


def load(path, device: str | torch.device = "cpu") -> Encoder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = Encoder(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


@torch.inference_mode()
def embed(model: Encoder, sequences) -> np.ndarray:
    """Embed a list of (N_i, 9) sequences one at a time, so that a trajectory's embedding does not
    depend on what it is batched with (bitwise reproducible on one device)."""
    device = next(model.parameters()).device
    out = np.zeros((len(sequences), model.head[-1].out_features), np.float32)
    for i, s in enumerate(sequences):
        out[i] = model(torch.from_numpy(np.asarray(s, np.float32)[None]).to(device)).cpu().numpy()[0]
    return out
