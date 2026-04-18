"""Feed-forward network layers."""

import torch
import torch.nn as nn
from torch import Tensor


class FeedForward(nn.Module):
    """Standard FFN with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class SwiGLU(nn.Module):
    """
    SwiGLU activation as used in Llama and PaLM.
    Combines Swish (SiLU) activation with GLU gating.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        # SwiGLU splits the hidden dimension
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # SwiGLU: (gate(x) * up(x)) @ down
        gate = torch.sigmoid(self.gate_proj(x))
        up = self.up_proj(x)
        x = gate * up  # Swish gating
        x = self.dropout(x)
        x = self.down_proj(x)
        x = self.dropout(x)
        return x
