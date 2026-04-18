"""GPT-style decoder-only transformer (simpler variant)."""

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.model.layers.attention import MultiHeadAttention
from src.model.layers.ffn import FeedForward
from src.model.layers.norm import LayerNorm


@dataclass
class GPTConfig:
    """Configuration for GPT model."""

    vocab_size: int = 50257
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 3072
    max_seq_len: int = 1024
    dropout: float = 0.1
    attention_dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    use_bias: bool = True
    tie_word_embeddings: bool = True


class GPTDecoderLayer(nn.Module):
    """Single GPT decoder layer."""

    def __init__(self, config: GPTConfig):
        super().__init__()

        # Layer normalization before attention (pre-norm)
        self.ln_1 = LayerNorm(config.d_model, eps=config.layer_norm_eps)

        # Multi-head attention
        self.attn = MultiHeadAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            dropout=config.attention_dropout,
            use_rope=False,  # GPT uses learned positional embeddings
            bias=config.use_bias,
        )

        # Layer normalization before FFN
        self.ln_2 = LayerNorm(config.d_model, eps=config.layer_norm_eps)

        # Feed-forward network
        self.mlp = FeedForward(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout,
            bias=config.use_bias,
        )

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        # Pre-norm: layer norm before attention
        attn_out, present_key_value = self.attn(self.ln_1(x), mask, past_key_value, use_cache)
        x = x + attn_out

        # Pre-norm: layer norm before FFN
        x = x + self.mlp(self.ln_2(x))

        return x, present_key_value


class GPTModel(nn.Module):
    """GPT-style decoder-only transformer."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.wte = nn.Embedding(config.vocab_size, config.d_model)

        # Learned positional embeddings
        self.wpe = nn.Embedding(config.max_seq_len, config.d_model)

        self.drop = nn.Dropout(config.dropout)

        # Transformer layers
        self.h = nn.ModuleList([GPTDecoderLayer(config) for _ in range(config.n_layers)])

        # Final layer norm
        self.ln_f = LayerNorm(config.d_model, eps=config.layer_norm_eps)

        # LM head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying
        if config.tie_word_embeddings:
            self.lm_head.weight = self.wte.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _create_attention_mask(self, seq_len: int, device: torch.device) -> Tensor:
        """Create causal attention mask."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float("-inf"))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        labels: Optional[Tensor] = None,
    ) -> dict:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Create position indices
        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)

        # Token + positional embeddings
        token_embeds = self.wte(input_ids)
        pos_embeds = self.wpe(position_ids)
        hidden_states = self.drop(token_embeds + pos_embeds)

        # Create attention mask
        causal_mask = self._create_attention_mask(seq_len, device)
        if attention_mask is not None:
            # Expand and combine with causal mask
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * float("-inf")
            causal_mask = causal_mask + attention_mask

        # Pass through transformer layers
        present_key_values = [] if use_cache else None

        for i, layer in enumerate(self.h):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            hidden_states, present_key_value = layer(
                hidden_states, causal_mask, past_key_value, use_cache
            )
            if use_cache:
                present_key_values.append(present_key_value)

        # Final layer norm
        hidden_states = self.ln_f(hidden_states)

        # LM head
        logits = self.lm_head(hidden_states)

        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))

        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": present_key_values,
            "hidden_states": hidden_states,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
    ) -> Tensor:
        """Generate tokens with sampling."""
        batch_size = input_ids.shape[0]

        past_key_values = None

        for _ in range(max_new_tokens):
            outputs = self.forward(
                input_ids=input_ids if past_key_values is None else input_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True,
            )

            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]

            # Repetition penalty
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in set(input_ids[i].tolist()):
                        logits[i, token_id] = (
                            logits[i, token_id] / repetition_penalty
                            if logits[i, token_id] > 0
                            else logits[i, token_id] * repetition_penalty
                        )

            # Temperature
            logits = logits / temperature

            # Top-k
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-p
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=-1)

        return input_ids

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
