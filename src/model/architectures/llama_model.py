"""Llama-style decoder-only transformer."""

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.model.layers.attention import GroupedQueryAttention
from src.model.layers.ffn import SwiGLU
from src.model.layers.norm import RMSNorm


@dataclass
class LlamaConfig:
    """Configuration for Llama model."""

    vocab_size: int = 32000
    d_model: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8  # GQA: fewer KV heads than Q heads
    d_ff: int = 11008    # ~2.7 * d_model for SwiGLU
    max_seq_len: int = 4096
    dropout: float = 0.0
    attention_dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0  # Base frequency for RoPE
    use_bias: bool = False
    tie_word_embeddings: bool = False
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class LlamaDecoderLayer(nn.Module):
    """Single Llama decoder layer."""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config

        # Pre-attention RMSNorm
        self.input_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)

        # Grouped Query Attention
        self.self_attn = GroupedQueryAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            dropout=config.attention_dropout,
            max_seq_len=config.max_seq_len,
            bias=config.use_bias,
        )

        # Post-attention RMSNorm
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.norm_eps)

        # SwiGLU FFN
        self.mlp = SwiGLU(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout,
            bias=config.use_bias,
        )

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_value: Optional[Tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor]]]:
        residual = hidden_states

        # Self-attention with residual
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present_key_value = self.self_attn(
            hidden_states,
            mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present_key_value


class LlamaModel(nn.Module):
    """Llama-style decoder-only transformer model."""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)

        # Decoder layers
        self.layers = nn.ModuleList([
            LlamaDecoderLayer(config) for _ in range(config.n_layers)
        ])

        # Final RMSNorm
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)

        # Output projection (LM head)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self):
        """Initialize weights following Llama paper."""
        std = self.config.d_model ** -0.5
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=std)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=std)

    def _prepare_decoder_attention_mask(
        self, attention_mask: Optional[Tensor], input_shape: Tuple[int, ...], past_key_values_length: int
    ) -> Tensor:
        """Create causal attention mask."""
        batch_size, seq_length = input_shape

        # Create causal mask [1, 1, seq_len, seq_len]
        causal_mask = torch.triu(
            torch.full((seq_length, seq_length), float("-inf")),
            diagonal=1,
        ).unsqueeze(0).unsqueeze(0).to(self.embed_tokens.weight.device)

        # Expand to batch size
        causal_mask = causal_mask.expand(batch_size, 1, seq_length, seq_length)

        # Add padding mask if provided
        if attention_mask is not None:
            # [batch, seq_len] -> [batch, 1, 1, seq_len]
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * torch.finfo(causal_mask.dtype).min
            causal_mask = causal_mask + attention_mask

        return causal_mask

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_values: Optional[List[Tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        labels: Optional[Tensor] = None,
    ) -> dict:
        batch_size, seq_len = input_ids.shape

        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)

        # Prepare attention mask
        attention_mask_combined = self._prepare_decoder_attention_mask(
            attention_mask, (batch_size, seq_len), 0 if past_key_values is None else past_key_values[0][0].size(2)
        )

        # Pass through decoder layers
        present_key_values = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            past_key_value = past_key_values[i] if past_key_values is not None else None

            hidden_states, present_key_value = layer(
                hidden_states,
                attention_mask=attention_mask_combined,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )

            if use_cache:
                present_key_values.append(present_key_value)

        # Final norm
        hidden_states = self.norm(hidden_states)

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
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> Tensor:
        """Generate tokens with sampling."""
        batch_size = input_ids.shape[0]
        device = input_ids.device

        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        if pad_token_id is None:
            pad_token_id = self.config.pad_token_id

        # Initialize past key values
        past_key_values = None

        for _ in range(max_new_tokens):
            # Forward pass
            outputs = self.forward(
                input_ids=input_ids if past_key_values is None else input_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True,
            )

            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in set(input_ids[i].tolist()):
                        if logits[i, token_id] > 0:
                            logits[i, token_id] /= repetition_penalty
                        else:
                            logits[i, token_id] *= repetition_penalty

            # Apply temperature
            logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=-1)

            # Check for EOS
            if (next_token == eos_token_id).all():
                break

        return input_ids

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def estimate_memory(self, batch_size: int = 1, seq_len: int = 2048) -> dict:
        """Estimate memory usage for training/inference."""
        param_bytes = self.count_parameters() * 4  # FP32
        activation_bytes = batch_size * seq_len * self.config.d_model * 4
        kv_cache_bytes = (
            batch_size
            * self.config.n_layers
            * 2  # K and V
            * self.config.n_kv_heads
            * seq_len
            * self.config.head_dim
            * 4
        )

        return {
            "parameters_mb": param_bytes / (1024 ** 2),
            "activations_mb": activation_bytes / (1024 ** 2),
            "kv_cache_mb": kv_cache_bytes / (1024 ** 2),
            "total_training_mb": (param_bytes * 4 + activation_bytes) / (1024 ** 2),  # Optimizer states + grads
            "total_inference_mb": (param_bytes + kv_cache_bytes) / (1024 ** 2),
        }
