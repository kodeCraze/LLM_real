"""Optimized text generation with KV-cache and sampling."""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class GenerationConfig:
    """Configuration for text generation."""

    max_new_tokens: int = 256
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    min_p: float = 0.0  # Alternative to top_p
    typical_p: float = 1.0  # Typical decoding

    # Sampling
    do_sample: bool = True
    num_beams: int = 1
    early_stopping: bool = False

    # Stopping
    stop_strings: Optional[List[str]] = None
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None

    # Advanced
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0


class TextGenerator:
    """
    Optimized text generator with:
    - KV-cache for efficient inference
    - Various sampling methods
    - Streaming generation
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate text from prompt."""
        if config is None:
            config = GenerationConfig()

        # Encode prompt
        input_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        # Generate tokens
        output_ids = self._generate_tokens(input_ids, config)

        # Decode
        output_text = self.tokenizer.decode(output_ids[0].tolist())

        # Remove prompt from output
        prompt_text = self.tokenizer.decode(input_ids[0].tolist())
        if output_text.startswith(prompt_text):
            output_text = output_text[len(prompt_text):]

        return output_text.strip()

    @torch.no_grad()
    def generate_stream(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> Iterator[str]:
        """Stream generated tokens as they are produced."""
        if config is None:
            config = GenerationConfig()

        # Encode prompt
        input_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        # Generate with streaming
        generated_text = ""
        current_ids = input_ids

        past_key_values = None

        for _ in range(config.max_new_tokens):
            # Forward pass with KV-cache
            outputs = self.model(
                input_ids=current_ids if past_key_values is None else current_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True,
            )

            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]

            # Sample next token
            next_token = self._sample_next_token(logits, current_ids, config)

            # Check for EOS
            if config.eos_token_id and next_token.item() == config.eos_token_id:
                break

            # Append to sequence
            current_ids = torch.cat([current_ids, next_token.unsqueeze(0)], dim=-1)

            # Decode new token
            new_text = self.tokenizer.decode([next_token.item()])
            generated_text += new_text

            yield new_text

    def _generate_tokens(
        self,
        input_ids: Tensor,
        config: GenerationConfig,
    ) -> Tensor:
        """Core generation loop with KV-cache."""
        batch_size, prompt_len = input_ids.shape

        # Get token counts for repetition penalty
        token_counts = torch.zeros(
            (batch_size, self.tokenizer.vocab_size if hasattr(self.tokenizer, "vocab_size") else 50000),
            dtype=torch.int,
            device=self.device,
        )

        for i in range(prompt_len):
            for b in range(batch_size):
                token_counts[b, input_ids[b, i]] += 1

        past_key_values = None

        for step in range(config.max_new_tokens):
            # Forward pass
            model_inputs = input_ids if past_key_values is None else input_ids[:, -1:]

            outputs = self.model(
                input_ids=model_inputs,
                past_key_values=past_key_values,
                use_cache=True,
            )

            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]

            # Apply penalties
            if config.repetition_penalty != 1.0:
                logits = self._apply_repetition_penalty(
                    logits, input_ids, config.repetition_penalty
                )

            if config.presence_penalty != 0.0 or config.frequency_penalty != 0.0:
                logits = self._apply_frequency_penalty(
                    logits, token_counts, config.presence_penalty, config.frequency_penalty
                )

            # Sample
            next_token = self._sample_next_token(logits, input_ids, config)

            # Update counts
            for b in range(batch_size):
                token_counts[b, next_token[b].item()] += 1

            # Append
            input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)

            # Check EOS
            if config.eos_token_id and (next_token == config.eos_token_id).all():
                break

        return input_ids

    def _sample_next_token(
        self,
        logits: Tensor,
        input_ids: Tensor,
        config: GenerationConfig,
    ) -> Tensor:
        """Sample next token with various methods."""
        batch_size = logits.shape[0]

        # Temperature scaling
        if config.temperature != 1.0:
            logits = logits / config.temperature

        # Top-k filtering
        if config.top_k > 0:
            v, _ = torch.topk(logits, min(config.top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        # Top-p (nucleus) filtering
        if config.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > config.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float("-inf")

        # Min-p filtering
        if config.min_p > 0.0:
            probs = F.softmax(logits, dim=-1)
            max_probs = probs.max(dim=-1, keepdim=True)[0]
            min_p_threshold = config.min_p * max_probs
            logits[probs < min_p_threshold] = float("-inf")

        # Sample
        if config.do_sample:
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            next_token = logits.argmax(dim=-1)

        return next_token

    def _apply_repetition_penalty(
        self,
        logits: Tensor,
        input_ids: Tensor,
        penalty: float,
    ) -> Tensor:
        """Apply repetition penalty."""
        score = torch.gather(logits, 1, input_ids)
        score = torch.where(score < 0, score * penalty, score / penalty)
        logits.scatter_(1, input_ids, score)
        return logits

    def _apply_frequency_penalty(
        self,
        logits: Tensor,
        token_counts: Tensor,
        presence_penalty: float,
        frequency_penalty: float,
    ) -> Tensor:
        """Apply presence and frequency penalties."""
        presence_mask = (token_counts > 0).float()
        frequency_penalties = token_counts.float() * frequency_penalty
        presence_penalties = presence_mask * presence_penalty

        penalties = frequency_penalties + presence_penalties
        logits = logits - penalties

        return logits

    def benchmark(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        num_runs: int = 3,
    ) -> Dict[str, float]:
        """Benchmark generation speed."""
        times = []
        tokens_per_second = []

        # Warmup
        for _ in range(2):
            self.generate(prompt, GenerationConfig(max_new_tokens=max_new_tokens))

        # Benchmark
        for _ in range(num_runs):
            start = time.time()
            output = self.generate(prompt, GenerationConfig(max_new_tokens=max_new_tokens))
            elapsed = time.time() - start

            times.append(elapsed)
            tokens_per_second.append(max_new_tokens / elapsed)

        return {
            "avg_time": sum(times) / len(times),
            "avg_tokens_per_second": sum(tokens_per_second) / len(tokens_per_second),
            "min_tokens_per_second": min(tokens_per_second),
            "max_tokens_per_second": max(tokens_per_second),
        }
