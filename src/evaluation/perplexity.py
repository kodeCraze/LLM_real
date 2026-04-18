"""Perplexity evaluation."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import math


def evaluate_perplexity(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
) -> float:
    """
    Evaluate perplexity on a dataset.
    Perplexity = exp(avg cross-entropy loss)
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs["loss"]

            # Count non-padding tokens
            mask = labels != -100
            num_tokens = mask.sum().item()

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    return perplexity


def evaluate_perplexity_streaming(
    model: nn.Module,
    texts: list,
    tokenizer,
    max_length: int = 2048,
    device: str = "cuda",
) -> float:
    """Evaluate perplexity on a list of texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in tqdm(texts, desc="Evaluating"):
            tokens = tokenizer.encode(text)
            if len(tokens) > max_length:
                tokens = tokens[:max_length]

            input_ids = torch.tensor([tokens[:-1]], device=device)
            labels = torch.tensor([tokens[1:]], device=device)

            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs["loss"]

            total_loss += loss.item() * (len(tokens) - 1)
            total_tokens += len(tokens) - 1

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)

    return perplexity
