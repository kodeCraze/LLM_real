"""PyTorch Dataset classes for LLM training."""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenizedDataset(Dataset):
    """
    Dataset for pretraining (next token prediction).
    Handles chunked sequences for efficient training.
    """

    def __init__(
        self,
        tokenized_data: List[Dict[str, Any]],
        max_length: int = 2048,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
    ):
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

        # Flatten and chunk data
        self.samples = self._chunk_data(tokenized_data)
        print(f"Created {len(self.samples)} training samples")

    def _chunk_data(self, tokenized_data: List[Dict]) -> List[Dict]:
        """Chunk tokenized data into fixed-length sequences."""
        all_tokens = []

        # Concatenate all tokens with EOS
        for item in tokenized_data:
            tokens = item.get("input_ids", [])
            all_tokens.extend(tokens)
            all_tokens.append(self.eos_token_id)

        # Create chunks
        samples = []
        for i in range(0, len(all_tokens), self.max_length):
            chunk = all_tokens[i : i + self.max_length + 1]  # +1 for target

            if len(chunk) > 1:  # Need at least 2 tokens
                input_ids = chunk[:-1]
                labels = chunk[1:]

                # Pad if necessary
                if len(input_ids) < self.max_length:
                    pad_len = self.max_length - len(input_ids)
                    input_ids = input_ids + [self.pad_token_id] * pad_len
                    labels = labels + [-100] * pad_len  # Ignore padding in loss

                samples.append({
                    "input_ids": input_ids[:self.max_length],
                    "labels": labels[:self.max_length],
                })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        return {
            "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
            "labels": torch.tensor(sample["labels"], dtype=torch.long),
        }


class InstructionDataset(Dataset):
    """Dataset for instruction tuning with prompt-completion pairs."""

    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: Any,
        max_length: int = 2048,
        mask_prompt: bool = True,  # Mask prompt in loss
    ):
        self.max_length = max_length
        self.mask_prompt = mask_prompt
        self.tokenizer = tokenizer

        self.samples = self._process_data(data)
        print(f"Created {len(self.samples)} instruction samples")

    def _process_data(self, data: List[Dict]) -> List[Dict]:
        """Process instruction data into tokenized format."""
        samples = []

        for item in data:
            prompt = item.get("prompt", "")
            completion = item.get("completion", item.get("output", ""))

            # Tokenize separately to handle masking
            prompt_tokens = self.tokenizer.encode(prompt)
            completion_tokens = self.tokenizer.encode(completion)

            # Combine
            full_tokens = prompt_tokens + completion_tokens

            if len(full_tokens) > self.max_length:
                full_tokens = full_tokens[:self.max_length]

            # Create labels
            labels = [-100] * len(prompt_tokens) + completion_tokens[1:]
            labels = labels[:self.max_length]

            # Pad
            if len(full_tokens) < self.max_length:
                pad_len = self.max_length - len(full_tokens)
                full_tokens = full_tokens + [self.tokenizer.pad_token_id] * pad_len
                labels = labels + [-100] * pad_len

            samples.append({
                "input_ids": full_tokens[:self.max_length],
                "labels": labels[:self.max_length],
            })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        return {
            "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
            "labels": torch.tensor(sample["labels"], dtype=torch.long),
        }


class PreferenceDataset(Dataset):
    """Dataset for DPO/RLHF training with chosen/rejected pairs."""

    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: Any,
        max_length: int = 2048,
    ):
        self.max_length = max_length
        self.tokenizer = tokenizer

        self.samples = self._process_data(data)
        print(f"Created {len(self.samples)} preference samples")

    def _process_data(self, data: List[Dict]) -> List[Dict]:
        """Process preference data."""
        samples = []

        for item in data:
            prompt = item.get("prompt", "")
            chosen = item.get("chosen", "")
            rejected = item.get("rejected", "")

            # Tokenize
            prompt_tokens = self.tokenizer.encode(prompt)
            chosen_tokens = self.tokenizer.encode(chosen)
            rejected_tokens = self.tokenizer.encode(rejected)

            # Combine and truncate
            chosen_full = (prompt_tokens + chosen_tokens)[:self.max_length]
            rejected_full = (prompt_tokens + rejected_tokens)[:self.max_length]

            # Pad
            chosen_full = self._pad(chosen_full)
            rejected_full = self._pad(rejected_full)

            samples.append({
                "prompt_input_ids": prompt_tokens,
                "chosen_input_ids": chosen_full,
                "rejected_input_ids": rejected_full,
            })

        return samples

    def _pad(self, tokens: List[int]) -> List[int]:
        """Pad sequence to max_length."""
        if len(tokens) < self.max_length:
            return tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        return tokens

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        return {
            "prompt_input_ids": torch.tensor(sample["prompt_input_ids"], dtype=torch.long),
            "chosen_input_ids": torch.tensor(sample["chosen_input_ids"], dtype=torch.long),
            "rejected_input_ids": torch.tensor(sample["rejected_input_ids"], dtype=torch.long),
        }


class CachedDataset(Dataset):
    """Dataset that loads preprocessed samples from disk cache."""

    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.index_file = self.cache_dir / "index.json"

        with open(self.index_file, "r") as f:
            self.index = json.load(f)

        self.num_samples = self.index["num_samples"]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        chunk_idx = idx // self.index["chunk_size"]
        sample_idx = idx % self.index["chunk_size"]

        chunk_file = self.cache_dir / f"chunk_{chunk_idx}.pkl"

        with open(chunk_file, "rb") as f:
            chunk = pickle.load(f)

        sample = chunk[sample_idx]
        return {
            k: torch.tensor(v, dtype=torch.long) if isinstance(v, (list, np.ndarray)) else v
            for k, v in sample.items()
        }
