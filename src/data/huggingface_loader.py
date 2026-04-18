"""Load and process HuggingFace datasets for LLM training."""

import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Callable, Any

import numpy as np
from datasets import load_dataset, Dataset, IterableDataset, concatenate_datasets
from tqdm import tqdm


class HuggingFaceDataLoader:
    """
    Unified data loader for various HuggingFace datasets.
    Supports pretraining, instruction tuning, and RLHF datasets.
    """

    # Recommended datasets for different stages
    PRETRAINING_DATASETS = {
        "fineweb": "HuggingFaceFW/fineweb",
        "slimpajama": "cerebras/SlimPajama-627B",
        "pile": "EleutherAI/pile",
        "the_stack": "bigcode/the-stack",
        "starcoder": "bigcode/starcoderdata",
    }

    INSTRUCTION_DATASETS = {
        "ultrachat": "HuggingFaceH4/ultrachat_200k",
        "openhermes": "teknium/OpenHermes-2.5",
        "alpaca": "tatsu-lab/alpaca",
        "dolly": "databricks/databricks-dolly-15k",
        "sharegpt": "Aeala/ShareGPT_Vicuna_unfiltered",
        "code_alpaca": "sahil2801/CodeAlpaca-20k",
    }

    PREFERENCE_DATASETS = {
        "hh_rlhf": "Anthropic/hh-rlhf",
        "shp": "stanfordnlp/SHP",
        "alpaca_farm": "tatsu-lab/alpaca_farm",
        "ultrafeedback": "openbmb/UltraFeedback",
    }

    def __init__(
        self,
        cache_dir: str = "./datasets",
        num_proc: int = 4,
        streaming: bool = False,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.num_proc = num_proc
        self.streaming = streaming

    def load_pretraining_data(
        self,
        dataset_name: str,
        split: str = "train",
        text_column: str = "text",
        max_samples: Optional[int] = None,
        min_length: int = 100,
        max_length: int = 100000,
    ) -> Dataset:
        """
        Load pretraining dataset (next token prediction).

        Args:
            dataset_name: Name of HF dataset or key from PRETRAINING_DATASETS
            split: Dataset split
            text_column: Column containing text
            max_samples: Limit number of samples
            min_length: Minimum text length
            max_length: Maximum text length
        """
        # Map short name to full name
        if dataset_name in self.PRETRAINING_DATASETS:
            dataset_name = self.PRETRAINING_DATASETS[dataset_name]

        print(f"Loading pretraining dataset: {dataset_name}")

        # Load dataset
        if self.streaming:
            dataset = load_dataset(
                dataset_name,
                split=split,
                streaming=True,
                cache_dir=str(self.cache_dir),
            )
        else:
            dataset = load_dataset(
                dataset_name,
                split=split,
                cache_dir=str(self.cache_dir),
                trust_remote_code=True,
            )

        # Filter by length
        def filter_length(example):
            text = example.get(text_column, "")
            return min_length <= len(text) <= max_length

        if not self.streaming:
            dataset = dataset.filter(filter_length, num_proc=self.num_proc)

        # Limit samples if specified
        if max_samples and not self.streaming:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        print(f"Loaded {len(dataset) if not self.streaming else 'streaming'} samples")
        return dataset

    def load_instruction_data(
        self,
        dataset_name: str,
        template_format: str = "alpaca",  # alpaca, chatml, vicuna
        max_samples: Optional[int] = None,
    ) -> Dataset:
        """
        Load instruction tuning dataset.

        Args:
            dataset_name: Name of HF dataset
            template_format: Conversation format template
            max_samples: Limit number of samples
        """
        if dataset_name in self.INSTRUCTION_DATASETS:
            dataset_name = self.INSTRUCTION_DATASETS[dataset_name]

        print(f"Loading instruction dataset: {dataset_name}")

        dataset = load_dataset(
            dataset_name,
            split="train",
            cache_dir=str(self.cache_dir),
            trust_remote_code=True,
        )

        # Format based on dataset type
        dataset = self._format_instruction_dataset(dataset, dataset_name, template_format)

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        print(f"Loaded {len(dataset)} instruction samples")
        return dataset

    def load_preference_data(
        self,
        dataset_name: str,
        max_samples: Optional[int] = None,
    ) -> Dataset:
        """Load preference dataset for RLHF/DPO training."""
        if dataset_name in self.PREFERENCE_DATASETS:
            dataset_name = self.PREFERENCE_DATASETS[dataset_name]

        print(f"Loading preference dataset: {dataset_name}")

        dataset = load_dataset(
            dataset_name,
            split="train",
            cache_dir=str(self.cache_dir),
            trust_remote_code=True,
        )

        # Format to unified preference format
        dataset = self._format_preference_dataset(dataset, dataset_name)

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        print(f"Loaded {len(dataset)} preference samples")
        return dataset

    def _format_instruction_dataset(
        self, dataset: Dataset, dataset_name: str, template: str
    ) -> Dataset:
        """Format instruction dataset to unified format."""

        def format_alpaca(example):
            """Alpaca format: instruction + input -> output."""
            instruction = example.get("instruction", "")
            input_text = example.get("input", "")
            output = example.get("output", "")

            if input_text:
                prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"
            else:
                prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

            return {
                "prompt": prompt,
                "completion": output,
                "text": prompt + output,
            }

        def format_conversation(example):
            """Chat/conversation format."""
            messages = example.get("messages", example.get("conversations", []))

            text_parts = []
            for msg in messages:
                role = msg.get("from", msg.get("role", ""))
                content = msg.get("value", msg.get("content", ""))

                if role in ["human", "user", "instruction"]:
                    text_parts.append(f"User: {content}")
                elif role in ["gpt", "assistant", "response"]:
                    text_parts.append(f"Assistant: {content}")

            full_text = "\n\n".join(text_parts)

            # Extract last assistant response as completion
            parts = full_text.rsplit("Assistant: ", 1)
            if len(parts) == 2:
                prompt = parts[0] + "Assistant: "
                completion = parts[1]
            else:
                prompt = full_text
                completion = ""

            return {
                "prompt": prompt,
                "completion": completion,
                "text": full_text,
            }

        # Choose formatter based on dataset structure
        if "instruction" in dataset.column_names:
            formatter = format_alpaca
        else:
            formatter = format_conversation

        dataset = dataset.map(formatter, remove_columns=dataset.column_names)
        return dataset

    def _format_preference_dataset(self, dataset: Dataset, dataset_name: str) -> Dataset:
        """Format preference dataset to unified format: prompt, chosen, rejected."""

        def format_hh_rlhf(example):
            """Format Anthropic HH-RLHF."""
            # HH-RLHF has chosen and rejected responses
            chosen = example.get("chosen", "")
            rejected = example.get("rejected", "")

            # Extract prompt (shared prefix)
            min_len = min(len(chosen), len(rejected))
            prompt_len = 0
            for i in range(min_len):
                if chosen[i] != rejected[i]:
                    prompt_len = i
                    break

            prompt = chosen[:prompt_len]
            chosen_resp = chosen[prompt_len:]
            rejected_resp = rejected[prompt_len:]

            return {
                "prompt": prompt,
                "chosen": chosen_resp,
                "rejected": rejected_resp,
            }

        def format_ultrafeedback(example):
            """Format UltraFeedback."""
            return {
                "prompt": example.get("instruction", ""),
                "chosen": example.get("chosen_response", ""),
                "rejected": example.get("rejected_response", ""),
            }

        # Detect format and apply
        if "chosen" in dataset.column_names and "rejected" in dataset.column_names:
            formatter = format_hh_rlhf
        elif "chosen_response" in dataset.column_names:
            formatter = format_ultrafeedback
        else:
            # Generic fallback
            def generic_format(example):
                return {
                    "prompt": example.get("prompt", example.get("instruction", "")),
                    "chosen": example.get("chosen", ""),
                    "rejected": example.get("rejected", ""),
                }
            formatter = generic_format

        dataset = dataset.map(formatter, remove_columns=dataset.column_names)
        return dataset

    def tokenize_dataset(
        self,
        dataset: Dataset,
        tokenizer: Any,
        max_length: int = 2048,
        text_column: str = "text",
    ) -> Dataset:
        """Tokenize dataset for training."""

        def tokenize_function(examples):
            texts = examples[text_column]
            tokenized = tokenizer(
                texts,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_special_tokens_mask=False,
            )
            return tokenized

        tokenized = dataset.map(
            tokenize_function,
            batched=True,
            num_proc=self.num_proc,
            remove_columns=dataset.column_names,
        )

        return tokenized

    def create_dataloaders(
        self,
        dataset: Dataset,
        batch_size: int = 8,
        max_length: int = 2048,
        num_workers: int = 4,
    ) -> Iterator:
        """Create PyTorch DataLoader from dataset."""
        from torch.utils.data import DataLoader

        def collate_fn(examples):
            """Collate and pad batches."""
            import torch

            input_ids = [torch.tensor(ex["input_ids"]) for ex in examples]
            attention_mask = [torch.tensor(ex.get("attention_mask", [1] * len(ex["input_ids"]))) for ex in examples]

            # Pad sequences
            max_len = max(len(ids) for ids in input_ids)
            pad_token_id = 0  # Should be tokenizer.pad_token_id

            padded_ids = []
            padded_mask = []
            for ids, mask in zip(input_ids, attention_mask):
                pad_len = max_len - len(ids)
                padded_ids.append(torch.cat([ids, torch.full((pad_len,), pad_token_id)]))
                padded_mask.append(torch.cat([mask, torch.zeros(pad_len)]))

            return {
                "input_ids": torch.stack(padded_ids),
                "attention_mask": torch.stack(padded_mask),
                "labels": torch.stack(padded_ids),  # For LM loss
            }

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )


def get_recommended_pretraining_mix(
    loader: HuggingFaceDataLoader,
    samples_per_dataset: int = 100000,
) -> Dataset:
    """Create a recommended pretraining mix of multiple datasets."""

    datasets_to_mix = [
        ("fineweb", samples_per_dataset),
        ("slimpajama", samples_per_dataset // 2),
    ]

    loaded_datasets = []
    for name, num_samples in datasets_to_mix:
        try:
            ds = loader.load_pretraining_data(name, max_samples=num_samples)
            loaded_datasets.append(ds)
        except Exception as e:
            print(f"Could not load {name}: {e}")

    if loaded_datasets:
        # Interleave datasets
        mixed = concatenate_datasets(loaded_datasets)
        mixed = mixed.shuffle(seed=42)
        return mixed
    else:
        raise RuntimeError("Could not load any datasets")
