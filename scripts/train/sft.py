"""Supervised Fine-Tuning script for instruction following."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from src.model.architectures.llama_model import LlamaModel, LlamaConfig
from src.model.architectures.gpt_model import GPTModel, GPTConfig
from src.tokenizer.bpe_tokenizer import BPETokenizer
from src.data.huggingface_loader import HuggingFaceDataLoader
from src.data.dataset import InstructionDataset
from src.training.sft_trainer import SFTTrainer, SFTConfig


def main():
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print("Loading model...")

    # Load checkpoint
    checkpoint_path = config["model"]["checkpoint_path"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Create model
    model_config = checkpoint.get("config")
    if hasattr(model_config, "n_kv_heads"):
        model = LlamaModel(model_config)
    else:
        model = GPTModel(model_config)

    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded model with {model.count_parameters():,} parameters")

    # Load tokenizer
    tokenizer = BPETokenizer()
    tokenizer.load("./tokenizer_cache/default_tokenizer.pkl")

    # Load instruction data
    print("Loading instruction data...")
    loader = HuggingFaceDataLoader(cache_dir="./datasets")

    all_data = []
    for dataset_name in config["data"]["datasets"]:
        try:
            dataset = loader.load_instruction_data(dataset_name, max_samples=50000)
            all_data.extend(list(dataset))
        except Exception as e:
            print(f"Could not load {dataset_name}: {e}")

    # Split train/val
    split_idx = int(len(all_data) * 0.95)
    train_data = all_data[:split_idx]
    val_data = all_data[split_idx:]

    # Create datasets
    train_dataset = InstructionDataset(
        train_data,
        tokenizer,
        max_length=config["data"]["max_seq_len"],
        mask_prompt=config["data"].get("mask_prompt", True),
    )

    val_dataset = InstructionDataset(
        val_data,
        tokenizer,
        max_length=config["data"]["max_seq_len"],
        mask_prompt=config["data"].get("mask_prompt", True),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"].get("num_workers", 4),
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"].get("num_workers", 4),
        pin_memory=True,
    )

    # Create trainer
    train_config = SFTConfig(
        **config["training"],
        use_lora=config["sft"].get("use_lora", False),
        lora_r=config["sft"].get("lora_r", 16),
        lora_alpha=config["sft"].get("lora_alpha", 32),
        lora_dropout=config["sft"].get("lora_dropout", 0.05),
        lora_target_modules=config["sft"].get("lora_target_modules"),
        vocab_size=model.config.vocab_size,
        d_model=model.config.d_model,
        n_layers=model.config.n_layers,
        n_heads=model.config.n_heads,
        max_seq_len=model.config.max_seq_len,
    )

    trainer = SFTTrainer(
        model=model,
        config=train_config,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        tokenizer=tokenizer,
    )

    print("\nStarting SFT training...")
    trainer.train()

    print("\nSFT complete!")


if __name__ == "__main__":
    main()
