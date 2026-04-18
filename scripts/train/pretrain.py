"""Pretraining script for LLM."""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from src.model.architectures.llama_model import LlamaModel, LlamaConfig
from src.model.architectures.gpt_model import GPTModel, GPTConfig
from src.tokenizer.bpe_tokenizer import BPETokenizer
from src.data.huggingface_loader import HuggingFaceDataLoader, get_recommended_pretraining_mix
from src.data.dataset import TokenizedDataset
from src.training.trainer import Trainer, TrainingConfig


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_model(config: dict):
    """Create model from config."""
    model_config = config["model"]
    arch = model_config.pop("architecture", "llama")

    if arch == "llama":
        llama_config = LlamaConfig(**model_config)
        model = LlamaModel(llama_config)
    else:
        gpt_config = GPTConfig(**model_config)
        model = GPTModel(gpt_config)

    return model


def main():
    parser = argparse.ArgumentParser(description="Pretrain LLM")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")

    # Set seed
    seed = config.get("seed", 42)
    torch.manual_seed(seed)

    # Create model
    print("Creating model...")
    model = create_model(config)
    print(f"Model parameters: {model.count_parameters():,}")

    # Load or create tokenizer
    tokenizer_path = config.get("tokenizer_path", "./tokenizer_cache/default_tokenizer.pkl")
    tokenizer = BPETokenizer()

    if os.path.exists(tokenizer_path):
        print(f"Loading tokenizer from {tokenizer_path}")
        tokenizer.load(tokenizer_path)
    else:
        print("Tokenizer not found, training new tokenizer...")
        from src.tokenizer.tokenizer_trainer import TokenizerTrainer

        trainer = TokenizerTrainer(vocab_size=config["model"]["vocab_size"])
        # Train on a sample
        sample_text = "The quick brown fox jumps over the lazy dog. " * 1000
        tokenizer = trainer.tokenizer
        tokenizer.train(sample_text, verbose=False)
        trainer.save("default_tokenizer")
        print("Tokenizer trained and saved")

    # Load data
    print("Loading training data...")
    data_config = config["data"]
    loader = HuggingFaceDataLoader(
        cache_dir="./datasets",
        num_proc=data_config.get("num_workers", 4),
        streaming=data_config.get("streaming", True),
    )

    # Load datasets
    train_dataset = get_recommended_pretraining_mix(loader, samples_per_dataset=100000)

    # Create tokenized dataset
    tokenized_train = loader.tokenize_dataset(
        train_dataset,
        tokenizer,
        max_length=data_config["max_seq_len"],
    )

    # Create PyTorch dataset
    train_data = TokenizedDataset(
        list(tokenized_train),
        max_length=data_config["max_seq_len"],
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=data_config["batch_size"],
        shuffle=True,
        num_workers=data_config.get("num_workers", 4),
        pin_memory=True,
    )

    # Create training config
    train_config = TrainingConfig(
        **config["training"],
        vocab_size=config["model"]["vocab_size"],
        d_model=config["model"]["d_model"],
        n_layers=config["model"]["n_layers"],
        n_heads=config["model"]["n_heads"],
        max_seq_len=config["model"]["max_seq_len"],
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        config=train_config,
        train_dataloader=train_loader,
        val_dataloader=None,
        tokenizer=tokenizer,
    )

    # Resume if specified
    if args.resume:
        print(f"Resuming from {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    print("\nStarting training...")
    trainer.train()

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
