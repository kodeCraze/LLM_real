"""Train tokenizer on large datasets from HuggingFace."""

import os
from pathlib import Path
from typing import Iterator, Optional

from datasets import load_dataset
from tqdm import tqdm

from src.tokenizer.bpe_tokenizer import BPETokenizer


class TokenizerTrainer:
    """Train BPE tokenizer on HuggingFace datasets."""

    def __init__(self, vocab_size: int = 32000, cache_dir: str = "tokenizer_cache"):
        self.vocab_size = vocab_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.tokenizer = BPETokenizer(vocab_size=vocab_size)

    def train_from_huggingface(
        self,
        dataset_name: str,
        text_column: str = "text",
        split: str = "train",
        streaming: bool = True,
        num_samples: int = 100000,
        sample_length: int = 10000,
    ) -> BPETokenizer:
        """
        Train tokenizer on HuggingFace dataset.

        Args:
            dataset_name: HuggingFace dataset name
            text_column: Column containing text
            split: Dataset split to use
            streaming: Use streaming for large datasets
            num_samples: Number of samples to use for training
            sample_length: Max characters per sample
        """
        print(f"Loading dataset: {dataset_name}")
        dataset = load_dataset(dataset_name, split=split, streaming=streaming)

        # Collect text samples
        print(f"Collecting {num_samples} samples...")
        text_samples = []

        for i, example in enumerate(tqdm(dataset, total=num_samples, desc="Loading samples")):
            if i >= num_samples:
                break

            text = example.get(text_column, "")
            if text:
                # Truncate to sample_length
                text_samples.append(text[:sample_length])

        # Combine all text
        training_text = "\n".join(text_samples)
        print(f"Training text size: {len(training_text):,} characters")

        # Train tokenizer
        print("Training BPE tokenizer...")
        self.tokenizer.train(training_text, verbose=True)

        print(f"Final vocab size: {len(self.tokenizer)}")
        return self.tokenizer

    def train_on_files(self, file_paths: list, verbose: bool = True) -> BPETokenizer:
        """Train tokenizer on local text files."""
        all_text = []
        for path in tqdm(file_paths, desc="Loading files"):
            with open(path, "r", encoding="utf-8") as f:
                all_text.append(f.read())

        training_text = "\n".join(all_text)
        print(f"Training text size: {len(training_text):,} characters")

        self.tokenizer.train(training_text, verbose=verbose)
        return self.tokenizer

    def save(self, name: str):
        """Save trained tokenizer."""
        save_path = self.cache_dir / f"{name}.pkl"
        self.tokenizer.save(str(save_path))
        print(f"Tokenizer saved to: {save_path}")

        # Also save as JSON for HuggingFace compatibility
        json_path = self.cache_dir / f"{name}_hf.json"
        self.tokenizer.save_json(str(json_path))
        print(f"HuggingFace tokenizer saved to: {json_path}")

    def load(self, name: str) -> BPETokenizer:
        """Load trained tokenizer."""
        load_path = self.cache_dir / f"{name}.pkl"
        self.tokenizer.load(str(load_path))
        return self.tokenizer


def create_default_tokenizer():
    """Create a default tokenizer trained on SlimPajama sample."""
    trainer = TokenizerTrainer(vocab_size=32000)

    # Try to train on SlimPajama, fallback to simple corpus
    try:
        tokenizer = trainer.train_from_huggingface(
            "cerebras/SlimPajama-627B",
            text_column="text",
            split="train",
            streaming=True,
            num_samples=50000,
        )
    except Exception as e:
        print(f"Could not load SlimPajama: {e}")
        print("Training on sample text...")

        # Simple training corpus
        sample_text = """
        The quick brown fox jumps over the lazy dog.
        Machine learning is a subset of artificial intelligence.
        Large language models have revolutionized natural language processing.
        The transformer architecture was introduced in the "Attention Is All You Need" paper.
        Python is a popular programming language for data science.
        Deep learning networks consist of multiple layers of artificial neurons.
        Neural networks are inspired by biological neural networks in the brain.
        Natural language processing enables computers to understand human language.
        Computer vision allows machines to interpret and analyze visual information.
        Reinforcement learning involves agents learning to make decisions through trial and error.
        """ * 10000

        tokenizer = trainer.tokenizer
        tokenizer.train(sample_text, verbose=True)

    trainer.save("default_tokenizer")
    return tokenizer


if __name__ == "__main__":
    tokenizer = create_default_tokenizer()

    # Test
    test_text = "Hello, world! This is a test."
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)

    print(f"\nTest encoding/decoding:")
    print(f"Original: {test_text}")
    print(f"Tokens: {tokens}")
    print(f"Decoded: {decoded}")
