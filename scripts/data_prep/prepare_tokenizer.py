"""Train tokenizer on HuggingFace datasets."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import argparse
from src.tokenizer.tokenizer_trainer import TokenizerTrainer


def main():
    parser = argparse.ArgumentParser(description="Train tokenizer")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--dataset", type=str, default="cerebras/SlimPajama-627B")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--cache-dir", type=str, default="./tokenizer_cache")
    args = parser.parse_args()

    trainer = TokenizerTrainer(
        vocab_size=args.vocab_size,
        cache_dir=args.cache_dir,
    )

    print(f"Training tokenizer with vocab size {args.vocab_size}...")

    try:
        tokenizer = trainer.train_from_huggingface(
            dataset_name=args.dataset,
            text_column="text",
            split="train",
            streaming=True,
            num_samples=args.samples,
        )
    except Exception as e:
        print(f"Could not load dataset: {e}")
        print("Training on sample text instead...")

        # Simple sample text
        sample = "The quick brown fox jumps over the lazy dog. " * 5000
        tokenizer = trainer.tokenizer
        tokenizer.train(sample, verbose=True)

    # Save
    trainer.save("default_tokenizer")

    # Test
    test_text = "Hello, world! This is a test of the tokenizer."
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)

    print(f"\nTokenizer test:")
    print(f"Original: {test_text}")
    print(f"Tokens: {tokens}")
    print(f"Token count: {len(tokens)}")
    print(f"Decoded: {decoded}")


if __name__ == "__main__":
    main()
