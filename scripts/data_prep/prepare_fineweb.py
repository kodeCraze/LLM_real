"""Prepare FineWeb dataset for training."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from datasets import load_dataset
from tqdm import tqdm
import json


def prepare_fineweb(
    output_dir: str = "./processed_data/fineweb",
    max_samples: int = 1000000,
    min_score: float = 3.0,  # FineWeb quality score
):
    """Download and prepare FineWeb dataset."""
    os.makedirs(output_dir, exist_ok=True)

    print("Loading FineWeb dataset...")
    # FineWeb has quality scores, we'll filter for higher quality
    dataset = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True)

    print(f"Processing up to {max_samples} samples...")
    processed = []

    for i, example in enumerate(tqdm(dataset, total=max_samples, desc="Processing")):
        if i >= max_samples:
            break

        # FineWeb includes metadata
        text = example.get("text", "")
        score = example.get("metadata", {}).get("language_score", 0)

        if len(text) > 500 and score >= min_score:
            processed.append({
                "text": text,
                "id": example.get("id", i),
                "language_score": score,
            })

    # Save in shards
    shard_size = 10000
    num_shards = (len(processed) + shard_size - 1) // shard_size

    print(f"Saving {len(processed)} samples in {num_shards} shards...")

    for shard_idx in tqdm(range(num_shards), desc="Saving shards"):
        start = shard_idx * shard_size
        end = min((shard_idx + 1) * shard_size, len(processed))
        shard = processed[start:end]

        output_path = Path(output_dir) / f"shard_{shard_idx:05d}.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for item in shard:
                f.write(json.dumps(item) + "\n")

    # Save metadata
    metadata = {
        "total_samples": len(processed),
        "num_shards": num_shards,
        "shard_size": shard_size,
        "min_score": min_score,
    }
    with open(Path(output_dir) / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done! Saved {len(processed)} samples to {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="./processed_data/fineweb")
    parser.add_argument("--max-samples", type=int, default=1000000)
    parser.add_argument("--min-score", type=float, default=3.0)
    args = parser.parse_args()

    prepare_fineweb(args.output, args.max_samples, args.min_score)
