"""Interactive chat script."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import argparse
import torch

from src.model.architectures.llama_model import LlamaModel, LlamaConfig
from src.model.architectures.gpt_model import GPTModel, GPTConfig
from src.tokenizer.bpe_tokenizer import BPETokenizer
from src.inference.generator import TextGenerator, GenerationConfig
from src.inference.chat_engine import ChatEngine


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint.get("config")
    if hasattr(config, "n_kv_heads"):
        model = LlamaModel(config)
    else:
        model = GPTModel(config)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, config


def main():
    parser = argparse.ArgumentParser(description="Interactive chat with LLM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--tokenizer", type=str, default="./tokenizer_cache/default_tokenizer.pkl")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    # Load model
    model, config = load_model(args.checkpoint, args.device)
    print(f"Loaded model with {model.count_parameters():,} parameters")

    # Load tokenizer
    tokenizer = BPETokenizer()
    tokenizer.load(args.tokenizer)

    # Create generator and chat engine
    generator = TextGenerator(model, tokenizer, device=args.device)
    chat_engine = ChatEngine(generator, template="chatml", max_history=10)

    # Create session
    session_id = chat_engine.create_session()

    print("\n" + "=" * 50)
    print(" LLM-Real Chat Interface")
    print(" Type 'quit' or 'exit' to end")
    print(" Type 'clear' to clear history")
    print(" Type 'settings' to see current settings")
    print("=" * 50 + "\n")

    gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=0.9,
        top_k=50,
        eos_token_id=tokenizer.eos_token_id,
    )

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["quit", "exit", "q"]:
                print("\nGoodbye!")
                break

            if user_input.lower() == "clear":
                chat_engine.clear_history(session_id)
                print("Chat history cleared.")
                continue

            if user_input.lower() == "settings":
                print(f"\nCurrent settings:")
                print(f"  Temperature: {gen_config.temperature}")
                print(f"  Max tokens: {gen_config.max_new_tokens}")
                print(f"  Top P: {gen_config.top_p}")
                print(f"  Top K: {gen_config.top_k}")
                continue

            # Generate response
            print("\nAssistant: ", end="", flush=True)

            response = chat_engine.chat(session_id, user_input, gen_config)
            print(response)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()
