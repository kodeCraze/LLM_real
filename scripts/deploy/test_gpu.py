"""Test GPU setup and verify LLM-Real can use the GPU."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import torch
import argparse


def test_gpu():
    """Test GPU availability and PyTorch ROCm support."""
    print("=" * 60)
    print("LLM-Real GPU Test")
    print("=" * 60)

    # PyTorch version
    print(f"\n1. PyTorch Version: {torch.__version__}")

    # ROCm version (for AMD)
    if hasattr(torch.version, 'hip') and torch.version.hip:
        print(f"2. ROCm Version: {torch.version.hip}")
        print("   ✓ PyTorch is built with ROCm support")
    else:
        print("2. ROCm Version: Not detected (NVIDIA CUDA build?)")

    # CUDA availability
    print(f"\n3. CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"4. GPU Count: {gpu_count}")

        for i in range(gpu_count):
            name = torch.cuda.get_device_name(i)
            props = torch.cuda.get_device_properties(i)
            mem = props.total_memory / 1e9  # Convert to GB

            print(f"\n   GPU {i}:")
            print(f"   - Name: {name}")
            print(f"   - Memory: {mem:.1f} GB")
            print(f"   - Compute Capability: {props.major}.{props.minor}")

            # Detect GPU type
            is_amd = "AMD" in name or "MI" in name or "Radeon" in name
            is_nvidia = "NVIDIA" in name or "A100" in name or "H100" in name or "RTX" in name or "Tesla" in name

            if is_amd:
                print(f"   - Type: AMD GPU (ROCm)")
            elif is_nvidia:
                print(f"   - Type: NVIDIA GPU (CUDA)")
            else:
                print(f"   - Type: Unknown")

        # Test tensor operations
        print("\n5. Testing GPU tensor operations...")
        try:
            # Create tensors on GPU
            a = torch.randn(1000, 1000, device='cuda')
            b = torch.randn(1000, 1000, device='cuda')

            # Matrix multiplication
            c = torch.matmul(a, b)

            print(f"   ✓ Matrix multiplication successful")
            print(f"   - Result shape: {c.shape}")
            print(f"   - Result device: {c.device}")

            # Test memory allocation
            print("\n6. Testing memory allocation...")
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"   - Allocated: {allocated:.2f} GB")
            print(f"   - Reserved: {reserved:.2f} GB")

            print("\n" + "=" * 60)
            print("✓ GPU Test PASSED - Ready for training/inference")
            print("=" * 60)
            return True

        except Exception as e:
            print(f"\n   ✗ GPU operation failed: {e}")
            print("\n" + "=" * 60)
            print("✗ GPU Test FAILED")
            print("=" * 60)
            return False

    else:
        print("\n   ✗ No GPU detected - will use CPU (slow)")
        print("\n" + "=" * 60)
        print("! GPU Test WARNING - CPU only mode")
        print("=" * 60)
        return False


def test_model_creation():
    """Test creating a small model on GPU."""
    from src.model.architectures.llama_model import LlamaModel, LlamaConfig

    print("\n7. Testing model creation on GPU...")

    config = LlamaConfig(
        vocab_size=1000,  # Small for testing
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=512,
    )

    model = LlamaModel(config)

    if torch.cuda.is_available():
        model = model.cuda()
        print(f"   ✓ Model created on GPU")
        print(f"   - Parameters: {model.count_parameters():,}")

        # Test forward pass
        batch_size = 2
        seq_len = 64
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device='cuda')

        with torch.no_grad():
            outputs = model(input_ids)

        print(f"   ✓ Forward pass successful")
        print(f"   - Logits shape: {outputs['logits'].shape}")

        # Memory usage
        mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"   - GPU memory used: {mem:.2f} GB")

        return True
    else:
        print("   ! Skipping (no GPU)")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Run full model test")
    args = parser.parse_args()

    gpu_ok = test_gpu()

    if args.full and gpu_ok:
        try:
            model_ok = test_model_creation()
            if model_ok:
                print("\n✓ All tests passed - Ready for LLM-Real!")
        except Exception as e:
            print(f"\n✗ Model test failed: {e}")
