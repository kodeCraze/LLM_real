# AMD GPU (ROCm) Setup Guide

This guide covers deployment on AMD GPUs (MI300X, MI250, etc.) using ROCm.

## DigitalOcean GPU Droplet Setup

### 1. Choose Your Configuration

Based on the screenshot, select:
- **GPU**: MI300X (1 GPU, 192 GB VRAM) - $1.99/hr ⭐ **RECOMMENDED**
- **Alternative**: MI300X x8 (8 GPUs, 15 TB VRAM) - $15.92/hr for large-scale training
- **Image**: ROCm™ Software 7.2 (or PyTorch 2.6.0 - ROCm 7.0)
- **SSH Key**: Add your SSH key for access

### 2. SSH into Droplet

```bash
ssh root@<your-droplet-ip>
```

### 3. Verify ROCm Installation

```bash
# Check ROCm version
rocm-smi

# Check PyTorch sees the GPU
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'ROCm: {torch.version.hip}'); print(f'GPUs: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
```

Expected output (single GPU):
```
PyTorch: 2.6.0+rocm6.2
ROCm: 6.2.0
GPUs: 1
GPU 0: AMD MI300X
```

### 4. Setup LLM-Real

```bash
# Clone repository
git clone <your-repo> LLM_real
cd LLM_real

# Install dependencies (ROCm versions)
pip install -r requirements-rocm.txt

# Verify installation
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 5. Run Training (Single MI300X)

```bash
# Pretrain nano model (125M params) - fast, good for testing
python scripts/train/pretrain.py --config configs/pretrain_nano.yaml

# Pretrain optimized for MI300X single GPU (350M-1B params)
python scripts/train/pretrain.py --config configs/pretrain_mi300x.yaml

# Multi-GPU training (only if using x8 configuration)
# torchrun --nproc_per_node=8 scripts/train/pretrain.py --config configs/pretrain_small.yaml
```

### 6. Run Inference Server

```bash
# Start API server
python ui/backend/main.py

# Or use Docker
docker-compose up -d
```

## Docker Deployment

```bash
# Build ROCm image
docker build -t llm-real-rocm .

# Run with ROCm support
docker run -it --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -p 8000:8000 \
  -v $(pwd)/checkpoints:/app/checkpoints \
  -e HSA_OVERRIDE_GFX_VERSION=11.0.0 \
  llm-real-rocm
```

## Key Differences from NVIDIA

| Feature | NVIDIA (CUDA) | AMD (ROCm) |
|---------|---------------|------------|
| Device name | `cuda` | `cuda` (ROCm uses same API) |
| Flash Attention | Available | Not available (use standard attention) |
| Mixed precision | `torch.cuda.amp` | `torch.cuda.amp` (works with ROCm) |
| Multi-GPU | NCCL | RCCL (compatible) |
| Docker base | `nvidia/cuda` | `rocm/pytorch` |

## Environment Variables

```bash
# Required for MI300X
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx1100

# Optional: limit to specific GPUs
export CUDA_VISIBLE_DEVICES=0,1,2,3  # Same as CUDA
```

## Performance Tips (Single MI300X)

1. **Large batch sizes**: With 192GB VRAM, use batch_size=32-64 for faster training
2. **Disable gradient checkpointing**: You have plenty of memory, set `gradient_checkpointing: false`
3. **Mixed precision**: BF16 is well-supported on MI300X, keep `mixed_precision: true`
4. **Larger models**: Single MI300X can train up to 3-4B parameter models
5. **Sequence length**: Can use longer contexts (8K-16K) with this much VRAM

## Troubleshooting

### GPU not detected
```bash
# Check ROCm
rocm-smi

# Check PyTorch
python -c "import torch; print(torch.cuda.is_available())"

# If false, reinstall PyTorch with ROCm
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.0
```

### Out of memory
- Reduce batch size in config
- Enable gradient checkpointing: `gradient_checkpointing: true`
- Use smaller model (nano vs small)

### Slow performance
- Verify ROCm is using GPU: `rocm-smi` should show activity
- Check PyTorch is compiled for your GPU arch (gfx1100 for MI300X)

## MI300X Specifications

### Single GPU (Recommended)
- **VRAM**: 192 GB
- **TFLOPS**: ~160 TF (FP16)
- **Ideal for**: Models up to 3-4B parameters, long context training
- **Cost**: $1.99/hr (as of screenshot)
- **Best value**: Most cost-effective for small-to-medium models

### x8 Multi-GPU (For large scale)
- **Total VRAM**: 15 TB (8 × 192 GB)
- **TFLOPS**: ~1.3 PF (FP16)
- **Ideal for**: Large model training (7B+ parameters)
- **Cost**: $15.92/hr

## Recommended Configurations

### Nano (125M) - Single MI300X
```yaml
batch_size: 32
gradient_accumulation_steps: 2
```

### Small (350M) - Single MI300X
```yaml
batch_size: 16
gradient_accumulation_steps: 4
```

### Base (1B) - Single MI300X
```yaml
batch_size: 16
gradient_accumulation_steps: 4
device: "cuda"
gradient_checkpointing: false  # Plenty of memory
```

### Large (3B) - Single MI300X
```yaml
batch_size: 8
gradient_accumulation_steps: 8
device: "cuda"
gradient_checkpointing: true
```

## Monitoring

```bash
# Watch GPU utilization
watch -n 1 rocm-smi

# Watch memory
rocm-smi --showmeminfo

# PyTorch memory stats
python -c "import torch; print(torch.cuda.memory_summary())"
```
