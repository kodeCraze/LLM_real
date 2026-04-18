# LLM-Real Quick Start Guide

## Installation

### 1. Clone and Setup Environment

```bash
cd LLM_real
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

### 2. Prepare Tokenizer

```bash
python scripts/data_prep/prepare_tokenizer.py --vocab-size 32000 --samples 100000
```

### 3. Prepare Data (Optional - for real training)

```bash
python scripts/data_prep/prepare_fineweb.py --max-samples 1000000 --output ./processed_data/fineweb
```

## Training

### Pretraining (from scratch)

```bash
# Nano model (125M params) - good for testing
python scripts/train/pretrain.py --config configs/pretrain_nano.yaml

# Small model (350M params) - research experiments
python scripts/train/pretrain.py --config configs/pretrain_small.yaml
```

### Supervised Fine-Tuning (Instruction Following)

```bash
python scripts/train/sft.py --config configs/sft.yaml
```

### DPO/RLHF (Preference Alignment)

```bash
python scripts/train/dpo.py --config configs/dpo.yaml
```

## Inference

### Interactive Chat (CLI)

```bash
python scripts/eval/chat.py --checkpoint ./checkpoints/best.pt --temperature 0.8
```

### Web UI

```bash
# Start backend API
cd ui/backend
python main.py

# Open frontend in browser (or use live server)
# ui/frontend/index.html
```

## Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Access web UI at http://localhost
# API at http://localhost:8000
```

## AMD GPU (ROCm) Deployment

For AMD MI300X, MI250 GPUs:

```bash
# 1. Test GPU setup
python scripts/deploy/test_gpu.py --full

# 2. Install ROCm dependencies
pip install -r requirements-rocm.txt

# 3. Train (same commands, auto-detects AMD)
python scripts/train/pretrain.py --config configs/pretrain_nano.yaml

# 4. Or use Docker (ROCm image)
docker-compose -f docker-compose.yml up --build
```

See `AMD_GPU_SETUP.md` for detailed MI300X deployment guide.


## Project Structure Overview

```
LLM_real/
├── src/
│   ├── model/
│   │   ├── architectures/    # Llama, GPT models
│   │   └── layers/           # Attention, FFN, Norm
│   ├── tokenizer/            # BPE tokenizer
│   ├── data/                 # Data loading
│   ├── training/             # Training loops
│   ├── inference/            # Generation
│   └── evaluation/           # Metrics
├── scripts/
│   ├── train/               # Training scripts
│   ├── eval/                # Evaluation scripts
│   └── data_prep/           # Data preparation
├── ui/                       # Web interface
├── configs/                  # YAML configs
└── checkpoints/              # Model weights
```

## Hardware Requirements

| Stage | GPU Memory | NVIDIA | AMD |
|-------|------------|--------|-----|
| Nano (125M) | 8GB | RTX 4090 | RX 7900 XTX |
| Small (350M) | 16GB | A100 40GB | MI250 |
| Base (1B) | 40GB | 2x A100 | MI300X |
| Large (7B) | 120GB | 8x A100 | MI300X x8 |

## Key Features

- **Modern Architecture**: Llama-style with GQA, RoPE, SwiGLU, RMSNorm
- **Full Training Pipeline**: Pretraining → SFT → DPO
- **HuggingFace Integration**: Use real datasets seamlessly
- **Optimized Inference**: KV-cache, various sampling methods
- **Web UI**: Beautiful chat interface
- **Docker Support**: Easy deployment

## Next Steps

1. Train a nano model on sample data
2. Test with interactive chat
3. Scale up to real datasets
4. Fine-tune for specific tasks
5. Deploy with Docker

## Troubleshooting

- **CUDA out of memory**: Reduce batch size or use gradient accumulation
- **Tokenizer not found**: Run prepare_tokenizer.py first
- **Dataset loading issues**: Check internet connection and HF access
