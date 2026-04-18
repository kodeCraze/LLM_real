# LLM-Real: Build Production-Grade LLM from Scratch

A comprehensive implementation of a modern Large Language Model from ground zero to 2026-level capabilities.

## Project Overview

This project demonstrates building a full-scale LLM with:
- **Modern Architecture**: Decoder-only transformer with Grouped Query Attention, RoPE, RMSNorm, SwiGLU
- **Real Datasets**: Integration with HuggingFace datasets for pretraining and instruction tuning
- **Training Pipeline**: Full pretraining → SFT → DPO/RLHF alignment
- **Inference Optimization**: KV-cache, speculative decoding, quantization
- **Web UI**: Production-ready chat interface

## Project Structure

```
LLM_real/
├── src/
│   ├── model/              # Neural network architectures
│   │   ├── layers/         # Attention, FFN, embeddings
│   │   └── architectures/  # GPT, Llama-style models
│   ├── tokenizer/          # BPE/SentencePiece tokenization
│   ├── data/               # Data loading and preprocessing
│   ├── training/           # Training loops, optimizers, schedulers
│   ├── inference/          # Optimized generation
│   ├── evaluation/         # Benchmarks and metrics
│   ├── quantization/       # INT8/INT4/GPTQ quantization
│   └── utils/              # Common utilities
├── scripts/                # Executable scripts
│   ├── train/             # Training scripts
│   ├── eval/              # Evaluation scripts
│   ├── data_prep/         # Data preparation
│   └── deploy/            # Deployment scripts
├── ui/                     # Web interface
│   ├── backend/           # FastAPI server
│   └── frontend/          # React/Next.js frontend
├── configs/               # YAML configuration files
├── checkpoints/           # Model checkpoints
├── data/                  # Local datasets
└── requirements.txt       # Dependencies

```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

```bash
python scripts/data_prep/prepare_fineweb.py
```

### 3. Train Model

```bash
# Pretraining
python scripts/train/pretrain.py --config configs/pretrain_small.yaml

# Instruction tuning
python scripts/train/sft.py --config configs/sft.yaml

# RLHF alignment
python scripts/train/dpo.py --config configs/dpo.yaml
```

### 4. Run Inference

```bash
# CLI
python scripts/eval/chat.py --checkpoint checkpoints/final

# Web UI
python ui/backend/main.py
```

## Model Configurations

| Model | Params | Context | Use Case | Est. Training Time (MI300X) |
|-------|--------|---------|----------|---------------------------|
| Nano | 125M | 2K | Development/Testing | 2-4 hours |
| Small | 350M | 4K | Research Experiments | 8-12 hours |
| Base | 1B | 8K | Production Assistant | 1-2 days |
| Large | 7B | 16K | Advanced Reasoning | 1-2 weeks |

## Hardware Requirements & Cloud Costs

### Local GPUs
| Stage | Minimum | Recommended |
|-------|---------|-------------|
| Nano | 8GB GPU | RTX 4090 |
| Small | 16GB GPU | RTX 4090 / A100 40GB |
| Base | 40GB GPU | A100 80GB |
| Large | 80GB GPU | 2x A100 80GB |

### Cloud GPUs (DigitalOcean)
| Model | AMD MI300X (192GB) | Cost |
|-------|---------------------|------|
| Nano | Single GPU | ~$0.50/hr |
| Small | Single GPU | ~$1.00/hr |
| **Base** | **Single GPU** ⭐ | **$1.99/hr** |
| Large | x8 Multi-GPU | $15.92/hr |

⭐ **Recommended**: MI300X Single GPU at $1.99/hr - perfect for 1-3B parameter models with 192GB VRAM

## Training Pipeline

1. **Pretraining**: Next-token prediction on web-scale data (FineWeb, SlimPajama)
2. **SFT**: Instruction following on chat datasets (UltraChat, OpenHermes)
3. **DPO/RLHF**: Preference optimization for safety and helpfulness

## Roadmap

- [x] Project structure
- [x] Core tokenizer (BPE)
- [x] Transformer architecture
- [ ] Data pipeline
- [ ] Training engine
- [ ] Fine-tuning pipeline
- [ ] Inference optimization
- [ ] Web UI
- [ ] Evaluation suite
- [ ] Quantization

## License

MIT License

## Acknowledgments

- Inspired by Llama, GPT-NeoX, and nanoGPT
- Uses HuggingFace datasets and tokenizers
- Built with PyTorch and Lightning
