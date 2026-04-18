#!/bin/bash
# Deploy LLM-Real on DigitalOcean MI300X GPU Droplet
# Single GPU (192GB VRAM) - $1.99/hr

set -e

echo "=========================================="
echo "LLM-Real Deployment on DigitalOcean MI300X"
echo "=========================================="

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if running on GPU droplet
echo -e "${YELLOW}Step 1: Checking GPU...${NC}"
if command -v rocm-smi &> /dev/null; then
    echo -e "${GREEN}✓ ROCm detected${NC}"
    rocm-smi --showproductname
else
    echo -e "${RED}✗ ROCm not found. Are you on a GPU droplet?${NC}"
    exit 1
fi

# Check PyTorch GPU access
echo -e "${YELLOW}Step 2: Checking PyTorch...${NC}"
python3 -c "import torch; assert torch.cuda.is_available(), 'GPU not available'; print(f'✓ PyTorch sees {torch.cuda.device_count()} GPU(s): {torch.cuda.get_device_name(0)}')"

# Clone repo if not already present
if [ ! -d "LLM_real" ]; then
    echo -e "${YELLOW}Step 3: Cloning repository...${NC}"
    git clone https://github.com/yourusername/LLM_real.git
    cd LLM_real
else
    echo -e "${GREEN}✓ Repository already cloned${NC}"
    cd LLM_real
fi

# Install dependencies
echo -e "${YELLOW}Step 4: Installing dependencies...${NC}"
pip install -q -r requirements-rocm.txt

# Test GPU
echo -e "${YELLOW}Step 5: Testing GPU...${NC}"
python scripts/deploy/test_gpu.py

# Prepare tokenizer if not exists
if [ ! -f "tokenizer_cache/default_tokenizer.pkl" ]; then
    echo -e "${YELLOW}Step 6: Preparing tokenizer...${NC}"
    python scripts/data_prep/prepare_tokenizer.py --vocab-size 32000 --samples 50000
else
    echo -e "${GREEN}✓ Tokenizer already prepared${NC}"
fi

echo ""
echo "=========================================="
echo -e "${GREEN}✓ Deployment ready!${NC}"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Train a model:"
echo "     python scripts/train/pretrain.py --config configs/pretrain_mi300x.yaml"
echo ""
echo "  2. Start inference API:"
echo "     python ui/backend/main.py"
echo ""
echo "  3. Or use Docker:"
echo "     docker-compose up -d"
echo ""
echo "Monitor GPU: watch -n 1 rocm-smi"
echo "Cost: ~$1.99/hour for MI300X single GPU"
echo ""
