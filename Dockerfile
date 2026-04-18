# AMD ROCm PyTorch Base Image
FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements-rocm.txt .
RUN pip install --no-cache-dir -r requirements-rocm.txt

# Copy source code
COPY src/ ./src/
COPY ui/backend/ ./ui/backend/
COPY configs/ ./configs/

# Create directories
RUN mkdir -p checkpoints tokenizer_cache logs

# Expose port
EXPOSE 8000

# Run the API server
CMD ["python", "ui/backend/main.py"]
