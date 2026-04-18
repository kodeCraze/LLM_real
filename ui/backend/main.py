"""FastAPI backend for LLM chat interface."""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from contextlib import asynccontextmanager
from typing import AsyncGenerator, List, Optional
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import torch
import uvicorn

from src.model.architectures.llama_model import LlamaModel, LlamaConfig
from src.model.architectures.gpt_model import GPTModel, GPTConfig
from src.tokenizer.bpe_tokenizer import BPETokenizer
from src.inference.generator import TextGenerator, GenerationConfig
from src.inference.chat_engine import ChatEngine, ChatMessage


# Global state
model = None
tokenizer = None
generator = None
chat_engine = None


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    max_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50


class ChatResponse(BaseModel):
    response: str
    session_id: str


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50


class ModelInfo(BaseModel):
    name: str
    parameters: int
    vocab_size: int
    context_length: int
    architecture: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global model, tokenizer, generator, chat_engine

    # Load configuration from environment
    model_path = os.getenv("MODEL_PATH", "./checkpoints/best.pt")
    tokenizer_path = os.getenv("TOKENIZER_PATH", "./tokenizer_cache/default_tokenizer.pkl")

    # Detect GPU type (NVIDIA CUDA or AMD ROCm)
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU detected: {gpu_name}")
        if "AMD" in gpu_name or "MI" in gpu_name:
            print("AMD ROCm GPU detected")
    else:
        device = "cpu"
        print("Warning: No GPU detected, using CPU")

    device = os.getenv("DEVICE", device)
    print(f"Using device: {device}")

    try:
        # Try to load tokenizer
        tokenizer = BPETokenizer()
        tokenizer.load(tokenizer_path)
    except Exception as e:
        print(f"Could not load tokenizer: {e}")
        print("Using dummy tokenizer for testing")
        tokenizer = BPETokenizer(vocab_size=32000)

    # Initialize model (load checkpoint if exists)
    try:
        checkpoint = torch.load(model_path, map_location=device)
        config = checkpoint.get("config", LlamaConfig())

        # Determine architecture
        if hasattr(config, "n_kv_heads"):
            model = LlamaModel(config)
            arch = "llama"
        else:
            model = GPTModel(config)
            arch = "gpt"

        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded {arch} model with {model.count_parameters():,} parameters")

    except FileNotFoundError:
        print("No checkpoint found, initializing fresh model...")
        config = LlamaConfig(
            vocab_size=32000,
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=4,
            d_ff=2048,
            max_seq_len=2048,
        )
        model = LlamaModel(config)
        print(f"Initialized Llama model with {model.count_parameters():,} parameters")

    except Exception as e:
        print(f"Error loading model: {e}")
        # Create dummy model for testing
        config = GPTConfig(vocab_size=32000, d_model=512, n_layers=8, n_heads=8)
        model = GPTModel(config)
        print(f"Initialized test GPT model with {model.count_parameters():,} parameters")

    # Create generator and chat engine
    generator = TextGenerator(model, tokenizer, device=device)
    chat_engine = ChatEngine(generator, template="chatml", max_history=10)

    print("Model loaded successfully!")
    yield

    # Cleanup
    print("Shutting down...")


app = FastAPI(
    title="LLM-Real API",
    description="API for interacting with custom-built LLM",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "LLM-Real API", "version": "0.1.0"}


@app.get("/health")
async def health():
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_info = {
            "name": gpu_name,
            "count": torch.cuda.device_count(),
            "is_amd": "AMD" in gpu_name or "MI" in gpu_name,
            "is_nvidia": "NVIDIA" in gpu_name or "A100" in gpu_name or "H100" in gpu_name,
            "memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
        }

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "gpu": gpu_info,
    }


@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    config = model.config
    arch = "llama" if hasattr(config, "n_kv_heads") else "gpt"

    return ModelInfo(
        name="llm-real",
        parameters=model.count_parameters(),
        vocab_size=config.vocab_size,
        context_length=config.max_seq_len,
        architecture=arch,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a chat message."""
    if chat_engine is None:
        raise HTTPException(status_code=503, detail="Chat engine not initialized")

    session_id = request.session_id or str(uuid.uuid4())

    config = GenerationConfig(
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        eos_token_id=tokenizer.eos_token_id if tokenizer else 2,
    )

    try:
        response = chat_engine.chat(session_id, request.message, config)
        return ChatResponse(response=response, session_id=session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream chat response."""
    if chat_engine is None:
        raise HTTPException(status_code=503, detail="Chat engine not initialized")

    session_id = request.session_id or str(uuid.uuid4())

    config = GenerationConfig(
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        eos_token_id=tokenizer.eos_token_id if tokenizer else 2,
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        for chunk in chat_engine.chat_stream(session_id, request.message, config):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
    )


@app.post("/generate")
async def generate(request: GenerateRequest):
    """Generate text from prompt."""
    if generator is None:
        raise HTTPException(status_code=503, detail="Generator not initialized")

    config = GenerationConfig(
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        eos_token_id=tokenizer.eos_token_id if tokenizer else 2,
    )

    try:
        response = generator.generate(request.prompt, config)
        return {"generated_text": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat/{session_id}/history")
async def get_chat_history(session_id: str):
    """Get chat history for a session."""
    if chat_engine is None:
        raise HTTPException(status_code=503, detail="Chat engine not initialized")

    history = chat_engine.get_history(session_id)
    return {
        "session_id": session_id,
        "messages": [
            {"role": msg.role, "content": msg.content, "timestamp": msg.timestamp}
            for msg in history
        ],
    }


@app.delete("/chat/{session_id}")
async def clear_chat(session_id: str):
    """Clear chat history."""
    if chat_engine is None:
        raise HTTPException(status_code=503, detail="Chat engine not initialized")

    chat_engine.clear_history(session_id)
    return {"message": "Chat history cleared", "session_id": session_id}


@app.post("/tokenize")
async def tokenize(text: str):
    """Tokenize text."""
    if tokenizer is None:
        raise HTTPException(status_code=503, detail="Tokenizer not loaded")

    tokens = tokenizer.encode(text)
    return {
        "tokens": tokens,
        "num_tokens": len(tokens),
        "text": text,
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")

    uvicorn.run(app, host=host, port=port)
