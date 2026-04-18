"""Core training engine for LLM pretraining."""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm
import json


@dataclass
class TrainingConfig:
    """Training configuration."""

    # Model
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    max_seq_len: int = 2048

    # Training
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_epochs: int = 3
    learning_rate: float = 5e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    warmup_steps: int = 2000

    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_every: int = 1000
    eval_every: int = 500

    # Logging
    log_every: int = 10
    use_wandb: bool = False

    # Optimization
    mixed_precision: bool = True
    compile_model: bool = False

    # Device
    device: str = "cuda"

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps


class Trainer:
    """Main trainer for LLM pretraining."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        tokenizer: Optional[Any] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.tokenizer = tokenizer

        # Setup device
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Setup optimizer
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # Mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if config.mixed_precision else None

        # Checkpointing
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.train_loss = 0.0

        # Compile model if requested (PyTorch 2.0+)
        if config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

    def _create_optimizer(self) -> AdamW:
        """Create AdamW optimizer with weight decay."""
        # Separate parameters with/without weight decay
        decay_params = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name or "embedding" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        return AdamW(
            param_groups,
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
        )

    def _create_scheduler(self):
        """Create learning rate scheduler with warmup."""
        total_steps = len(self.train_dataloader) * self.config.num_epochs

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.config.warmup_steps,
        )

        main_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - self.config.warmup_steps,
            eta_min=self.config.min_learning_rate,
        )

        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[self.config.warmup_steps],
        )

    def train(self):
        """Main training loop."""
        print(f"Starting training with {self.model.count_parameters():,} parameters")
        print(f"Effective batch size: {self.config.effective_batch_size}")
        print(f"Training steps: {len(self.train_dataloader) * self.config.num_epochs}")

        for epoch in range(self.config.num_epochs):
            self.epoch = epoch
            self._train_epoch()

            # Save at end of epoch
            self._save_checkpoint(is_best=False, suffix=f"epoch_{epoch}")

        print("Training complete!")

    def _train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0

        progress = tqdm(self.train_dataloader, desc=f"Epoch {self.epoch}")

        for batch_idx, batch in enumerate(progress):
            loss = self._train_step(batch)
            epoch_loss += loss
            num_batches += 1

            # Update progress bar
            progress.set_postfix({
                "loss": loss,
                "lr": self.scheduler.get_last_lr()[0],
                "step": self.global_step,
            })

            # Logging
            if self.global_step % self.config.log_every == 0:
                self._log_metrics({
                    "train/loss": loss,
                    "train/learning_rate": self.scheduler.get_last_lr()[0],
                    "train/epoch": self.epoch,
                })

            # Evaluation
            if self.global_step % self.config.eval_every == 0:
                if self.val_dataloader:
                    val_loss = self._evaluate()
                    self._log_metrics({"val/loss": val_loss})

                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self._save_checkpoint(is_best=True)

            # Checkpointing
            if self.global_step % self.config.save_every == 0:
                self._save_checkpoint(is_best=False)

            self.global_step += 1

        avg_epoch_loss = epoch_loss / num_batches
        print(f"Epoch {self.epoch} complete. Avg loss: {avg_epoch_loss:.4f}")

    def _train_step(self, batch: Dict[str, Tensor]) -> float:
        """Single training step with gradient accumulation."""
        # Move batch to device
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # Forward pass with mixed precision
        if self.config.mixed_precision:
            with torch.cuda.amp.autocast():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs["loss"]
                loss = loss / self.config.gradient_accumulation_steps
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs["loss"]
            loss = loss / self.config.gradient_accumulation_steps

        # Backward pass
        if self.config.mixed_precision:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient accumulation update
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            # Gradient clipping
            if self.config.max_grad_norm > 0:
                if self.config.mixed_precision:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

            # Optimizer step
            if self.config.mixed_precision:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

        return loss.item() * self.config.gradient_accumulation_steps

    @torch.no_grad()
    def _evaluate(self) -> float:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.val_dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            total_loss += outputs["loss"].item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        self.model.train()
        return avg_loss

    def _save_checkpoint(self, is_best: bool = False, suffix: str = ""):
        """Save model checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }

        if self.scaler:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        # Save latest
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)

        # Save with suffix
        if suffix:
            suffix_path = self.checkpoint_dir / f"checkpoint_{suffix}.pt"
            torch.save(checkpoint, suffix_path)

        # Save best
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            print(f"New best model saved! Val loss: {self.best_val_loss:.4f}")

        # Also save as HuggingFace format
        self._save_hf_format()

    def _save_hf_format(self):
        """Save in HuggingFace compatible format."""
        hf_dir = self.checkpoint_dir / "hf_format"
        hf_dir.mkdir(exist_ok=True)

        # Save model weights
        try:
            from safetensors.torch import save_file
            save_file(self.model.state_dict(), hf_dir / "model.safetensors")
        except ImportError:
            torch.save(self.model.state_dict(), hf_dir / "pytorch_model.bin")

        # Save config
        config_dict = {
            "vocab_size": self.config.vocab_size,
            "d_model": self.config.d_model,
            "n_layers": self.config.n_layers,
            "n_heads": self.config.n_heads,
            "max_seq_len": self.config.max_seq_len,
        }
        with open(hf_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]

        if "scaler_state_dict" in checkpoint and self.scaler:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        print(f"Checkpoint loaded from {checkpoint_path}")

    def _log_metrics(self, metrics: Dict[str, Any]):
        """Log metrics (console and optionally W&B)."""
        if self.config.use_wandb:
            try:
                import wandb
                wandb.log(metrics, step=self.global_step)
            except ImportError:
                pass
