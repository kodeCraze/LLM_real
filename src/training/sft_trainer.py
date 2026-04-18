"""Supervised Fine-Tuning (SFT) trainer for instruction following."""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.trainer import Trainer, TrainingConfig


@dataclass
class SFTConfig(TrainingConfig):
    """Configuration for supervised fine-tuning."""

    # LoRA settings
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = None

    def __post_init__(self):
        if self.lora_target_modules is None:
            self.lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]


class SFTTrainer(Trainer):
    """Trainer for supervised fine-tuning on instruction datasets."""

    def __init__(
        self,
        model: nn.Module,
        config: SFTConfig,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        tokenizer: Optional[Any] = None,
    ):
        super().__init__(model, config, train_dataloader, val_dataloader, tokenizer)
        self.sft_config = config

        # Apply LoRA if enabled
        if config.use_lora:
            self._apply_lora()

    def _apply_lora(self):
        """Apply LoRA to model for efficient fine-tuning."""
        try:
            from peft import LoraConfig, get_peft_model, TaskType

            lora_config = LoraConfig(
                r=self.sft_config.lora_r,
                lora_alpha=self.sft_config.lora_alpha,
                target_modules=self.sft_config.lora_target_modules,
                lora_dropout=self.sft_config.lora_dropout,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )

            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

            # Recreate optimizer for LoRA parameters
            self.optimizer = self._create_optimizer()
            self.scheduler = self._create_scheduler()

        except ImportError:
            print("PEFT not installed. Install with: pip install peft")
            print("Continuing without LoRA...")
            self.sft_config.use_lora = False
