"""Direct Preference Optimization (DPO) trainer for RLHF."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.training.trainer import Trainer, TrainingConfig


@dataclass
class DPOConfig(TrainingConfig):
    """Configuration for DPO training."""

    beta: float = 0.1  # Temperature parameter for DPO
    label_smoothing: float = 0.0


class DPOTrainer(Trainer):
    """
    Direct Preference Optimization trainer.
    Doesn't require a separate reward model - uses implicit reward.
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module,  # Frozen reference model
        config: DPOConfig,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        tokenizer: Optional[Any] = None,
    ):
        super().__init__(model, config, train_dataloader, val_dataloader, tokenizer)
        self.ref_model = ref_model
        self.ref_model.eval()
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.dpo_config = config

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Single DPO training step."""
        # Move batch to device
        chosen_input_ids = batch["chosen_input_ids"].to(self.device)
        rejected_input_ids = batch["rejected_input_ids"].to(self.device)
        prompt_input_ids = batch["prompt_input_ids"].to(self.device)

        # Forward pass for chosen
        if self.config.mixed_precision:
            with torch.cuda.amp.autocast():
                policy_chosen_logps = self._get_batch_logps(
                    self.model, chosen_input_ids, prompt_input_ids
                )
                policy_rejected_logps = self._get_batch_logps(
                    self.model, rejected_input_ids, prompt_input_ids
                )

                with torch.no_grad():
                    ref_chosen_logps = self._get_batch_logps(
                        self.ref_model, chosen_input_ids, prompt_input_ids
                    )
                    ref_rejected_logps = self._get_batch_logps(
                        self.ref_model, rejected_input_ids, prompt_input_ids
                    )

                loss, metrics = self._compute_dpo_loss(
                    policy_chosen_logps,
                    policy_rejected_logps,
                    ref_chosen_logps,
                    ref_rejected_logps,
                )
                loss = loss / self.config.gradient_accumulation_steps
        else:
            policy_chosen_logps = self._get_batch_logps(
                self.model, chosen_input_ids, prompt_input_ids
            )
            policy_rejected_logps = self._get_batch_logps(
                self.model, rejected_input_ids, prompt_input_ids
            )

            with torch.no_grad():
                ref_chosen_logps = self._get_batch_logps(
                    self.ref_model, chosen_input_ids, prompt_input_ids
                )
                ref_rejected_logps = self._get_batch_logps(
                    self.ref_model, rejected_input_ids, prompt_input_ids
                )

            loss, metrics = self._compute_dpo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
            )
            loss = loss / self.config.gradient_accumulation_steps

        # Backward pass
        if self.config.mixed_precision:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient accumulation update
        if (self.global_step + 1) % self.config.gradient_accumulation_steps == 0:
            if self.config.max_grad_norm > 0:
                if self.config.mixed_precision:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

            if self.config.mixed_precision:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

        self.global_step += 1
        return loss.item() * self.config.gradient_accumulation_steps

    def _get_batch_logps(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        prompt_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute log probabilities of the labels under the model.
        Only compute for non-prompt tokens (the response).
        """
        outputs = model(input_ids=input_ids)
        logits = outputs["logits"]

        # Shift logits and labels for next-token prediction
        logits = logits[:, :-1, :]
        labels = input_ids[:, 1:]

        # Compute log probabilities
        log_probs = F.log_softmax(logits, dim=-1)

        # Gather log probs for the actual tokens
        log_probs_labels = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

        # Create mask for response tokens only (not prompt)
        prompt_len = prompt_ids.size(1)
        response_mask = torch.ones_like(labels, dtype=torch.bool)
        response_mask[:, :prompt_len-1] = False  # Mask prompt tokens
        response_mask[labels == 0] = False  # Mask padding

        # Sum log probs over response tokens
        log_probs_labels = log_probs_labels * response_mask.float()
        sum_log_probs = log_probs_labels.sum(dim=-1)
        num_tokens = response_mask.sum(dim=-1).clamp(min=1)

        # Return average log prob per token
        return sum_log_probs / num_tokens

    def _compute_dpo_loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute DPO loss.
        Loss = -log(sigmoid(beta * ((pi_yw / pi_yw_ref) - (pi_rej / pi_rej_ref))))
        """
        beta = self.dpo_config.beta

        # Compute log ratios
        policy_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = ref_chosen_logps - ref_rejected_logps

        # DPO loss
        logits = beta * (policy_logratios - ref_logratios)
        losses = -F.logsigmoid(logits)
        loss = losses.mean()

        # Metrics
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)

        accuracy = (chosen_rewards > rejected_rewards).float().mean()

        metrics = {
            "rewards/chosen": chosen_rewards.mean().item(),
            "rewards/rejected": rejected_rewards.mean().item(),
            "rewards/margin": (chosen_rewards - rejected_rewards).mean().item(),
            "logps/policy_chosen": policy_chosen_logps.mean().item(),
            "logps/policy_rejected": policy_rejected_logps.mean().item(),
            "logps/ref_chosen": ref_chosen_logps.mean().item(),
            "logps/ref_rejected": ref_rejected_logps.mean().item(),
            "accuracy": accuracy.item(),
        }

        return loss, metrics
