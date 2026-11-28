"""AdamW + OneCycleLR differential trainer for hybrid QMA-Net optimization."""

from typing import Dict, List
import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import TrainingConfig
from .losses import LabelSmoothedCrossEntropy
from .metrics import evaluate_classification_metrics


class QMANetTrainer:
    """Manages differential classical/quantum learning rates and OneCycle scheduling."""

    def __init__(self, model: torch.nn.Module, cfg: TrainingConfig | None = None, device: str = "cpu") -> None:
        self.cfg = cfg or TrainingConfig()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = LabelSmoothedCrossEntropy(smoothing=self.cfg.label_smoothing)

    def build_optimizer(self, steps_per_epoch: int):
        quantum_params = [p for p in self.model.pqc.parameters() if p.requires_grad]
        quantum_ids = {id(p) for p in quantum_params}
        classical_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in quantum_ids]

        optimizer = torch.optim.AdamW(
            [
                {"params": classical_params, "lr": self.cfg.classical_lr},
                {"params": quantum_params, "lr": self.cfg.quantum_lr},
            ],
            weight_decay=self.cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[self.cfg.max_lr, self.cfg.quantum_lr],
            epochs=self.cfg.epochs,
            steps_per_epoch=max(steps_per_epoch, 1),
        )
        return optimizer, scheduler

    def fit_epoch(self, loader: DataLoader, optimizer, scheduler) -> float:
        self.model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            optimizer.zero_grad()
            logits = self.model(x)
            loss = self.criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * x.size(0)
        return total_loss / max(len(loader.dataset), 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        all_probs: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        for x, y in loader:
            probs = torch.softmax(self.model(x.to(self.device)), dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(y.numpy())
        return evaluate_classification_metrics(np.concatenate(all_targets), np.concatenate(all_probs))
