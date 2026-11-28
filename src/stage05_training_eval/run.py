"""Stage 05 entrypoint: run a reproducible training smoke pass and metric audit."""

import argparse
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.stage04_qgfr_head import QGFRHeadConfig, QMANet
from .config import TrainingConfig
from .trainer import QMANetTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="QMA-Net Training & Evaluation")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    torch.manual_seed(42)
    x = torch.randn(8, 3, 160, 160)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True)

    cfg = TrainingConfig(epochs=args.epochs, batch_size=args.batch_size)
    model = QMANet(QGFRHeadConfig())
    trainer = QMANetTrainer(model, cfg=cfg)
    optimizer, scheduler = trainer.build_optimizer(steps_per_epoch=len(loader))

    for epoch in range(1, cfg.epochs + 1):
        loss = trainer.fit_epoch(loader, optimizer, scheduler)
        metrics = trainer.evaluate(loader)
        print(f"[Stage 05] Epoch {epoch}/{cfg.epochs} | Loss={loss:.4f} | Acc={metrics['accuracy']:.4f} | ECE={metrics['ece']:.4f}")


if __name__ == "__main__":
    main()
