"""Stage 04 entrypoint: audit full QMA-Net architecture, forward shapes, and gradient flow."""

import torch
from .config import QGFRHeadConfig
from .qma_net import QMANet


def main() -> None:
    model = QMANet(QGFRHeadConfig())
    x = torch.randn(2, 3, 160, 160)
    diag = model.forward_with_diagnostics(x)
    loss = diag["logits"].sum()
    loss.backward()

    audit = model.parameter_audit()
    print(f"[Stage 04] Logits={tuple(diag['logits'].shape)}, Fused={tuple(diag['fused'].shape)}")
    print(f"[Stage 04] Parameter Audit: {audit}")


if __name__ == "__main__":
    main()
