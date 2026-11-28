"""Stage 02 entrypoint: verify spatial and Haar wavelet latent dimensions and Parseval energy."""

import torch
from .config import DualEncoderConfig
from .dual_encoder import DualStreamEncoder


def main() -> None:
    cfg = DualEncoderConfig()
    encoder = DualStreamEncoder(cfg).eval()
    x = torch.randn(2, 3, 160, 160)
    with torch.no_grad():
        h_sp, h_wv = encoder(x)
        ll, hf = encoder.dwt(x)
        energy_in = (x ** 2).sum().item()
        energy_out = ((ll ** 2).sum() + (hf ** 2).sum()).item()
    print(f"[Stage 02] h_sp={tuple(h_sp.shape)}, h_wv={tuple(h_wv.shape)}, Parseval delta={abs(energy_in - energy_out):.2e}")


if __name__ == "__main__":
    main()
