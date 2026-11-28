"""Grad-CAM++ saliency attribution over QMA-Net ResNet-18 deep spatial maps."""

from typing import Optional
import torch
import torch.nn.functional as F


class GradCAMPlusPlus:
    """Computes Grad-CAM++ weighted spatial saliency maps on target conv layer."""

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer or model.encoder.spatial.layer4
        self._activations = None
        self._gradients = None

        self._fwd_hook = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    def generate(self, x: torch.Tensor, class_idx: Optional[int] = None) -> torch.Tensor:
        """Return upsampled [0, 1] Grad-CAM++ saliency map matching input H x W."""
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=-1)[0].item())

        score = logits[:, class_idx].sum()
        score.backward()

        grads = self._gradients
        acts = self._activations
        grads2 = grads.pow(2)
        grads3 = grads.pow(3)
        denom = 2.0 * grads2 + (acts * grads3).sum(dim=(2, 3), keepdim=True) + 1e-8
        alpha = grads2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)

        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        return (cam - cam_min) / (cam_max - cam_min + 1e-8)

    def close(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()
