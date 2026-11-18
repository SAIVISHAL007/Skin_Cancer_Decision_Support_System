"""
Score-CAM (Gradient-Free Explainable AI) — Stage 6
Implements Score-Weighted Class Activation Mapping (Wang et al., CVPRW 2020).
Computes channel importance weights via forward-pass target-class probability increase
when input images are masked by upsampled activation maps.
"""

from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F


class ScoreCAM:
    """
    Gradient-Free Score-CAM engine for the Multimodal Skin Cancer CDSS.
    Evaluates the causal forward-pass contribution of top activation channels
    to the predicted diagnostic category.
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module, max_channels: int = 16):
        self.model = model
        self.target_layer = target_layer
        self.max_channels = max_channels
        self.activations = None
        self.hook_fwd = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generates 2D Score-CAM attribution map normalized to [0, 1].
        """
        self.model.eval()
        base_out = self.model(images, metadata, return_segmentation=False)
        base_probs = base_out["probs"]

        if target_class is None:
            target_class = int(base_probs.argmax(dim=-1).item())

        acts = self.activations  # (1, C, H', W')
        if acts is None:
            return np.zeros((images.shape[2], images.shape[3]), dtype=np.float32)

        B, C, Hp, Wp = acts.shape
        H, W = images.shape[2], images.shape[3]

        # Select top-K most active channels by spatial variance/energy for fast real-time inference
        channel_energy = acts[0].std(dim=(1, 2))
        top_k = min(self.max_channels, C)
        top_indices = torch.topk(channel_energy, k=top_k).indices

        selected_acts = acts[:, top_indices, :, :]  # (1, K, Hp, Wp)
        upsampled = F.interpolate(selected_acts, size=(H, W), mode="bilinear", align_corners=False)[0]  # (K, H, W)

        # Normalize each spatial activation map to [0, 1]
        flat = upsampled.view(top_k, -1)
        a_min = flat.min(dim=1, keepdim=True)[0].view(top_k, 1, 1)
        a_max = flat.max(dim=1, keepdim=True)[0].view(top_k, 1, 1)
        norm_masks = (upsampled - a_min) / (a_max - a_min + 1e-7)  # (K, H, W)

        # Mask input image with each channel activation map: (K, 3, H, W)
        masked_imgs = images * norm_masks.unsqueeze(1)
        repeated_meta = metadata.repeat(top_k, 1)

        masked_out = self.model(masked_imgs, repeated_meta, return_segmentation=False)
        scores = masked_out["probs"][:, target_class]  # (K,)
        weights = F.softmax(scores, dim=0).view(top_k, 1, 1)

        cam = torch.relu((weights * norm_masks).sum(dim=0)).cpu().numpy()
        c_min, c_max = cam.min(), cam.max()
        if c_max - c_min > 1e-8:
            cam = (cam - c_min) / (c_max - c_min)
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)

    def remove_hooks(self):
        self.hook_fwd.remove()
