"""
Explainable AI (XAI) Grad-CAM Module — Skin Cancer CDSS
Generates Gradient-Weighted Class Activation Maps and overlays lesion boundary contours.
Selvaraju et al., 2017.
"""

from typing import Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn.functional as F

class GradCAM:
    """
    Grad-CAM engine for deep neural networks.
    Hooks into target layer activations and backpropagates gradients of target class.
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register forward and backward hooks
        self.hook_fwd = target_layer.register_forward_hook(self._forward_hook)
        self.hook_bwd = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generates 2D Grad-CAM heatmap normalized to [0, 1].
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(images, metadata, return_segmentation=False)
        logits = output["logits"]

        if target_class is None:
            target_class = logits.argmax(dim=-1).item()

        # Backward pass on target class score
        score = logits[0, target_class]
        score.backward(retain_graph=True)

        # Global average pool of gradients across spatial dimensions
        # self.gradients: (B, C, H', W')
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (B, 1, H', W')
        cam = F.relu(cam)

        # Resize CAM to match input image spatial size
        H, W = images.shape[2], images.shape[3]
        cam = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Min-max normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self):
        self.hook_fwd.remove()
        self.hook_bwd.remove()

def overlay_cam_and_contour(
    original_rgb: np.ndarray,
    cam_heatmap: np.ndarray,
    segmentation_mask: Optional[np.ndarray] = None,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlays colored Grad-CAM heatmap and optional green segmentation contour onto RGB image.
    
    Args:
        original_rgb: uint8 array of shape (H, W, 3) in range [0, 255]
        cam_heatmap: float array of shape (H, W) in range [0.0, 1.0]
        segmentation_mask: Optional binary mask (H, W) uint8 {0, 1}
    Returns:
        blended: uint8 array of shape (H, W, 3)
    """
    # Resize heatmap if shapes differ
    if cam_heatmap.shape != original_rgb.shape[:2]:
        cam_heatmap = cv2.resize(cam_heatmap, (original_rgb.shape[1], original_rgb.shape[0]))

    # Generate colored heatmap
    heatmap_uint8 = np.uint8(255 * cam_heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend original image and heatmap
    blended = cv2.addWeighted(original_rgb, 1.0 - alpha, heatmap_colored, alpha, 0)

    # Overlay segmentation contour if provided
    if segmentation_mask is not None:
        if segmentation_mask.shape != original_rgb.shape[:2]:
            segmentation_mask = cv2.resize(segmentation_mask, (original_rgb.shape[1], original_rgb.shape[0]))
        mask_bin = np.uint8(segmentation_mask > 0.5) * 255
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Draw bright neon green contour with thickness 2
        cv2.drawContours(blended, contours, -1, (0, 255, 0), 2)

    return blended
