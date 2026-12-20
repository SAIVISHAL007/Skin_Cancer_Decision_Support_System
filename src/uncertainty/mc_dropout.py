"""
Monte Carlo Dropout Uncertainty Estimation — Skin Cancer CDSS
Computes Epistemic (Model) and Aleatoric (Data) Uncertainty via T stochastic forward passes.
Gal & Ghahramani, 2016.
"""

from typing import Dict, Tuple
import torch
import torch.nn.functional as F

class MCDropoutEstimator:
    """
    Monte Carlo Dropout Inference Engine.
    Executes T forward passes with active dropout to sample the model's posterior distribution.
    """
    def __init__(self, model: torch.nn.Module, n_samples: int = 20):
        self.model = model
        self.n_samples = n_samples

    def _enable_dropout(self):
        """Keep dropout layers active in eval mode."""
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()

    @torch.no_grad()
    def estimate_uncertainty(
        self,
        images: torch.Tensor,
        metadata: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Runs T stochastic forward passes.
        
        Returns:
            mean_probs: Mean predictive probability across T samples (Batch, Num_Classes)
            epistemic_uncertainty: Predictive variance / mutual information (Batch,)
            aleatoric_uncertainty: Mean predictive entropy (Batch,)
            pred_class: Predicted class index (Batch,)
            confidence: Probability of predicted class (Batch,)
        """
        self.model.eval()
        self._enable_dropout()

        samples = []
        try:
            for _ in range(self.n_samples):
                out = self.model(images, metadata, return_segmentation=False)
                probs = out["probs"]
                samples.append(probs)
        finally:
            # Always restore eval mode so subsequent deterministic TTA calls have dropout disabled
            self.model.eval()

        # Shape: (T, Batch, Num_Classes)
        samples = torch.stack(samples, dim=0)

        # 1. Mean Predictive Probability
        mean_probs = samples.mean(dim=0)  # (Batch, Num_Classes)

        # 2. Epistemic Uncertainty (Predictive Variance)
        # Var[p(y=c|x)] averaged across all classes
        epistemic_var = samples.var(dim=0).mean(dim=-1)  # (Batch,)

        # 3. Aleatoric Uncertainty (Predictive Entropy)
        # H(p) = -sum p_c * log(p_c + 1e-8)
        eps = 1e-8
        aleatoric_entropy = -(mean_probs * torch.log(mean_probs + eps)).sum(dim=-1)  # (Batch,)

        # Max confidence and predicted class
        conf, preds = torch.max(mean_probs, dim=-1)

        return {
            "mean_probs": mean_probs,
            "epistemic_uncertainty": epistemic_var,
            "aleatoric_uncertainty": aleatoric_entropy,
            "pred_class": preds,
            "confidence": conf,
            "all_samples": samples,
        }
