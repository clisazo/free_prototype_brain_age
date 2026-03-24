"""
Loss functions for prototype-based regression.

This module defines the metric loss used to align:
    - distances in embedding space
    - differences in target space (e.g., age)

Core idea:
    Samples should be close to prototypes with similar labels,
    and far from prototypes with dissimilar labels.
"""

import torch
import torch.nn as nn

# ============================================================
#                PROTOTYPE METRIC LOSS
# ============================================================

class RegMetricLossPrototypes(nn.Module):
    """
    Prototype-based metric loss for regression.

    This loss enforces consistency between:
        - embedding distance (feature space)
        - label distance (target space)

    The loss compares:
        embedding distance ≈ label distance

    and weights each comparison using a Gaussian kernel.

    Args:
        sigma (float): Controls the width of the Gaussian weighting.
                       Smaller values → sharper focus on nearby labels.
        w_leak (float): Small constant added to weights to avoid zero contribution
                        from distant prototypes.
    """

    def __init__(self, sigma: float = 1.0, w_leak: float = 0.2):
        super().__init__()
        self.sigma = sigma
        self.w_leak = w_leak

    def forward(self, distances, labels, model):
        """
        Args:
            distances (Tensor): Shape [B, P]
                Distance between each sample and each prototype.

            labels (Tensor): Shape [B]
                Ground-truth labels (e.g., ages).

            model:
                Must contain `prototype_classes` of shape [P].

        Returns:
            loss (Tensor): Scalar loss value.
        """

        # --------------------------------------------------
        # Prepare shapes for broadcasting
        # --------------------------------------------------
        # labels: [B] → [B, 1]
        labels = labels.unsqueeze(1)

        # prototype labels: [P] → [1, P]
        proto_labels = model.prototype_classes.unsqueeze(0)

        # Ensure broadcasting compatibility (safe reshaping)
        if labels.dim() != distances.dim():
            labels = labels.view(labels.size(0), *([1] * (distances.dim() - 1)))
            proto_labels = proto_labels.view(1, *distances.shape[1:])

        # --------------------------------------------------
        # Compute label distance
        # --------------------------------------------------
        # |y - y_p|
        label_dist = torch.abs(labels - proto_labels)

        # --------------------------------------------------
        # Compute weighting (Gaussian + leakage)
        # --------------------------------------------------
        # Intuition:
        #   - high weight if labels are similar
        #   - low weight if labels are far apart
        weights = (
            torch.exp(-0.5 * (label_dist / self.sigma) ** 2) + self.w_leak
        ).detach()  
        
        # --------------------------------------------------
        # Compare embedding vs label distances
        # --------------------------------------------------
        distance_diff = torch.abs(distances - label_dist)

        # Weighted loss
        weighted_diff = weights * distance_diff

        loss = weighted_diff.sum() / (weights.sum() + 1e-9)

        return loss


# ============================================================
#                COMBINED LOSS WRAPPER
# ============================================================

class RegressionMetricLoss(nn.Module):
    """
    Wrapper for the prototype regression loss.

    Applies:
        - prototype metric loss
        - global scaling coefficient

    Args:
        coefs: Object containing loss coefficients:
            - metric_sigma
            - w_leak
            - metric (global weight)
    """

    def __init__(self, coefs):
        super().__init__()

        self.coefs = coefs

        self.metric_loss_fn = RegMetricLossPrototypes(
            sigma=coefs.metric_sigma,
            w_leak=coefs.w_leak,
        )

    def forward(self, labels, model, fwd_dict):
        """
        Args:
            labels (Tensor): Shape [B]
            model: ProtoModel instance
            fwd_dict (dict): Output from model forward pass

        Returns:
            loss (Tensor): Weighted loss
        """

        # Prototype metric loss
        loss_metric = self.metric_loss_fn(
            distances=fwd_dict["min_distances"],
            labels=labels,
            model=model,
        )

        # Apply global scaling coefficient
        return loss_metric * self.coefs.metric