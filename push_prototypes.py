"""
Prototype pushing mechanism.

This module updates prototype vectors so that each prototype corresponds
to the closest latent representation (feature vector) from the dataset.

Core idea:
    Each prototype is "snapped" to the nearest training sample in feature space,
    making prototypes grounded in real data.

This is typically performed periodically during training.
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")

txt_logger = logging.getLogger("pytorch_lightning")


# ============================================================
#                    PROTOTYPE PUSHING
# ============================================================

class PushPrototypes:
    """
    Handles prototype "pushing" for ProtoModel.

    Pushing consists of:
        - Finding the closest latent patch to each prototype
        - Replacing the prototype with that latent representation

    Args:
        pl_model: Lightning model containing ProtoModel
    """

    def __init__(self, pl_model):
        # --------------------------
        # Model
        # --------------------------
        self.model = pl_model.model
        self.model.eval()

        # --------------------------
        # Parameters
        # --------------------------
        self.params = pl_model.params
        self.current_epoch = pl_model.current_epoch

        self.proto_shape = self.model.network_params.proto_shape
        self.num_prototypes = self.model.network_params.num_prototypes

        # --------------------------
        # Device
        # --------------------------
        self.device = pl_model.device

        # --------------------------
        # Save directory
        # --------------------------
        self.save_dir = (
            self.params.save_path_ims / "prototypes" / f"epoch_{self.current_epoch}"
        )
        self.save_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # MAIN ENTRY POINT
    # ============================================================

    def push_prototypes(self, dataloader: DataLoader) -> None:
        """
        Push all prototypes using a dataset.

        Args:
            dataloader: DataLoader providing images and identifiers
        """
        self._initialize_buffers()

        for images, _, names in tqdm(dataloader, desc="Pushing prototypes"):
            self._update_from_batch(images.to(self.device), names)

        self._update_model_prototypes()
        self._save_prototype_names()

        # Store names in model (optional, useful for inspection)
        self.model.protonames = self.protonames

    # ============================================================
    # INITIALIZATION
    # ============================================================

    def _initialize_buffers(self) -> None:
        """Initialize buffers to track closest matches."""
        # Best (minimum) distance found so far for each prototype
        self.global_min_dist = np.full(self.num_prototypes, np.inf)

        # Latent representations that will replace prototypes
        self.proto_latent_repr = np.zeros(self.proto_shape)

        # Names of samples corresponding to each prototype
        self.protonames: List[Optional[str]] = [None] * self.num_prototypes

    # ============================================================
    # BATCH PROCESSING
    # ============================================================

    def _update_from_batch(
        self,
        images: torch.Tensor,
        names: List[str],
    ) -> None:
        """
        Update prototype assignments using a batch.

        Args:
            images (Tensor): Shape [B, C, D, H, W]
            names (List[str]): Identifiers for each sample
        """
        with torch.no_grad():
            # Compute distances between samples and prototypes
            if self.params.network_params.avg_pool:
                features, distances = self.model.avg_pool_distances(images)
            else:
                raise NotImplementedError(
                    "Non-avg_pool prototype distances not implemented."
                )

        # Move to CPU for numpy processing
        features = features.cpu().numpy()
        distances = distances.cpu().numpy()

        # --------------------------------------------------
        # Reshape distances:
        # [B, P, 1, 1] → [P, B]
        # --------------------------------------------------
        distances = distances.squeeze(-1).squeeze(-1)  # [B, P]
        distances = distances.transpose(1, 0)  # [P, B]

        # --------------------------------------------------
        # Find closest sample for each prototype
        # --------------------------------------------------
        batch_min_dist = np.min(distances, axis=1)   # [P]
        batch_argmin = np.argmin(distances, axis=1)  # [P]

        # --------------------------------------------------
        # Update global best matches
        # --------------------------------------------------
        for proto_idx in range(self.num_prototypes):
            new_dist = batch_min_dist[proto_idx]

            # If this batch contains a better match
            if new_dist < self.global_min_dist[proto_idx]:
                sample_idx = batch_argmin[proto_idx]

                self.global_min_dist[proto_idx] = new_dist

                # Extract latent representation
                latent_vec = features[sample_idx]  # [C, 1, 1, 1]
                self.proto_latent_repr[proto_idx] = latent_vec

                # Save corresponding sample name
                self.protonames[proto_idx] = names[sample_idx]

    # ============================================================
    # MODEL UPDATE
    # ============================================================

    def _update_model_prototypes(self) -> None:
        """
        Replace prototype vectors in the model with pushed ones.
        """
        new_prototypes = torch.tensor(
            self.proto_latent_repr,
            dtype=torch.float32,
            device=self.device,
        )

        self.model.prototype_vectors.data.copy_(new_prototypes)

    # ============================================================
    # LOGGING / SAVING
    # ============================================================

    def _save_prototype_names(self) -> None:
        """Save prototype-to-sample mapping."""
        filepath = self.save_dir / "prototype_names.txt"

        with open(filepath, "w") as f:
            for name in self.protonames:
                f.write(f"{name}\n")