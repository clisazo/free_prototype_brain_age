"""
Prototype reconstruction callback.

Decodes learned prototype vectors into image space and saves them as NIfTI files.
Useful for interpretability and monitoring prototype evolution.
"""

import os

import numpy as np
import torch
import nibabel as nib
from lightning import Callback


class PrototypeReconstructionCallback(Callback):
    """
    PyTorch Lightning callback for prototype reconstruction.

    At selected epochs, decodes prototype vectors using the model decoder
    and saves them as NIfTI images.
    """

    def __init__(
        self,
        output_dir: str,
        save_epochs: list = None,
        every_n_epochs: int = None,
        affine: np.ndarray = None,
    ):
        """
        Args:
            output_dir: Directory to save reconstructed prototypes.
            save_epochs: Specific epochs at which to save.
            every_n_epochs: Save every N epochs.
            affine: Affine matrix for NIfTI images (default: identity).
        """
        super().__init__()

        self.output_dir = output_dir
        self.save_epochs = save_epochs
        self.every_n_epochs = every_n_epochs
        self.affine = affine if affine is not None else np.eye(4)

        os.makedirs(self.output_dir, exist_ok=True)

    # ============================================================
    #                    INTERNAL LOGIC
    # ============================================================

    def _should_save(self, epoch: int) -> bool:
        """Determine whether prototypes should be saved at this epoch."""
        if self.save_epochs is not None:
            return epoch in self.save_epochs

        if self.every_n_epochs is not None:
            return epoch % self.every_n_epochs == 0

        return False

    # ============================================================
    #                    CALLBACK HOOK
    # ============================================================

    @torch.no_grad()
    def on_validation_epoch_start(self, trainer, pl_module):
        """
        Called at the start of validation.

        If conditions are met, reconstruct and save prototypes.
        """
        epoch = trainer.current_epoch

        if not self._should_save(epoch):
            return

        pl_module.eval()

        prototypes = pl_module.model.prototype_vectors
        save_dir = os.path.join(self.output_dir, f"epoch_{epoch}")
        os.makedirs(save_dir, exist_ok=True)

        print(f"[PrototypeReconstruction] Decoding {len(prototypes)} prototypes (epoch {epoch})")

        for idx, proto in enumerate(prototypes):
            proto = proto.unsqueeze(0).to(pl_module.device)

            # Decode to image space
            decoded = pl_module.model.decoder(proto)

            decoded = decoded.squeeze().cpu().numpy().astype(np.float32)

            nii = nib.Nifti1Image(decoded, affine=self.affine)
            filepath = os.path.join(save_dir, f"prototype_{idx}.nii.gz")

            nib.save(nii, filepath)

        print(f"[PrototypeReconstruction] Saved to: {save_dir}")