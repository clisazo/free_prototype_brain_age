"""
Training script for prototype-based brain age estimation.

This script:
    - Creates datasets and dataloaders
    - Initializes the model and callbacks
    - Runs training and testing using PyTorch Lightning

Usage:
    python train.py --save_basepath /path/to/output
"""

import argparse
import os
from pathlib import Path

import torch
import nibabel as nib

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.utilities import rank_zero_info

from models import ProtoLitModel
from proto_reconstruction import PrototypeReconstructionCallback
from data_module import (
    BrainAgeDataModule,
    CrossSectionalBrainDataset,
    collate_func_crossSec,
)
from config import Parameters
from utils import set_seed, train_transform, val_transform

# ============================================================
#                    DATASET CREATION
# ============================================================

def create_datasets(params):
    """
    Create train/val/test/push datasets.

    Parameters
    ----------
    params : Parameters
        Configuration object

    Returns
    -------
    tuple
        train_dataset, val_dataset, test_dataset, push_dataset
    """
    common_args = {
        "csv_file": params.data_csv_path,
        "image_type": params.image_type,
        "train_resample": getattr(params, "train_resample", False),
        "wm_norm": params.wm_norm,
        "skull_strip": params.skull_strip,
    }

    train_dataset = CrossSectionalBrainDataset(
        split="train",
        return_id=False,
        return_session=False,
        data_augm=params.data_augm,
        transform=train_transform,
        **common_args,
    )

    val_dataset = CrossSectionalBrainDataset(
        split="val",
        return_id=False,
        return_session=False,
        data_augm=False,
        transform=val_transform,
        **common_args,
    )

    test_dataset = CrossSectionalBrainDataset(
        split="test",
        return_id=True,
        return_session=True,
        data_augm=False,
        transform=val_transform,
        **common_args,
    )

    push_dataset = CrossSectionalBrainDataset(
        split="push",
        return_id=False,
        return_session=False,
        data_augm=False,
        transform=val_transform,
        **common_args,
    )

    print(
        f"Dataset sizes — Train: {len(train_dataset)}, "
        f"Val: {len(val_dataset)}, "
        f"Test: {len(test_dataset)}, "
        f"Push: {len(push_dataset)}"
    )

    return train_dataset, val_dataset, test_dataset, push_dataset


# ============================================================
#                    TRAINING RUNNER
# ============================================================

def train_runner(params):
    """
    Run training and testing using PyTorch Lightning.

    Steps:
        1. Set seed
        2. Prepare data
        3. Initialize model and callbacks
        4. Train
        5. Evaluate best checkpoint
    """

    # ------------------- Reproducibility -------------------
    set_seed(params.seed)

    # ------------------- Device setup -------------------
    os.environ["CUDA_VISIBLE_DEVICES"] = params.gpus

    # ------------------- Datasets -------------------
    train_dataset, val_dataset, test_dataset, push_dataset = create_datasets(params)

    datamodule = BrainAgeDataModule(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        push_dataset=push_dataset,
        batch_size=params.batch_size,
        num_workers=getattr(params, "num_workers", 4),
        collate_function=collate_func_crossSec,
    )

    # ------------------- Logger -------------------
    tb_logger = TensorBoardLogger(save_dir=str(params.save_path_loggers))

    # ------------------- Model parameters -------------------
    params.network_params.proto_range = params.bin_range

    # ------------------- Checkpoints -------------------
    ckpt_dir = params.save_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_loss = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best_loss-{epoch:02d}-{total_loss:.4f}",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        verbose=True,
    )

    checkpoint_mae = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best_mae-{epoch:02d}-{val_mae:.4f}",
        monitor="val/mae",
        mode="min",
        save_top_k=1,
        verbose=True,
    )

    checkpoint_periodic = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="epoch-{epoch:03d}",
        every_n_epochs=25,
        save_top_k=-1,
    )

    # ------------------- Callbacks -------------------
    callbacks = [checkpoint_loss, checkpoint_mae, checkpoint_periodic]

    if params.network_params.use_decoder:
        ref_affine = _get_reference_affine(params)

        proto_cb = PrototypeReconstructionCallback(
            output_dir=params.save_path_ims / "prototype_reconstructions",
            save_epochs=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99],
            affine=ref_affine,
        )

        callbacks.append(proto_cb)

    # ------------------- Trainer -------------------
    trainer = Trainer(
        accelerator="auto",
        devices=[0],
        max_epochs=params.num_train_epochs,
        logger=tb_logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        deterministic=False,
        fast_dev_run=params.fast_dev_run,
        precision="16-mixed",
    )

    # ------------------- Model -------------------
    model = ProtoLitModel(params, dataloader_push=datamodule.push_dataloader())

    # ------------------- Training -------------------
    trainer.fit(model, datamodule=datamodule)
    rank_zero_info("Training finished successfully")

    # ------------------- Testing -------------------
    best_model_path = checkpoint_loss.best_model_path
    rank_zero_info(f"🔹 Loading best model from: {best_model_path}")

    trainer.test(
        model,
        dataloaders=datamodule.test_dataloader(),
        ckpt_path=best_model_path,
    )

    rank_zero_info("Testing finished successfully")


# ============================================================
#                    UTILITIES
# ============================================================

def _get_reference_affine(params):
    """
    Load reference affine for saving NIfTI reconstructions.

    Returns
    -------
    np.ndarray
        Affine matrix
    """
    if not hasattr(params, "reference_image_path"):
        raise ValueError(
            "Missing 'reference_image_path' in params. "
            "Required for saving reconstructions."
        )

    ref_img = nib.load(params.reference_image_path)
    return ref_img.affine


# ============================================================
#                    MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train prototype-based brain age model"
    )

    parser.add_argument(
        "--save_basepath",
        type=str,
        required=True,
        help="Base directory for outputs",
    )

    parser.add_argument(
        "--experiment_name",
        type=str,
        default="BrainAge_ProtoModel",
    )

    parser.add_argument(
        "--run_name",
        type=str,
        default="Run1",
    )

    parser.add_argument(
        "--results_path",
        type=str,
        default=None,
        help="Optional path to save test predictions",
    )

    parser.add_argument(
        "--reference_image_path",
        type=str,
        default=None,
        help="Reference NIfTI image for affine (needed for reconstructions)",
    )

    args = parser.parse_args()

    # ------------------- Parameters -------------------
    params = Parameters(
        save_basepath=args.save_basepath,
        experiment_run=args.experiment_name,
        run_name=args.run_name,
        results_path=Path(args.results_path) if args.results_path else None,
    )

    # Add optional reference image
    if args.reference_image_path:
        params.reference_image_path = args.reference_image_path

    params.set_savepaths()

    # ------------------- Run -------------------
    train_runner(params)

    