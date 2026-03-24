import argparse
import os
from pathlib import Path

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.utilities import rank_zero_info

from models import ProtoLitModel
from data_module import (
    BrainAgeDataModule,
    CrossSectionalBrainDataset,
    collate_func_crossSec,
)
from config import Parameters
from utils import val_transform, set_seed


# ============================================================
#                     INFERENCE FUNCTION
# ============================================================

def run_inference(params, csv_path, split_name="test"):
    """
    Run inference using a trained ProtoLitModel.

    Args:
        params: Configuration object
        csv_path: Path to dataset CSV
        split_name: Dataset split (default: 'test')
    """

    # ---------------- Seed ----------------
    set_seed(params.seed)

    # ---------------- GPU -----------------
    os.environ["CUDA_VISIBLE_DEVICES"] = params.gpus

    # ---------------- Dataset -------------
    dataset = CrossSectionalBrainDataset(
        csv_file=csv_path,
        split=split_name,
        image_type=params.image_type,
        transform=val_transform,
        data_augm=False,
        wm_norm=params.wm_norm,
        skull_strip=params.skull_strip,
        return_id=True,
        return_session=True,
    )

    datamodule = BrainAgeDataModule(
        train_dataset=None,
        val_dataset=None,
        test_dataset=dataset,
        push_dataset=None,
        batch_size=params.test_batch_size,
        num_workers=params.num_workers,
        collate_function=collate_func_crossSec,
    )

    # ---------------- Model ----------------
    params.network_params.proto_range = params.bin_range

    model = ProtoLitModel.load_from_checkpoint(
        params.ckpt_path,
        params=params,
        results_prefix=split_name,
        dataloader_push=None,
    )

    model.eval()

    # Override results directory 
    model.params.results_dir = params.results_dir

    if hasattr(model.model, "r"):
        model.model.r.data = torch.tensor([params.network_params.prediction_r_init])

    # ---------------- Trainer --------------
    trainer = Trainer(
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )

    # ---------------- Run ------------------
    trainer.test(model, dataloaders=datamodule.test_dataloader())

    rank_zero_info("Inference finished successfully.")


# ============================================================
#                     CLI ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run inference with ProtoLitModel"
    )

    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--save_basepath", type=str, required=True)

    parser.add_argument("--experiment_name", type=str, default="BrainAge_Proto")
    parser.add_argument("--run_name", type=str, default="Run1")
    parser.add_argument("--results_path", type=str, default=None)

    parser.add_argument("--split_name", type=str, default="test")

    args = parser.parse_args()

    # ---------------- Parameters ----------------
    params = Parameters(
        save_basepath=args.save_basepath,
        experiment_run=args.experiment_name,
        run_name=args.run_name,
        results_path=Path(args.results_path) if args.results_path else None,
    )

    params.set_savepaths(inference=True)
    params.ckpt_path = args.ckpt_path

    # ---------------- Run ----------------
    run_inference(
        params,
        csv_path=args.csv_path,
        split_name=args.split_name,
    )