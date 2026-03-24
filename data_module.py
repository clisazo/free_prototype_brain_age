"""
Data loading utilities for brain age estimation.

This module provides:
    - Dataset for cross-sectional brain MRI data
    - Custom collate function
    - Lightning DataModule wrapper
"""

import random
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import nibabel as nib
from torch.utils.data import DataLoader, Dataset
from lightning import LightningDataModule

from utils import convert_labelmap, crop_center


# ============================================================
#                    CONSTANTS
# ============================================================

# Tissue lookup table (used for segmentation-based processing, Synthseg)
tissue_lut = {
    0: 0, 2: 1, 3: 2, 4: 3, 5: 3, 7: 1, 8: 2, 10: 2, 11: 2,
    12: 2, 13: 2, 14: 3, 15: 3, 16: 4, 17: 2, 18: 2,
    24: 3, 26: 2, 28: 4, 41: 1, 42: 2, 43: 3, 44: 3,
    46: 1, 47: 2, 49: 2, 50: 2, 51: 2, 52: 2, 53: 2, 54: 2,
    58: 2, 60: 4,
    # Cortical labels
    **{k: 2 for k in range(1001, 1036)},
    **{k: 2 for k in range(2001, 2036)},
}


# ============================================================
#                    COLLATE FUNCTION
# ============================================================

def collate_func_crossSec(batch):
    """
    Custom collate function for flexible dataset outputs.

    Handles different return formats depending on dataset configuration.

    Returns:
        Tuple with:
            - images: Tensor [B, C, D, H, W]
            - ages: Tensor [B, 1, 1, 1]
            - optional metadata (ids, sessions, paths)
    """
    images = torch.stack([item[0] for item in batch])
    ages = torch.tensor([item[1] for item in batch]).float()

    # Expand age to match model expectations
    ages = ages.unsqueeze(1).unsqueeze(2).unsqueeze(3)

    # Handle optional fields dynamically
    extra = list(zip(*[item[2:] for item in batch])) if len(batch[0]) > 2 else []

    return (images, ages, *extra)


# ============================================================
#                    DATASET
# ============================================================

class CrossSectionalBrainDataset(Dataset):
    """
    Dataset for cross-sectional brain MRI data.

    Each sample includes:
        - MRI volume
        - Age label
        - Optional metadata (ID, session, path)
        - Optional segmentation

    Args:
        csv_file (str): Path to dataset CSV.
        split (str): Dataset split ('train', 'val', 'test').
        image_type (str): Type of image to load.
        transform (callable): Optional transform function.
        data_augm (bool): Whether to apply augmentation.
        wm_norm (bool): Use WM-based normalization.
        skull_strip (bool): Apply skull stripping.
        return_id (bool): Return subject ID.
        return_session (bool): Return session info.
        return_seg (bool): Return segmentation.
    """

    def __init__(
        self,
        csv_file,
        split,
        image_type="T1w",
        transform=None,
        data_augm=False,
        wm_norm=False,
        skull_strip=False,
        return_id=False,
        return_session=False,
        return_seg=False,
        train_resample=False,
    ):
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data["split"] == split]

        self.split = split
        self.transform = transform
        self.data_augm = data_augm
        self.train_resample = train_resample

        self.return_id = return_id
        self.return_session = return_session
        self.return_seg = return_seg

        self.wm_norm = wm_norm
        self.skull_strip = skull_strip

        self.image_col = self._get_image_column(image_type)

    # ============================================================
    # HELPERS
    # ============================================================

    def _get_image_column(self, image_type):
        """Maps image_type to CSV column."""
        mapping = {
            "T1w": "T1aff_path",
        }

        if image_type not in mapping:
            raise ValueError(f"Unsupported image type: {image_type}")

        return mapping[image_type]

    def __len__(self):
        return len(self.data)
    
    # ============================================================
    # DATA LOADING
    # ============================================================

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image = self._load_image(row[self.image_col])
        age = float(row["age"])
        subject_id = row["participant_id"]
        session = row.get("session", None)
        path = row[self.image_col]

        masks = self._get_masks(row) if (self.wm_norm or self.skull_strip or self.return_seg) else None

        # Skull stripping
        if self.skull_strip and masks is not None:
            image = image * (masks['brain_mask'] > 0)

        # Transform 
        if self.transform is not None:
            use_augm = self.train_resample or self.data_augm
            norm_mask = masks['wm_mask'] if (masks and self.wm_norm) else None
            image = self.transform(image, norm_mask, self.wm_norm, use_augm, self.image_col, age)

        out_seg = masks['brain_mask'] if (masks and self.return_seg) else None
        
        return self._format_output(image, age, subject_id, session, path, out_seg)

    # ============================================================
    # INTERNAL UTILITIES
    # ============================================================

    def _load_image(self, path):
        """Loads a NIfTI image and adds channel dimension."""
        img = np.array(nib.load(path).dataobj)
        return np.expand_dims(img, axis=0)

    def _get_masks(self, row):
        """Loads segmentation and derives both full brain and WM masks."""
        seg_path = row.get("synthseg_path")
        raw_seg = np.array(nib.load(seg_path).dataobj).astype(int)

        brain_mask = np.where(raw_seg > 0, 1, 0)
        
        wm_mask = None
        if self.wm_norm or self.return_seg:
            mapped_seg = convert_labelmap(raw_seg, tissue_lut)
            wm_mask = np.where(mapped_seg == 1, 1, 0) 
        
        return {
            'brain_mask': np.expand_dims(brain_mask, axis=0),
            'wm_mask': np.expand_dims(wm_mask, axis=0) if wm_mask is not None else None
        }

    def _format_output(self, image, age, subject_id, session, path, seg):
        """Formats output tuple based on configuration flags."""
        output = [image, age]

        if self.return_seg:
            seg = crop_center(seg.squeeze(), (160, 192, 160))
            output.append(seg)

        if self.return_id:
            output.append(subject_id)

        if self.return_session:
            output.append(session)

        output.append(path)

        return tuple(output)


# ============================================================
#                    DATA MODULE
# ============================================================

class BrainAgeDataModule(LightningDataModule):
    """
    PyTorch Lightning DataModule for brain age estimation.

    Handles:
        - Train / val / test loaders
        - Prototype pushing loader

    Args:
        train_dataset, val_dataset, test_dataset, push_dataset
        batch_size (int)
        num_workers (int)
    """

    def __init__(
        self,
        train_dataset,
        val_dataset,
        test_dataset,
        push_dataset,
        batch_size,
        num_workers,
        collate_function=collate_func_crossSec,
    ):
        super().__init__()

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.push_dataset = push_dataset

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.collate_fn = collate_function

    # ============================================================
    # DATALOADERS
    # ============================================================

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            drop_last=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

    def push_dataloader(self):
        return DataLoader(
            self.push_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )