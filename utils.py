"""
Utility functions for preprocessing, augmentation, and reproducibility.

Includes:
    - Center cropping
    - Data augmentation
    - Normalization transforms
    - Seed setting
"""

import random

import numpy as np
import torch
import torchio as tio

def convert_labels(lut):
    labels = np.zeros((np.max(list(lut.keys())) + 1,))
    for in_lab, out_lab in lut.items(): labels[in_lab] = out_lab

    return labels

def convert_labelmap(labelmap, lut):
    labels = convert_labels(lut)
    L = labels[labelmap]
    return L

# ============================================================
#                    CROPPING
# ============================================================

def crop_center(data: np.ndarray, out_sp: tuple) -> np.ndarray:
    """
    Crop the center region of a 3D or 4D volume.

    Args:
        data: Input array (3D or 4D with channel dimension).
        out_sp: Desired output spatial shape (D, H, W).

    Returns:
        Cropped array.
    """
    in_sp = data.shape
    nd = np.ndim(data)

    x_crop = int((in_sp[-1] - out_sp[-1]) / 2)
    y_crop = int((in_sp[-2] - out_sp[-2]) / 2)
    z_crop = int((in_sp[-3] - out_sp[-3]) / 2)

    if nd == 3:
        return data[x_crop:-x_crop, y_crop:-y_crop, z_crop:-z_crop]
    elif nd == 4:
        return data[:, x_crop:-x_crop, y_crop:-y_crop, z_crop:-z_crop]
    else:
        raise ValueError(f"Invalid data dimensions: {nd}")


# ============================================================
#                    AUGMENTATION
# ============================================================

def apply_augmentation(image: np.ndarray, image_type: str) -> np.ndarray:
    """
    Apply spatial and intensity augmentations.

    Includes:
        - Random flips
        - Random shifts
        - Random rotations
        - Optional intensity transforms (for T1w)

    Args:
        image: Input image (C, D, H, W)
        image_type: Type of image modality

    Returns:
        Augmented image
    """
    flip_probabilities = [0, 0.5, 0]
    shift_amounts = [2, 2, 2]
    rotation_angle = 5

    # Random flipping
    for axis, prob in enumerate(flip_probabilities):
        if np.random.rand() < prob:
            image = np.flip(image, axis=axis)

    # Random shifts
    for axis in range(3):
        shift = np.random.randint(-shift_amounts[axis], shift_amounts[axis] + 1)
        image = np.roll(image, shift, axis=axis)

    # Random rotation
    angle = np.random.uniform(-rotation_angle, rotation_angle)
    image = rotate_image(image, angle)

    # Intensity augmentation for T1-weighted images
    if image_type == "T1w":
        transform = tio.Compose([
            tio.OneOf({
                tio.RandomBiasField(): 0.5,
                tio.RandomBlur(): 0.5,
            }, p=0.5),
            tio.RescaleIntensity(out_min_max=(0, 1)),
        ])
        image = transform(image)

    return image


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate a 3D volume slice-wise.

    Args:
        image: Input volume (D, H, W)
        angle: Rotation angle in degrees

    Returns:
        Rotated volume
    """
    return np.stack([rotate_single_slice(slice_, angle) for slice_ in image])


def rotate_single_slice(slice_: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate a single 2D slice.

    Uses scipy for interpolation.

    Args:
        slice_: 2D image slice
        angle: Rotation angle

    Returns:
        Rotated slice
    """
    from scipy.ndimage import rotate
    return rotate(slice_, angle, reshape=False, mode="nearest")


# ============================================================
#                    REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
#                    TRANSFORMS
# ============================================================

def _normalize_channel(channel: np.ndarray, seg: np.ndarray, wm_norm: bool) -> np.ndarray:
    """
    Normalize a single channel.

    Uses:
        - White matter normalization if available
        - Otherwise max normalization
    """
    if seg is not None and wm_norm:
        wm_mean = np.mean(channel[seg[0] == 1])
        return channel / wm_mean
    else:
        return channel / np.max(channel)


def _process_image(image, seg, wm_norm):
    """Normalize and crop all channels."""
    processed = []

    for i, channel in enumerate(image):
        if i == 0:
            channel = _normalize_channel(channel, seg, wm_norm)

        channel = crop_center(channel, (160, 192, 160))
        processed.append(channel)

    return np.array(processed, dtype=np.float32)


def train_transform(image, seg=None, wm_norm=True, augm=False, image_type=None, age=None):
    """
    Training transform with optional augmentation.

    Includes:
        - Normalization
        - Cropping
        - Adaptive augmentation (age-dependent)
    """
    data = _process_image(image, seg, wm_norm)

    if augm:
        aug_prob = 0.3

        # Increase augmentation for age extremes
        if age is not None and (age < 60 or age > 80):
            aug_prob = 0.8

        if random.random() < aug_prob:
            data = apply_augmentation(data, image_type)

    return torch.tensor(data, dtype=torch.float32)


def val_transform(image, seg=None, wm_norm=True, augm=False, image_type=None, age=None):
    """Validation transform (no augmentation)."""
    data = _process_image(image, seg, wm_norm)
    return torch.tensor(data, dtype=torch.float32)


def test_transform(image, seg=None, wm_norm=True, augm=False, image_type=None, age=None):
    """Test transform (identical to validation)."""
    data = _process_image(image, seg, wm_norm)
    return torch.tensor(data, dtype=torch.float32)