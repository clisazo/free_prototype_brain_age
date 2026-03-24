"""
Experiment configuration for Prototype-based Brain Age Estimation.

Defines:
    - Optimization parameters
    - Loss coefficients
    - Network configuration
    - Global experiment parameters
"""

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
from typing import Optional, List

from dataclasses_json import dataclass_json, Undefined
from enforce_typing import enforce_types


# ============================================================
#                    OPTIMIZATION
# ============================================================

@enforce_types
@dataclass_json
@dataclass
class OptimParams:
    """Optimization hyperparameters."""
    joint_optim_lr: float = 1e-4
    lr_step_size: int = 50
    lr_decay: bool = True
    prototype_lr: float = 1e-2


# ============================================================
#                    LOSSES
# ============================================================

@enforce_types
@dataclass_json
@dataclass
class LossCoefs:
    """Loss weighting coefficients."""
    metric: float = 1.0
    metric_sigma: float = 1.0
    w_leak: float = 0.05

    # Reconstruction
    img_recon_weight: float = 10.0
    proto_recon_weight: float = 10.0

    # Optional losses
    adv_weight: float = 1.0


# ============================================================
#                    NETWORK
# ============================================================

@dataclass_json(undefined=Undefined.RAISE)
@dataclass
class NetworkParams:
    """Model architecture configuration."""

    # --- Input ---
    img_size: List[int] = field(default_factory=lambda: [1, 160, 192, 160])
    in_channels: int = 1
    channel_number=[32, 64, 128, 256, 256, 64]
    dec_channel_number=[16, 32, 64, 128, 128, 32]
    dropout=True

    # --- Backbone ---
    base_architecture: str = "SFCN"
    use_add_on_layers: bool = True


    # --- Prototype layer ---
    num_prototypes: int = 21
    num_channels: int = 512
    init_emb_s: float = 10.0
    prediction_r_init: float = 5.0

    proto_shape: List[int] = field(default_factory=list)
    proto_range: List[int] = field(default_factory=lambda: [55, 96])

    # --- Distance computation ---
    avg_pool: bool = True

    # --- Decoder ---
    use_decoder: bool = True
    decoder_final_activation: Optional[str] = None

    use_discriminator: bool = True

    def set_prototype_shape(self) -> None:
        """
        Define prototype tensor shape based on feature map size.

        """
        D, H, W = 5, 6, 5

        self.proto_shape = [
            self.num_prototypes,
            self.num_channels,
            D, H, W,
        ]


# ============================================================
#                    MAIN PARAMETERS
# ============================================================

@enforce_types
@dataclass_json(undefined=Undefined.RAISE)
@dataclass
class Parameters:
    """
    Main experiment configuration.
    """

    # ------------------- Paths -------------------
    save_basepath: str
    data_csv_path: str = "./data/dataset.csv"

    reference_image_path: Optional[str] = './data/reference_image.nii.gz' # Path to reference image for the affine for nifti saving

    results_path: Optional[Path] = None

    # ------------------- Experiment -------------------
    experiment_run: str = "BrainAge_Proto"
    run_name: str = "Run1"
    experiment_number: str = "001"

    # ------------------- Data -------------------
    image_type: str = "T1w"
    wm_norm: bool = True
    skull_strip: bool = True
    data_augm: bool = True

    bin_range: List[int] = field(default_factory=lambda: [55, 96])

    # ------------------- Training -------------------
    num_train_epochs: int = 100
    batch_size: int = 2
    test_batch_size: int = 4
    num_workers: int = 4

    push_prototypes: bool = False
    push_epochs: List[int] = field(default_factory=lambda: [0, 25, 50, 75, 99])

    # --- Reconstruction options ---
    recon_loss_type: str = 'L1' # 'L1' or 'MSE'

    # ------------------- System -------------------
    seed: int = 42
    gpus: str = "0"
    fast_dev_run: bool = False

    # ------------------- Sub-configs -------------------
    optim_params: OptimParams = field(default_factory=OptimParams)
    loss_coefs: LossCoefs = field(default_factory=LossCoefs)
    network_params: NetworkParams = field(default_factory=NetworkParams)

    # ------------------- Derived paths -------------------
    save_path_experiment: Path = field(init=False)
    save_path: Path = field(init=False)
    save_path_ims: Path = field(init=False)
    save_path_loggers: Path = field(init=False)
    results_dir: Path = field(init=False)

    # -------------------- Saving options --------------------
    save_prototypes: bool = False
    save_spatial_features: bool = False
    save_test_reconstructions: bool = False

    # ============================================================
    #                    INITIALIZATION
    # ============================================================

    def __post_init__(self):
        """Initialize dependent parameters."""
        self.network_params.img_size = self.network_params.img_size
        self.network_params.set_prototype_shape()

    # ============================================================
    #                    PATH MANAGEMENT
    # ============================================================

    def set_savepaths(self, inference: bool = False) -> None:
        """Create experiment directory structure."""

        timestamp = datetime.now().strftime("%Y-%m-%d")

        self.save_path_experiment = (
            Path(self.save_basepath)
            / f"{self.experiment_number}-{timestamp}-{self.experiment_run}"
        )

        self.save_path = self.save_path_experiment / self.run_name
        self.save_path_ims = self.save_path / "img"
        self.save_path_loggers = self.save_path / "loggers"

        if not inference:
            self.save_path_ims.mkdir(parents=True, exist_ok=True)
            self.save_path_loggers.mkdir(parents=True, exist_ok=True)

        # Results directory
        if self.results_path is not None:
            self.results_dir = Path(self.results_path) / "results"
            self.save_path_test_recon = os.path.join(Path(self.results_path), "img/test_reconstructions")
        else:
            self.results_dir = self.save_path / "results"
            self.save_path_test_recon = self.save_path_ims / "test_reconstructions"
            if not inference:
                self.results_dir.mkdir(parents=True, exist_ok=True)
                self.save_path_test_recon.mkdir(parents=True, exist_ok=True)