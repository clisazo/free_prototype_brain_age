"""
Model definitions for prototype-based brain age estimation.

This module contains:
- SFCN-based feature extractor
- Prototype network (ProtoModel)
- Optional decoder + discriminator (for reconstruction / GAN training)
- PyTorch Lightning wrapper (ProtoLitModel)

"""


import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
import nibabel as nib

import lightning as L
from lightning import LightningModule

from loss_functions import RegressionMetricLoss
from push_prototypes import PushPrototypes


# ============================================================
#                    FEATURE EXTRACTOR
# ============================================================

class SFCN_features(nn.Module):
    """
    3D SFCN feature extractor (without classification head).

    This module follows the architecture of the Simple Fully
    Convolutional Network (SFCN) commonly used for brain age estimation (Peng et al., 2021).

    Args:
        input_channels (int): Number of input channels (e.g., 1 for MRI).
        channel_number (list[int]): Channels per convolutional block.
        dropout (bool): Whether to apply dropout at the end.
        return_conv3 (bool): If True, returns features after conv_3.
    """

    def __init__(
        self,
        input_channels=1,
        channel_number=[32, 64, 128, 256, 256, 64],
        dropout=False,
        return_conv3=False,
    ):
        super().__init__()

        self.return_conv3 = return_conv3
        self.feature_extractor = nn.Sequential()
        n_layer = len(channel_number)

        for i in range(n_layer):
            in_channel = input_channels if i == 0 else channel_number[i - 1]
            out_channel = channel_number[i]

            if i < n_layer - 1:
                block = self.conv_block(in_channel, out_channel, maxpool=True)
            else:
                block = self.conv_block(
                    in_channel,
                    out_channel,
                    maxpool=False,
                    kernel_size=1,
                    padding=0,
                )

            self.feature_extractor.add_module(f"conv_{i}", block)

        if dropout:
            self.feature_extractor.add_module("dropout", nn.Dropout3d(0.5))

    @staticmethod
    def conv_block(
        in_channel,
        out_channel,
        kernel_size=3,
        padding=1,
        maxpool=True,
        maxpool_stride=2,
    ):
        """Single convolutional block used in SFCN."""
        layers = [
            nn.Conv3d(in_channel, out_channel, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm3d(out_channel),
            nn.ReLU(inplace=True),
        ]

        if maxpool:
            layers.append(nn.MaxPool3d(2, stride=maxpool_stride))

        return nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass through feature extractor."""
        if self.return_conv3:
            for name, layer in self.feature_extractor.named_children():
                x = layer(x)
                if name == "conv_3":
                    return x
        else:
            return self.feature_extractor(x)


# ============================================================
#                    DECODER + GAN
# ============================================================

class ResBlock3D(nn.Module):
    """
    3D residual block used in the decoder.

    Helps refine reconstructions and improve sharpness.
    """

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.InstanceNorm3d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.InstanceNorm3d(channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + identity)


class Decoder3D_Res(nn.Module):
    """
    3D decoder with residual refinement blocks.

    Mirrors the encoder structure using:
    - Upsampling (trilinear)
    - Conv + InstanceNorm + ReLU
    - Residual refinement

    Used for:
    - Image reconstruction
    - Prototype visualization
    """

    def __init__(
        self,
        in_channels,
        encoder_channel_number,
        output_channels=1,
        final_activation=None,
    ):
        super().__init__()

        enc_rev = list(reversed(encoder_channel_number))
        layers = []
        curr_in = in_channels

        for i in range(len(enc_rev) - 1):
            target_ch = enc_rev[i + 1]

            layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True),
                    nn.Conv3d(curr_in, target_ch, kernel_size=3, padding=1),
                    nn.InstanceNorm3d(target_ch),
                    nn.ReLU(inplace=True),
                    ResBlock3D(target_ch),
                ]
            )

            curr_in = target_ch

        layers.append(nn.Conv3d(curr_in, output_channels, kernel_size=3, padding=1))

        if final_activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif final_activation == "tanh":
            layers.append(nn.Tanh())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class Discriminator3D(nn.Module):
    """
    3D PatchGAN-style discriminator.

    Used for adversarial training of reconstructions.
    """

    def __init__(self, in_channels=1, base_filters=64):
        super().__init__()

        def block(in_f, out_f, normalize=True):
            layers = [nn.Conv3d(in_f, out_f, 4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm3d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, base_filters, normalize=False),
            *block(base_filters, base_filters * 2),
            *block(base_filters * 2, base_filters * 4),
            nn.Conv3d(base_filters * 4, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.model(x)


# ============================================================
#                    PROTOTYPE MODEL
# ============================================================

class ProtoModel(nn.Module):
    """
    Prototype-based regression model for brain age estimation.

    Pipeline:
        Input → Feature extractor → (Optional add-on layers)
              → Prototype distance computation → Age prediction

    Optional:
        - Decoder for reconstruction
        - GAN discriminator (handled in Lightning module)

    Key idea:
        Prediction is computed as a weighted average of prototype ages,
        where weights depend on distance in embedding space.
    """

    def __init__(self, network_params, init_weights=True):
        super().__init__()
        self.network_params = network_params

        # --------------------------
        # Feature extractor
        # --------------------------
        self.set_features_backbone()

        # --------------------------
        # Add-on layers
        # --------------------------
        if self.network_params.use_add_on_layers:
            self.create_add_on_layers()
            if init_weights:
                self._initialize_weights()

        # --------------------------
        # Prototypes
        # --------------------------
        self.create_prototypes()

        # Distance scaling parameter
        self.emb_loss_s = nn.Parameter(
            torch.ones(1) * self.network_params.init_emb_s, requires_grad=True
        )

        # Distance clipping radius (fixed)
        self.r = nn.Parameter(
            torch.tensor([self.network_params.prediction_r_init]),
            requires_grad=False,
        )

        # --------------------------
        # Optional decoder
        # --------------------------
        self.decoder = self._build_decoder_if_needed()

    def set_features_backbone(self):
        """Initializes backbone network."""
        if self.network_params.base_architecture == "SFCN":
            self.features = SFCN_features(
                input_channels=self.network_params.in_channels,
                channel_number=self.network_params.channel_number,
                dropout=self.network_params.dropout,
                return_conv3=False,
            )
        else:
            raise NotImplementedError
    
    def create_add_on_layers(self):
        """Creates two additional layers at the end of the feature backbone."""
        # Determine number of channels of last feature layer (= num input channels to add-on layers)
        if self.network_params.base_architecture == "SFCN":
            first_add_on_layer_in_channels = self.network_params.channel_number[-1]
        else:
            raise NotImplementedError

        # Create the layer block of activations
        self.add_on_layers = nn.Sequential(
            nn.Conv3d(
                in_channels=first_add_on_layer_in_channels,
                out_channels=self.network_params.proto_shape[1],
                kernel_size=1,
                stride=1,
            ),
            nn.ReLU(),
            nn.Conv3d(in_channels=self.network_params.proto_shape[1], out_channels=self.network_params.proto_shape[1], kernel_size=1),
        )

        # Add the last activation layer
        self.add_on_layers.add_module("sigmoid", nn.Sigmoid())
    
    def _initialize_weights(self):
        """Initializes the additional layer weights in the network."""
        for m in self.add_on_layers.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def create_prototypes(self):
        """Creates the prototype tensors as parameters of the model."""
        dummy_data = torch.zeros((1, self.network_params.in_channels, self.network_params.img_size[1], self.network_params.img_size[2], self.network_params.img_size[3]))
        outconv = self.features(dummy_data)

        if self.network_params.use_add_on_layers:
            outconv = self.add_on_layers(outconv)

        self.output_size_conv = outconv.shape[2:]  # tuple like (D, H, W)
        self.output_size_conv = tuple(int(s) for s in self.output_size_conv)

        # Create prototypes and prototype classes
        self.prototype_vectors = nn.Parameter(torch.rand(self.network_params.proto_shape), requires_grad=True)
        proto_classes = torch.linspace(self.network_params.proto_range[0], self.network_params.proto_range[1], steps=int(self.network_params.num_prototypes))

        self.register_buffer('prototype_classes', proto_classes.float())
        self.register_buffer("prototype_images", torch.zeros(self.network_params.num_prototypes, self.network_params.img_size[1], self.network_params.img_size[2], self.network_params.img_size[3], dtype=torch.uint8))
    
    def load_pretrained_sfcn_features(self, pretrained_path):
        """Loads pretrained SFCN weights into the feature extractor."""
        print(f"Loading pretrained SFCN weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location='cpu')

        # Handle checkpoints saved with 'state_dict' key
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']

        cleaned_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                k = k[len("module."):]
            # Skip classifier weights 
            if k.startswith("classifier."):
                continue
            cleaned_state_dict[k] = v

        # Load into the ProtoModel’s feature extractor
        missing, unexpected = self.features.load_state_dict(cleaned_state_dict, strict=False)

        print(f"Loaded SFCN features with {len(cleaned_state_dict)} layers.")
        if missing:
            print(f"Missing keys when loading SFCN features: {missing}")
        if unexpected:
            print(f"Unexpected keys when loading SFCN features: {unexpected}")

    def _build_decoder_if_needed(self):
        """Creates decoder dynamically based on feature size."""
        if not getattr(self.network_params, "use_decoder", False):
            return None

        with torch.no_grad():
            dummy = torch.zeros(
                (1, self.network_params.in_channels, *self.network_params.img_size[1:])
            )
            bottleneck = self.conv_features(dummy)

        return Decoder3D_Res(
            in_channels=bottleneck.shape[1],
            encoder_channel_number=self.network_params.dec_channel_number,
            output_channels=self.network_params.in_channels,
            final_activation=getattr(self.network_params, "decoder_final_activation", None),
        )

    def conv_features(self, x):
        """Extract convolutional features."""
        x = self.features(x)
        if self.network_params.use_add_on_layers:
            x = self.add_on_layers(x)
        return x

    def avg_pool_distances(self, x):
        """
        Computes distances between input and prototypes.

        Strategy:
            - Global average pooling on feature maps
            - Euclidean distance in embedding space
        """
        conv_features = self.conv_features(x)

        conv_avg = F.avg_pool3d(conv_features, conv_features.shape[2:])
        proto_avg = F.avg_pool3d(self.prototype_vectors, self.prototype_vectors.shape[2:])

        distances = torch.cdist(
            conv_avg.squeeze(), proto_avg.squeeze(), p=2
        ) * self.emb_loss_s

        return conv_avg, distances.unsqueeze(-1).unsqueeze(-1)

    def forward(self, x, train=False, current_epoch=0):
        """
        Forward pass.

        Returns:
            dict with:
                - distances
                - features
                - predictions (if not training)
                - reconstruction (if decoder enabled)
        """
        conv_features, min_distances = self.avg_pool_distances(x)
        min_distances = min_distances.squeeze()

        conv_features_full = self.conv_features(x)

        output = {
            "min_distances": min_distances,
            "conv_features": conv_features,
            "spatial_features": conv_features_full,
        }

        # Reconstruction
        if self.decoder is not None:
            output["reconstruction"] = self.decoder(conv_features_full)

        # Prediction
        if not train:
            output.update(self.compute_age_predictions(min_distances))

        return output

    def compute_age_predictions(self, distances):
        """
        Converts prototype distances into age prediction.

        Uses Gaussian weighting over prototypes.
        """
        clipped = torch.where(distances > self.r, torch.inf, distances)

        w = torch.exp(-(clipped**2) / (2 * (self.r / 3) ** 2))
        proto_classes = self.prototype_classes.unsqueeze(0)

        pred_raw = torch.sum(proto_classes * w, dim=1) / torch.sum(w, dim=1)

        # Handle NaNs
        mask = torch.isnan(pred_raw)
        if mask.any():
            closest_idx = torch.argmin(distances, dim=1)
            pred_raw[mask] = self.prototype_classes[closest_idx[mask]]

        return {"logits": pred_raw}
    
class ProtoLitModel(LightningModule):
    """
    PyTorch Lightning module for training the prototype-based brain age model.

    Supports:
        - Prototype regression loss
        - Optional image reconstruction (decoder)
        - Optional adversarial training (GAN)

    Training structure:
        Phase 1: Train generator (ProtoModel)
        Phase 2: Train discriminator (if enabled)

    Args:
        params: Configuration object (training + model parameters)
        dataloader_push: Optional dataloader for prototype pushing
        results_prefix: Prefix for saved results
    """

    def __init__(self, params, dataloader_push=None, results_prefix="test"):
        super().__init__()

        self.save_hyperparameters("params")

        self.params = params
        self.dataloader_push = dataloader_push
        self.results_prefix = results_prefix

        # --------------------------
        # Model (Generator)
        # --------------------------
        self.model = ProtoModel(network_params=self.params.network_params)

        if self.params.network_params.base_architecture == "SFCN":
            pretrained_path = "/home/clara/brain_age_estimation/UKB_model_weights/run_20190719_00_epoch_best_mae.p"
            self.model.load_pretrained_sfcn_features(pretrained_path)

        # --------------------------
        # Optional Discriminator
        # --------------------------
        self.use_decoder = self.params.network_params.use_decoder
        self.use_discriminator = getattr(
            self.params.network_params, "use_discriminator", False
        )

        if self.use_decoder:
            self.discriminator = Discriminator3D(
                in_channels=self.params.network_params.in_channels
            )
            self.adv_criterion = nn.MSELoss()  # LSGAN

        # --------------------------
        # Loss functions
        # --------------------------
        self.loss_fn = RegressionMetricLoss(self.params.loss_coefs)

        if self.use_decoder:
            if self.params.recon_loss_type == "MSE":
                self.recon_loss_fn = nn.MSELoss()
            elif self.params.recon_loss_type == "L1":
                self.recon_loss_fn = nn.L1Loss()
            else:
                raise ValueError("Unsupported recon loss")

        # --------------------------
        # Metrics
        # --------------------------
        self.val_mae = torchmetrics.MeanAbsoluteError()
        self.test_mae = torchmetrics.MeanAbsoluteError()

        # --------------------------
        # Test storage
        # --------------------------
        self.test_preds = []
        self.test_targets = []
        self.test_paths = []
        self.test_ids = []
        self.test_sessions = []

        self.test_spatial_features = []
        self.test_distances = []

        # Manual optimization required for GANs
        self.automatic_optimization = False

    # ============================================================
    # FORWARD
    # ============================================================

    def forward(self, x):
        return self.model(x, train=self.training)

    # ============================================================
    # TRAINING STEP
    # ============================================================

    def training_step(self, batch, batch_idx):
        """
        Training step with manual optimization.

        If GAN is enabled:
            1. Update generator
            2. Update discriminator
        """

        x, y, _ = batch
        y = y.float().squeeze()

        # Get optimizers
        if self.use_decoder:
            opt_g, opt_d = self.optimizers()
        else:
            opt_g = self.optimizers()

        # ======================================================
        # PHASE 1: GENERATOR UPDATE
        # ======================================================
        out = self.model(x, train=True)

        # --- 1. Prototype regression loss ---
        loss_proto = self.loss_fn(y, self.model, out)
        total_g_loss = loss_proto.clone()

        # --- 2. Reconstruction + GAN losses ---
        if self.use_decoder:
            recon_img = out["reconstruction"]

            # Pixel reconstruction loss
            loss_img = (
                self.recon_loss_fn(recon_img, x)
                * self.params.loss_coefs.img_recon_weight
            )

            # Prototype reconstruction loss
            proto_batch = self._get_closest_prototypes(out)
            proto_recon = self.model.decoder(proto_batch)

            loss_proto_recon = (
                self.recon_loss_fn(proto_recon, x)
                * self.params.loss_coefs.proto_recon_weight
            )

            # Adversarial loss (generator tries to fool discriminator)
            adv_loss = self._generator_adv_loss(recon_img, proto_recon)

            adv_weight = (
                getattr(self.params.loss_coefs, "adv_weight", 0.1)
                if self.use_discriminator
                else 0.0
            )

            total_g_loss += loss_img + loss_proto_recon + adv_loss * adv_weight

            # Logging
            self.log_dict(
                {
                    "train/g_loss": total_g_loss,
                    "train/proto_loss": loss_proto,
                    "train/recon_img": loss_img,
                    "train/recon_proto": loss_proto_recon,
                    "train/adv": adv_loss,
                },
                prog_bar=True,
            )

        # Update generator
        opt_g.zero_grad()
        self.manual_backward(total_g_loss)
        opt_g.step()

        # ======================================================
        # PHASE 2: DISCRIMINATOR UPDATE
        # ======================================================
        if self.use_decoder and self.use_discriminator:
            d_loss = self._discriminator_step(x, recon_img, proto_recon, opt_d)
            self.log("train/d_loss", d_loss, prog_bar=True)

    # ============================================================
    # HELPER METHODS (TRAINING)
    # ============================================================

    def _get_closest_prototypes(self, out):
        """Returns prototype tensors closest to each sample."""
        min_distances = out["min_distances"]
        idx = torch.argmin(min_distances, dim=1)
        return self.model.prototype_vectors[idx]

    def _generator_adv_loss(self, recon_img, proto_recon):
        """Adversarial loss for generator."""
        validity_img = self.discriminator(recon_img)
        validity_proto = self.discriminator(proto_recon)

        target_real = torch.ones_like(validity_img)

        return 0.5 * (
            self.adv_criterion(validity_img, target_real)
            + self.adv_criterion(validity_proto, target_real)
        )

    def _discriminator_step(self, real, fake_img, fake_proto, optimizer):
        """Single discriminator update step."""

        # Real
        pred_real = self.discriminator(real)
        loss_real = self.adv_criterion(pred_real, torch.ones_like(pred_real))

        # Fake
        pred_fake_img = self.discriminator(fake_img.detach())
        pred_fake_proto = self.discriminator(fake_proto.detach())

        loss_fake = (
            self.adv_criterion(pred_fake_img, torch.zeros_like(pred_fake_img))
            + self.adv_criterion(pred_fake_proto, torch.zeros_like(pred_fake_proto))
        ) * 0.5

        loss = (loss_real + loss_fake) / 2

        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()

        return loss

    def _log_visualization(self, real_imgs, fake_imgs,prefix="val"):
        """
        Logs a middle-slice comparison of real vs reconstructed images to TensorBoard.
        """
        if self.logger is None:
            return

        # Take the first image in the batch
        real = real_imgs[0, 0] 
        fake = fake_imgs[0, 0]
        
        mid_slice = real.shape[2] // 2
        
        real_slice = real[:, :, mid_slice].cpu().detach()
        fake_slice = fake[:, :, mid_slice].cpu().detach()
        
        grid = torch.cat((real_slice, fake_slice), dim=1) 
        
        # Add to logger 
        self.logger.experiment.add_image(f"{prefix}_recon_comparison", grid, self.current_epoch, dataformats='HW')

    # ============================================================
    # VALIDATION
    # ============================================================

    def validation_step(self, batch, batch_idx):
        x, y, _ = batch
        y = y.float().squeeze()

        out = self(x)

        # --- Loss ---
        loss_proto = self.loss_fn(y, self.model, out)
        total_loss = loss_proto.clone()

        if self.use_decoder:
            recon = out["reconstruction"]

            loss_img = self.recon_loss_fn(recon, x)
            total_loss += loss_img

            if batch_idx == 0:
                self._log_visualization(x, recon)

        # --- Metrics ---
        self.val_mae(out["logits"], y)

        self.log_dict(
            {
                "val/loss": total_loss,
                "val/mae": self.val_mae,
            },
            prog_bar=True,
        )

        return total_loss

    # ============================================================
    # TESTING
    # ============================================================

    def test_step(self, batch, batch_idx):
        x, y, subject_id, session, path = batch
        y = y.float().squeeze()

        out = self(x)
        pred = out["logits"].squeeze()

        self.test_mae(pred, y)

        # ----------------------------
        # Store basic outputs
        # ----------------------------
        self.test_preds.append(pred.detach().cpu())
        self.test_targets.append(y.detach().cpu())
        self.test_ids.extend(subject_id)
        self.test_sessions.extend(session)
        self.test_paths.extend(path)

        # ----------------------------
        # Optional: store internals
        # ----------------------------
        if "min_distances" in out:
            self.test_distances.append(out["min_distances"].detach().cpu().numpy())

        if "spatial_features" in out:
            self.test_spatial_features.append(out["spatial_features"].detach().cpu().numpy())

        # ----------------------------
        # Optional: reconstructions
        # ----------------------------
        if self.use_decoder and self.params.save_test_reconstructions:
            self._save_nifti_reconstruction(x, out["reconstruction"], path)


    # ============================================================
    # OPTIMIZERS
    # ============================================================

    def configure_optimizers(self):
        opt_params = self.params.optim_params

        opt_g = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=opt_params.joint_optim_lr,
            betas=(0.5, 0.999),
        )

        if self.use_decoder:
            opt_d = torch.optim.Adam(
                self.discriminator.parameters(),
                lr=opt_params.joint_optim_lr,
                betas=(0.5, 0.999),
            )
            return [opt_g, opt_d]

        return opt_g

    # ============================================================
    # PROTOTYPE PUSHING
    # ============================================================

    def on_validation_epoch_start(self):
        """Optional prototype pushing step."""
        if (
            self.params.push_prototypes
            and self.current_epoch in self.params.push_epochs
            and self.dataloader_push is not None
        ):
            self.print(f"Pushing prototypes at epoch {self.current_epoch}")
            PushPrototypes(self).push_prototypes(self.dataloader_push)
    
    def on_test_epoch_end(self):
        import pandas as pd
        import numpy as np
        import os

        preds = torch.cat(self.test_preds).numpy()
        targets = torch.cat(self.test_targets).numpy()

        df = pd.DataFrame({
            "participant_id": self.test_ids,
            "groundtruth_age": targets,
            "predicted_age": preds,
            "session": self.test_sessions,
            "path": self.test_paths,
        })

        os.makedirs(self.params.results_dir, exist_ok=True)

        csv_path = os.path.join(self.params.results_dir, f"{self.results_prefix}_predictions.csv")
        df.to_csv(csv_path, index=False)

        print(f"✅ Saved predictions to {csv_path}")

        # ----------------------------
        # Optional saves
        # ----------------------------
        if len(self.test_distances) > 0:
            np.save(os.path.join(self.params.results_dir, f"{self.results_prefix}_distances.npy"),
                    np.concatenate(self.test_distances, axis=0))

        if self.params.save_spatial_features and len(self.test_spatial_features) > 0:
            self._save_spatial_features()

        if self.params.save_prototypes:
            self._save_prototypes()

        print(f"✅ Test MAE: {self.test_mae.compute().item():.4f}")

        # Clear memory
        self.test_preds.clear()
        self.test_targets.clear()

    # ============================================================
    # HELPER METHODS (TEST)
    # ============================================================
    
    def _save_spatial_features(self):
        import os
        import numpy as np

        feat_dir = os.path.join(self.params.save_path_test_recon, "features")
        os.makedirs(feat_dir, exist_ok=True)

        feats = np.concatenate(self.test_spatial_features, axis=0)

        for feat, path in zip(feats, self.test_paths):
            fname = os.path.basename(path).replace(".nii.gz", "_feat.npy")
            np.save(os.path.join(feat_dir, fname), feat.astype(np.float32))

        print(f"✅ Saved spatial features to {feat_dir}")

    def _save_prototypes(self):
        import os
        import numpy as np

        proto = self.model.prototype_vectors.detach().cpu().numpy()
        path = os.path.join(self.params.results_dir, "prototypes.npy")
        np.save(path, proto.astype(np.float32))

        print(f"✅ Saved prototypes to {path}")