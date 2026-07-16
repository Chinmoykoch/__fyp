"""
Preprocessing utilities for Sentinel-2 GeoTIFF imagery.

Handles loading individual band TIFFs via rasterio, stacking them
into a 4-channel array, and applying the exact normalization used
during model training.
"""

import numpy as np
import rasterio
import torch
import torchvision.transforms.functional as TF

def load_and_stack_bands(file_paths: list) -> np.ndarray:
    """
    Read 4 single-band GeoTIFFs and stack them into (H, W, 4).
    """
    if len(file_paths) != 4:
        raise ValueError(f"Expected 4 band files, got {len(file_paths)}")

    bands = []
    for path in file_paths:
        with rasterio.open(path) as src:
            band_data = src.read(1).astype(np.float32)
            bands.append(band_data)

    # Stack along last axis → (H, W, 4)
    image = np.stack(bands, axis=-1)
    return image


def normalize_image(image: np.ndarray, device: torch.device, model_type: str = "DeepLabV3+") -> torch.Tensor:
    """
    Apply the exact training normalization and convert to a PyTorch tensor.
    """
    image = image.astype(np.float32)
    # 1. Scale to [0, 1] using max 16-bit value
    image = image / 65535.0
    
    # 2. Centering only for DeepLabV3+ and Segformer
    if model_type in ["DeepLabV3+", "Segformer"]:
        image = (image - 0.5) / 0.5

    # (H, W, C) → (C, H, W) → (1, C, H, W)
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
    
    # 3. Resize if UNet expects 256x256
    if model_type == "UNet":
        tensor = TF.resize(tensor, [256, 256], antialias=True)
        
    return tensor.to(device)
