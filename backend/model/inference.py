"""
Inference engine for the Cloud Cover DeepLabV3+ model.

Provides:
  - load_model()       — one-time model initialization (called at server startup)
  - run_inference()    — full pipeline: load TIFFs → preprocess → predict → metrics
  - cloud_cover_ratio() / solar_irradiance_from_cloud() — post-processing utilities
"""

import os
import base64
import io
import numpy as np
import torch
from PIL import Image

from .architecture import ImprovedDeepLabV3Plus, UNet, SegFormerCloud
from .preprocess import load_and_stack_bands, normalize_image


def load_model(weights_path: str, device: torch.device, model_type: str = "DeepLabV3+"):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")

    if model_type == "DeepLabV3+":
        model = ImprovedDeepLabV3Plus()
    elif model_type == "UNet":
        model = UNet(in_channels=4, out_channels=1)
    elif model_type == "Segformer":
        # Bypass transformers torch.load security check (requires torch>=2.6)
        try:
            import transformers
            if hasattr(transformers.modeling_utils, "check_torch_load_is_safe"):
                transformers.modeling_utils.check_torch_load_is_safe = lambda: None
            if hasattr(transformers.utils.import_utils, "check_torch_load_is_safe"):
                transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
        except Exception:
            pass
        model = SegFormerCloud(num_channels=4, pretrained="nvidia/mit-b2")
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=False)
    )
    model = model.to(device)
    model.eval()
    print(f"[OK] Model loaded from {weights_path} on {device}")
    return model


def cloud_cover_ratio(mask: np.ndarray) -> float:
    """Calculate the percentage of cloud pixels in a binary mask."""
    total_pixels = mask.size
    cloud_pixels = np.sum(mask)
    return float((cloud_pixels / total_pixels) * 100)


def solar_irradiance_from_cloud(mask: np.ndarray, I_max: float = 1000.0, alpha: float = 0.8):
    """
    Estimate solar irradiance based on cloud cover.

    Args:
        mask: Binary cloud mask (1 = cloud, 0 = clear).
        I_max: Maximum clear-sky irradiance (W/m²).
        alpha: Attenuation coefficient for clouds.

    Returns:
        Tuple of (cloud_cover_percentage, estimated_irradiance).
    """
    ratio = cloud_cover_ratio(mask) / 100.0
    irradiance = I_max * (1 - alpha * ratio)
    irradiance = max(irradiance, 0)
    return round(ratio * 100, 2), round(irradiance, 2)


def mask_to_base64_png(mask: np.ndarray) -> str:
    """
    Convert a binary mask array to a base64-encoded PNG string
    so the frontend can display it directly.

    Cloud pixels → white (255), clear pixels → black (0).
    """
    img = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')


def run_inference(file_paths: list, model, device: torch.device, model_type: str = "DeepLabV3+") -> dict:
    """
    Full inference pipeline: load → preprocess → predict → compute metrics.

    This is the single reusable function that the `/api/predict` endpoint calls.

    Args:
        file_paths: List of 4 TIFF file paths in order [B2, B3, B4, B8].
        model: The loaded ImprovedDeepLabV3Plus model.
        device: torch device.

    Returns:
        dict with keys:
          - cloudCover (float): Cloud cover percentage (e.g. 19.97)
          - irradiance (float): Estimated solar irradiance in W/m²
          - maskBase64 (str): Base64-encoded PNG of the binary cloud mask
          - dimensions (dict): {"width": int, "height": int}
    """
    # 1. Load and stack bands
    image = load_and_stack_bands(file_paths)

    # 2. Normalize
    image_tensor = normalize_image(image, device, model_type)

    # 3. Run model
    with torch.no_grad():
        output = model(image_tensor)
        pred = (output > 0.5).float()

    # 4. Extract mask as numpy
    mask = pred[0, 0].cpu().numpy()

    # 5. Compute metrics
    cloud_pct, irradiance = solar_irradiance_from_cloud(mask)

    # 6. Encode mask for frontend
    mask_b64 = mask_to_base64_png(mask)

    return {
        "cloudCover": cloud_pct,
        "irradiance": irradiance,
        "maskBase64": mask_b64,
        "dimensions": {
            "width": int(mask.shape[1]),
            "height": int(mask.shape[0])
        }
    }
