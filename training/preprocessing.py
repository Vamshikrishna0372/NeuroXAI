"""4-stage clinical MRI preprocessing and controlled artifact perturbation.

Pipeline stages (in exact execution order):
1. Grayscale intensity conversion + Bilinear Resize (224 x 224)
2. Gaussian Denoising (5 x 5 kernel, sigmaX = 1.0)
3. CLAHE Contrast Enhancement (clipLimit = 2.0, tileGridSize = (8, 8))
4. Min-Max Intensity Normalization scaled strictly to [0.0, 1.0], stacked to (224, 224, 3) float32
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np

TARGET_IMAGE_SIZE: Tuple[int, int] = (224, 224)
GAUSSIAN_KERNEL_SIZE: Tuple[int, int] = (5, 5)
GAUSSIAN_SIGMA_X: float = 1.0
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)

ImageSource = Union[str, Path, bytes, bytearray, np.ndarray]


def _to_uint8_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an in-memory NumPy image array to a 2D uint8 grayscale image."""
    if image.size == 0:
        raise ValueError("Input image array is empty.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

    arr = image
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        max_val = float(finite.max())
        if max_val <= 1.0:
            arr = np.clip(finite * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(finite, 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return arr.copy()

    channels = arr.shape[2]
    if channels == 1:
        return arr[:, :, 0].copy()
    if channels == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if channels == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)

    raise ValueError(f"Unsupported channel count {channels} in image shape {image.shape}.")


def load_grayscale_uint8(source: ImageSource) -> np.ndarray:
    """Load an image from disk path, raw bytes, or NumPy array as 2D uint8 grayscale."""
    if isinstance(source, np.ndarray):
        return _to_uint8_grayscale(source)

    if isinstance(source, (bytes, bytearray)):
        buffer = np.frombuffer(source, dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            raise ValueError("Unable to decode MRI image from byte buffer.")
        return decoded

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"MRI image file not found: {path}")
        # np.fromfile + imdecode handles Unicode Windows paths reliably.
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            raise ValueError(f"Unable to decode MRI image file: {path}")
        return decoded

    raise TypeError(f"Unsupported MRI image source type: {type(source).__name__}")


def preprocess_with_stages(
    source: ImageSource,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
) -> Dict[str, np.ndarray]:
    """Run the 4-stage MRI preprocessing pipeline and return all visual stages + tensor.

    Returns a dictionary with keys:
      - ``original``: 2D ``uint8`` grayscale image as loaded
      - ``resized``: ``(224, 224)`` ``uint8`` bilinear-resized image
      - ``denoised``: ``(224, 224)`` ``uint8`` Gaussian-denoised image (5x5, sigmaX=1.0)
      - ``clahe``: ``(224, 224)`` ``uint8`` CLAHE-enhanced image (clipLimit=2.0, grid=8x8)
      - ``tensor``: ``(224, 224, 3)`` ``float32`` tensor min-max normalized to ``[0.0, 1.0]``
    """
    original = load_grayscale_uint8(source)

    # Stage 1: Bilinear Resize to target spatial resolution (width, height)
    resized = cv2.resize(
        original,
        (target_size[1], target_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )

    # Stage 2: Gaussian Denoising (5 x 5 kernel, sigmaX = 1.0)
    denoised = cv2.GaussianBlur(
        resized,
        GAUSSIAN_KERNEL_SIZE,
        sigmaX=GAUSSIAN_SIGMA_X,
    )

    # Stage 3: CLAHE Contrast Enhancement (clipLimit = 2.0, tileGridSize = (8, 8))
    clahe_filter = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID_SIZE,
    )
    clahe_enhanced = clahe_filter.apply(denoised)

    # Stage 4: Min-Max Intensity Normalization strictly to [0.0, 1.0] & 3-channel stack
    clahe_f32 = clahe_enhanced.astype(np.float32)
    min_val = float(clahe_f32.min())
    max_val = float(clahe_f32.max())
    if max_val > min_val:
        normalized = (clahe_f32 - min_val) / (max_val - min_val)
    else:
        normalized = np.zeros_like(clahe_f32, dtype=np.float32)

    normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
    tensor = np.stack([normalized, normalized, normalized], axis=-1).astype(np.float32)

    return {
        "original": original,
        "resized": resized,
        "denoised": denoised,
        "clahe": clahe_enhanced,
        "tensor": tensor,
    }


def preprocess_mri_image(
    source: ImageSource,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
) -> np.ndarray:
    """Preprocess an MRI image into a (224, 224, 3) float32 tensor in [0.0, 1.0]."""
    return preprocess_with_stages(source, target_size=target_size)["tensor"]


def _build_motion_kernel(kernel_size: int, angle_deg: float) -> np.ndarray:
    """Create a normalized 2D directional linear motion-blur kernel."""
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    kernel[center, :] = 1.0

    if angle_deg != 0.0:
        rot_matrix = cv2.getRotationMatrix2D((center, center), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot_matrix, (kernel_size, kernel_size))

    kernel_sum = float(kernel.sum())
    if kernel_sum > 0.0:
        kernel /= kernel_sum
    else:
        kernel[center, center] = 1.0
    return kernel


def apply_mri_artifact(
    image_uint8: np.ndarray,
    noise_level: float = 0.0,
    blur_level: float = 0.0,
    motion_level: float = 0.0,
    angle_deg: float = 15.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Apply controlled scanner blur, directional motion blur, and Gaussian noise.

    All intensity levels are clamped to ``[0.0, 1.0]``. Returns a ``uint8`` array
    with the same shape as ``image_uint8``.
    """
    if not isinstance(image_uint8, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(image_uint8).__name__}")
    if image_uint8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got dtype {image_uint8.dtype}")
    if image_uint8.size == 0 or image_uint8.ndim not in (2, 3):
        raise ValueError(f"Expected non-empty 2D/3D image, got shape {image_uint8.shape}")

    noise = float(np.clip(noise_level, 0.0, 1.0))
    blur = float(np.clip(blur_level, 0.0, 1.0))
    motion = float(np.clip(motion_level, 0.0, 1.0))

    degraded = image_uint8.copy()

    # 1. Scanner defocus / Gaussian blur
    if blur > 0.0:
        ksize = 2 * max(1, int(round(blur * 5.0))) + 1
        sigma = 0.5 + blur * 3.5
        degraded = cv2.GaussianBlur(degraded, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    # 2. Directional patient/coil motion blur
    if motion > 0.0:
        mksize = 2 * max(1, int(round(motion * 9.0))) + 1
        motion_kernel = _build_motion_kernel(mksize, angle_deg=angle_deg)
        degraded = cv2.filter2D(degraded, ddepth=-1, kernel=motion_kernel)

    # 3. Electronic / thermal Gaussian noise
    if noise > 0.0:
        rng = np.random.default_rng(seed)
        sigma_noise = noise * 65.0
        gaussian_noise = rng.normal(loc=0.0, scale=sigma_noise, size=degraded.shape)
        degraded_f32 = degraded.astype(np.float32) + gaussian_noise.astype(np.float32)
        degraded = np.clip(np.rint(degraded_f32), 0.0, 255.0).astype(np.uint8)

    return degraded
