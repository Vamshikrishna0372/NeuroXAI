"""Self-contained 4-stage clinical MRI preprocessing & artifact simulation for runtime.

Pipeline stages (exact match with offline training):
1. Decode image bytes / array -> Grayscale + Bilinear Resize (224 x 224)
2. Gaussian Denoising (5 x 5 kernel, sigmaX = 1.0)
3. CLAHE Contrast Enhancement (clipLimit = 2.0, tileGridSize = (8, 8))
4. Min-Max Intensity Normalization scaled strictly to [0.0, 1.0] & stacked to (224, 224, 3) float32
"""

from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pydicom

TARGET_IMAGE_SIZE: Tuple[int, int] = (224, 224)
GAUSSIAN_KERNEL_SIZE: Tuple[int, int] = (5, 5)
GAUSSIAN_SIGMA_X: float = 1.0
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)


def _array_to_uint8_grayscale(image_array: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D NumPy image array to a 2D uint8 grayscale image."""
    if not isinstance(image_array, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(image_array).__name__}")
    if image_array.size == 0:
        raise ValueError("Input image array is empty.")
    if image_array.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {image_array.shape}.")

    arr = image_array
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if float(finite.max()) <= 1.0:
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

    raise ValueError(f"Unsupported channel count {channels} in image shape {image_array.shape}.")


def _run_four_stage_pipeline(
    original_gray_u8: np.ndarray,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
) -> Dict[str, np.ndarray]:
    """Execute stages 1-4 from a decoded 2D uint8 grayscale image."""
    # Stage 1: Bilinear Resize to 224 x 224
    resized = cv2.resize(
        original_gray_u8,
        (target_size[1], target_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )

    # Stage 2: Gaussian Denoising (5 x 5, sigmaX = 1.0)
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

    # Stage 4: Min-Max [0.0, 1.0] normalization & 3-channel float32 stack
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
        "original": original_gray_u8,
        "resized": resized,
        "denoised": denoised,
        "clahe": clahe_enhanced,
        "tensor": tensor,
    }


def is_dicom_bytes(image_bytes: bytes, filename: Optional[str] = None) -> bool:
    """Detect whether uploaded bytes or filename represent a DICOM medical file."""
    if filename and filename.strip().lower().endswith(".dcm"):
        return True
    if len(image_bytes) >= 132 and image_bytes[128:132] == b"DICM":
        return True
    return False


def _format_tesla_strength(raw_field: Any) -> Optional[str]:
    if raw_field is None:
        return None
    try:
        val = float(raw_field)
        if val <= 0:
            return None
        return f"{val:.1f}T"
    except (TypeError, ValueError):
        return None


def extract_dicom_slice_and_metadata(
    dicom_bytes: bytes,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode a .dcm MRI file, normalize 12/16-bit pixels to uint8, and extract field strength."""
    try:
        ds = pydicom.dcmread(io.BytesIO(dicom_bytes), force=True)
        pixel_array = ds.pixel_array
    except Exception as exc:
        raise ValueError(f"Unable to decode DICOM pixel array: {exc}") from exc

    arr = np.asarray(pixel_array)
    if arr.size == 0:
        raise ValueError("DICOM pixel array is empty.")

    # Multi-frame DICOM volume -> select center axial slice
    if arr.ndim == 3:
        if arr.shape[2] in (3, 4) and arr.shape[0] >= 16 and arr.shape[1] >= 16:
            arr = _array_to_uint8_grayscale(arr)
        else:
            arr = arr[arr.shape[0] // 2]
    elif arr.ndim == 4:
        arr = arr[arr.shape[0] // 2]
        if arr.ndim == 3:
            arr = _array_to_uint8_grayscale(arr)
    elif arr.ndim != 2:
        raise ValueError(f"Unsupported DICOM image dimensions: shape {arr.shape}.")

    arr_f = arr.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr_f = arr_f * slope + intercept

    arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=0.0, neginf=0.0)
    pmin = float(arr_f.min())
    pmax = float(arr_f.max())
    if pmax > pmin:
        scaled = ((arr_f - pmin) / (pmax - pmin)) * 255.0
    else:
        scaled = np.zeros_like(arr_f, dtype=np.float32)

    u8_slice = np.clip(np.rint(scaled), 0.0, 255.0).astype(np.uint8)
    photometric = str(getattr(ds, "PhotometricInterpretation", "")).strip().upper()
    if photometric == "MONOCHROME1":
        u8_slice = 255 - u8_slice

    meta: Dict[str, Any] = {
        "dicom": True,
        "tesla_strength": _format_tesla_strength(getattr(ds, "MagneticFieldStrength", None)),
        "modality": str(getattr(ds, "Modality", "MR") or "MR").strip(),
    }
    return u8_slice, meta


def preprocess_bytes_with_stages(
    image_bytes: bytes,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
    filename: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Decode raw MRI image or DICOM (.dcm) bytes and run the 4-stage preprocessing pipeline."""
    if not image_bytes:
        raise ValueError("Uploaded MRI file is empty.")

    if is_dicom_bytes(image_bytes, filename=filename):
        dicom_u8, _ = extract_dicom_slice_and_metadata(image_bytes)
        return _run_four_stage_pipeline(dicom_u8, target_size=target_size)

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        # Attempt DICOM fallback for headerless DICOM payloads without .dcm suffix
        try:
            dicom_u8, _ = extract_dicom_slice_and_metadata(image_bytes)
            return _run_four_stage_pipeline(dicom_u8, target_size=target_size)
        except Exception as exc:
            raise ValueError("Unable to decode uploaded MRI image or DICOM bytes.") from exc

    return _run_four_stage_pipeline(decoded, target_size=target_size)


def preprocess_array_with_stages(
    image_array: np.ndarray,
    target_size: Tuple[int, int] = TARGET_IMAGE_SIZE,
) -> Dict[str, np.ndarray]:
    """Convert an in-memory NumPy array to grayscale and run 4-stage preprocessing."""
    original_gray = _array_to_uint8_grayscale(image_array)
    return _run_four_stage_pipeline(original_gray, target_size=target_size)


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
    """Apply controlled scanner blur, directional motion blur, and Gaussian noise."""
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

    if blur > 0.0:
        ksize = 2 * max(1, int(round(blur * 5.0))) + 1
        sigma = 0.5 + blur * 3.5
        degraded = cv2.GaussianBlur(degraded, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    if motion > 0.0:
        mksize = 2 * max(1, int(round(motion * 9.0))) + 1
        motion_kernel = _build_motion_kernel(mksize, angle_deg=angle_deg)
        degraded = cv2.filter2D(degraded, ddepth=-1, kernel=motion_kernel)

    if noise > 0.0:
        rng = np.random.default_rng(seed)
        sigma_noise = noise * 65.0
        gaussian_noise = rng.normal(loc=0.0, scale=sigma_noise, size=degraded.shape)
        degraded_f32 = degraded.astype(np.float32) + gaussian_noise.astype(np.float32)
        degraded = np.clip(np.rint(degraded_f32), 0.0, 255.0).astype(np.uint8)

    return degraded
