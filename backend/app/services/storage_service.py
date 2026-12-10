"""Local disk storage service for raw MRI scans, CLAHE outputs, and Grad-CAM overlays."""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image

from app.config import get_settings

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _sanitize_scan_id(scan_id: str) -> str:
    """Validate scan_id to prevent path traversal."""
    cleaned = scan_id.strip()
    if not _SAFE_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Invalid scan_id for filesystem storage: {scan_id!r}")
    return cleaned


def _save_uint8_png(image_u8: np.ndarray, dest_path: Path) -> None:
    """Persist a 2D (grayscale) or 3D (RGB) uint8 NumPy array cleanly as PNG."""
    if not isinstance(image_u8, np.ndarray) or image_u8.dtype != np.uint8:
        raise ValueError("Expected uint8 NumPy image array for PNG persistence.")

    if image_u8.ndim == 2:
        pil_img = Image.fromarray(image_u8, mode="L")
    elif image_u8.ndim == 3 and image_u8.shape[2] == 3:
        pil_img = Image.fromarray(image_u8, mode="RGB")
    elif image_u8.ndim == 3 and image_u8.shape[2] == 1:
        pil_img = Image.fromarray(image_u8[:, :, 0], mode="L")
    else:
        raise ValueError(f"Unsupported image shape for PNG save: {image_u8.shape}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tmp.png")
    pil_img.save(str(tmp_path), format="PNG")
    tmp_path.replace(dest_path)


def array_to_png_data_url(image_u8: np.ndarray) -> str:
    """Encode a 2D grayscale or 3D RGB uint8 image as a base64 PNG data URL."""
    if image_u8.ndim == 2:
        pil_img = Image.fromarray(image_u8, mode="L")
    elif image_u8.ndim == 3 and image_u8.shape[2] == 3:
        pil_img = Image.fromarray(image_u8, mode="RGB")
    else:
        raise ValueError(f"Unsupported image shape for base64 PNG: {image_u8.shape}")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class StorageService:
    """Manages local PNG persistence under uploads/{raw,clahe,gradcam}."""

    def __init__(self, uploads_dir: Optional[str | Path] = None) -> None:
        self.uploads_dir = (
            Path(uploads_dir).resolve() if uploads_dir else get_settings().UPLOADS_DIR.resolve()
        )
        self.raw_dir = self.uploads_dir / "raw"
        self.clahe_dir = self.uploads_dir / "clahe"
        self.gradcam_dir = self.uploads_dir / "gradcam"
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.clahe_dir.mkdir(parents=True, exist_ok=True)
        self.gradcam_dir.mkdir(parents=True, exist_ok=True)

    def save_scan_images(
        self,
        scan_id: str,
        original_img: np.ndarray,
        clahe_img: np.ndarray,
        gradcam_img: np.ndarray,
    ) -> Dict[str, str]:
        """Save original, CLAHE, and Grad-CAM PNGs and return static URLs + paths."""
        safe_id = _sanitize_scan_id(scan_id)
        self.ensure_dirs()

        raw_path = self.raw_dir / f"{safe_id}.png"
        clahe_path = self.clahe_dir / f"{safe_id}.png"
        gradcam_path = self.gradcam_dir / f"{safe_id}.png"

        _save_uint8_png(original_img, raw_path)
        _save_uint8_png(clahe_img, clahe_path)
        _save_uint8_png(gradcam_img, gradcam_path)

        return {
            "raw_url": f"/uploads/raw/{safe_id}.png",
            "clahe_url": f"/uploads/clahe/{safe_id}.png",
            "gradcam_url": f"/uploads/gradcam/{safe_id}.png",
            "raw_path": str(raw_path),
            "clahe_path": str(clahe_path),
            "gradcam_path": str(gradcam_path),
        }

    def resolve_upload_path(self, relative_url: str) -> Path:
        """Resolve an /uploads/<bucket>/<file>.png URL safely inside uploads_dir."""
        cleaned = relative_url.strip().lstrip("/")
        if cleaned.startswith("uploads/"):
            cleaned = cleaned[len("uploads/") :]

        candidate = (self.uploads_dir / cleaned).resolve()
        try:
            candidate.relative_to(self.uploads_dir)
        except ValueError as exc:
            raise ValueError(f"Path escapes uploads directory: {relative_url!r}") from exc
        return candidate

    def delete_scan_images(self, scan_id: str) -> int:
        """Delete raw, CLAHE, and Grad-CAM PNG files for ``scan_id`` if present."""
        safe_id = _sanitize_scan_id(scan_id)
        deleted = 0
        for directory in (self.raw_dir, self.clahe_dir, self.gradcam_dir):
            target = directory / f"{safe_id}.png"
            if target.is_file():
                target.unlink()
                deleted += 1
        return deleted


def get_storage_service() -> StorageService:
    """Return a StorageService configured from application settings."""
    return StorageService(uploads_dir=get_settings().UPLOADS_DIR)
