"""Grad-CAM tumor localization generator for NeuroXAI.

Targets the EfficientNet-B0 ``top_activation`` spatial feature map inside
``brain_hybrid_model.keras`` using ``tf.GradientTape``, with a safe activation-energy
fallback when gradients vanish on uniform/degenerate inputs.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import keras
import numpy as np
import tensorflow as tf

DEFAULT_TARGET_LAYER: str = "top_activation"
GRADCAM_ALPHA: float = 0.42
HOTSPOT_THRESHOLD: float = 0.55


def resolve_target_layer_name(
    model: keras.Model,
    preferred_layer: str = DEFAULT_TARGET_LAYER,
) -> str:
    """Resolve the target 4D spatial convolutional layer name for Grad-CAM."""
    try:
        layer = model.get_layer(preferred_layer)
        if len(layer.output.shape) == 4:
            return layer.name
    except ValueError:
        pass

    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
        except Exception:
            continue
        if len(shape) == 4 and shape[1] is not None and shape[2] is not None:
            if shape[1] > 1 and shape[2] > 1:
                return layer.name

    raise ValueError("Unable to locate a 4D spatial convolutional layer for Grad-CAM.")


def build_gradcam_model(
    model: keras.Model,
    target_layer_name: str = DEFAULT_TARGET_LAYER,
) -> keras.Model:
    """Build a reusable sub-model outputting (conv_feature_maps, class_predictions)."""
    resolved_name = resolve_target_layer_name(model, preferred_layer=target_layer_name)
    target_layer = model.get_layer(resolved_name)
    model_input = model.inputs[0] if len(model.inputs) == 1 else model.inputs
    return keras.Model(
        inputs=model_input,
        outputs=[target_layer.output, model.output],
        name=f"gradcam_{resolved_name}",
    )


def _compute_normalized_heatmap(
    grad_model: keras.Model,
    input_batch: np.ndarray,
    class_index: int,
) -> np.ndarray:
    """Compute a [0.0, 1.0] spatial heatmap using Grad-CAM with activation-energy fallback."""
    tensor_in = tf.convert_to_tensor(input_batch, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(tensor_in, training=False)
        class_score = predictions[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)
    conv_map = conv_outputs[0]

    heatmap: tf.Tensor
    if grads is not None and float(tf.reduce_max(tf.abs(grads))) > 1e-10:
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        weighted = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
        heatmap = tf.nn.relu(weighted)
        if float(tf.reduce_max(heatmap)) <= 1e-10:
            # Fallback to positive spatial activation energy if ReLU zeroed out maps
            heatmap = tf.reduce_mean(tf.nn.relu(conv_map), axis=-1)
    else:
        heatmap = tf.reduce_mean(tf.nn.relu(conv_map), axis=-1)

    heatmap_np = heatmap.numpy().astype(np.float32)
    max_val = float(np.max(heatmap_np))
    if max_val > 1e-12:
        heatmap_np = heatmap_np / max_val
    else:
        heatmap_np = np.zeros_like(heatmap_np, dtype=np.float32)

    return np.clip(heatmap_np, 0.0, 1.0)


def compute_gradcam_metrics(
    heatmap_resized: np.ndarray,
    clahe_resized: np.ndarray,
    hotspot_threshold: float = HOTSPOT_THRESHOLD,
) -> Dict[str, Any]:
    """Compute spatial Grad-CAM telemetry: peak activation, hotspot coverage %, and quadrant."""
    peak_activation = round(float(np.max(heatmap_resized)), 3)

    tissue_mask = clahe_resized > 10
    if not np.any(tissue_mask):
        tissue_mask = np.ones_like(clahe_resized, dtype=bool)

    hotspot_pixels = np.logical_and(tissue_mask, heatmap_resized > hotspot_threshold)
    hotspot_coverage_pct = round(
        (float(np.sum(hotspot_pixels)) / float(np.sum(tissue_mask))) * 100.0,
        2,
    )

    total_mass = float(np.sum(heatmap_resized))
    if total_mass <= 1e-8:
        primary_quadrant = "Central / Sellar Midline"
    else:
        yy, xx = np.indices(heatmap_resized.shape, dtype=np.float32)
        cy_norm = float(np.sum(yy * heatmap_resized) / total_mass) / max(
            heatmap_resized.shape[0] - 1, 1
        )
        cx_norm = float(np.sum(xx * heatmap_resized) / total_mass) / max(
            heatmap_resized.shape[1] - 1, 1
        )
        if 0.40 <= cx_norm <= 0.60 and 0.40 <= cy_norm <= 0.60:
            primary_quadrant = "Central / Sellar Midline"
        else:
            horiz = "Left" if cx_norm < 0.5 else "Right"
            vert = "Frontal / Anterior" if cy_norm < 0.5 else "Parieto-Occipital / Posterior"
            primary_quadrant = f"{horiz} {vert}"

    return {
        "peak_activation": peak_activation,
        "hotspot_coverage_pct": hotspot_coverage_pct,
        "primary_quadrant": primary_quadrant,
    }


def generate_gradcam_overlay(
    model: keras.Model,
    input_batch: np.ndarray,
    clahe_uint8: np.ndarray,
    class_index: int,
    grad_model: keras.Model | None = None,
    alpha: float = GRADCAM_ALPHA,
    output_size: Tuple[int, int] = (224, 224),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate a (224, 224, 3) uint8 RGB Grad-CAM overlay and spatial telemetry metrics."""
    if input_batch.ndim != 4 or input_batch.shape[0] != 1:
        raise ValueError(f"Expected input_batch shape (1, H, W, 3), got {input_batch.shape}")
    if clahe_uint8.ndim != 2 or clahe_uint8.dtype != np.uint8:
        raise ValueError(
            f"Expected 2D uint8 CLAHE image, got shape {clahe_uint8.shape}, dtype {clahe_uint8.dtype}"
        )

    active_grad_model = grad_model or build_gradcam_model(model)
    heatmap_lowres = _compute_normalized_heatmap(active_grad_model, input_batch, class_index)

    heatmap_resized = cv2.resize(
        heatmap_lowres,
        (output_size[1], output_size[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
    heatmap_u8 = np.clip(np.rint(heatmap_resized * 255.0), 0.0, 255.0).astype(np.uint8)

    # OpenCV applyColorMap returns BGR; convert to RGB to keep red hotspots accurate.
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    clahe_resized = (
        clahe_uint8
        if clahe_uint8.shape == output_size
        else cv2.resize(clahe_uint8, (output_size[1], output_size[0]), interpolation=cv2.INTER_LINEAR)
    )
    clahe_rgb = np.stack([clahe_resized, clahe_resized, clahe_resized], axis=-1)

    blended = (1.0 - alpha) * clahe_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    overlay_rgb = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    metrics = compute_gradcam_metrics(heatmap_resized, clahe_resized)
    return overlay_rgb, metrics
