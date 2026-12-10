"""Hybrid EfficientNet-B0 + Vision Transformer (ViT) + Attention Fusion architecture.

Accepts (224, 224, 3) float32 MRI tensors scaled to [0.0, 1.0]:
  - Branch A (Local Spatial CNN): Rescaling(255.0) -> EfficientNetB0(pooling="avg")
    projected via Dense(256) + BatchNorm + Dropout -> 256-D local representation.
  - Branch B (Global Patch ViT): 16x16 Conv2D patch embedding (196 tokens, dim=128)
    + learnable positional embeddings + 2 Transformer encoder blocks (4 heads, GELU MLP)
    + GlobalAveragePooling1D projected to 256-D global representation.
  - Attention Fusion: Concatenate (512-D) -> Squeeze-and-Excitation channel gating
    producing named ``fusion_features`` (512-D) -> Dropout(0.35) -> Dense(4, softmax).

Uses 100% built-in Keras layers so exported .keras models reload cleanly without
custom_objects and expose ``top_activation`` + ``fusion_features`` directly.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import keras
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)
DEFAULT_NUM_CLASSES: int = 4
FUSION_FEATURE_DIM: int = 512


def _transformer_encoder_block(
    x: keras.KerasTensor,
    embed_dim: int,
    num_heads: int,
    mlp_dim: int,
    dropout_rate: float,
    block_idx: int,
) -> keras.KerasTensor:
    """Single pre-norm Transformer encoder block with residual connections."""
    prefix = f"vit_block_{block_idx}"
    key_dim = embed_dim // num_heads

    norm1 = keras.layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln1")(x)
    attn_out = keras.layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout_rate,
        name=f"{prefix}_mha",
    )(norm1, norm1)
    attn_out = keras.layers.Dropout(dropout_rate, name=f"{prefix}_attn_drop")(attn_out)
    res1 = keras.layers.Add(name=f"{prefix}_res1")([x, attn_out])

    norm2 = keras.layers.LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln2")(res1)
    mlp = keras.layers.Dense(mlp_dim, activation="gelu", name=f"{prefix}_mlp_fc1")(norm2)
    mlp = keras.layers.Dropout(dropout_rate, name=f"{prefix}_mlp_drop1")(mlp)
    mlp = keras.layers.Dense(embed_dim, name=f"{prefix}_mlp_fc2")(mlp)
    mlp = keras.layers.Dropout(dropout_rate, name=f"{prefix}_mlp_drop2")(mlp)
    return keras.layers.Add(name=f"{prefix}_res2")([res1, mlp])


def _load_efficientnet_backbone(
    effnet_input: keras.KerasTensor,
    weights: Optional[str],
) -> keras.Model:
    """Instantiate EfficientNetB0 with graceful offline fallback if weights fail."""
    if weights == "imagenet":
        try:
            return keras.applications.EfficientNetB0(
                include_top=False,
                weights="imagenet",
                input_tensor=effnet_input,
                pooling="avg",
            )
        except Exception as exc:  # pragma: no cover - offline fallback path
            logger.warning(
                "ImageNet weights unavailable (%s); falling back to weights=None.",
                exc,
            )

    return keras.applications.EfficientNetB0(
        include_top=False,
        weights=None,
        input_tensor=effnet_input,
        pooling="avg",
    )


def build_hybrid_model(
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    num_classes: int = DEFAULT_NUM_CLASSES,
    weights: Optional[str] = "imagenet",
    patch_size: int = 16,
    vit_embed_dim: int = 128,
    vit_heads: int = 4,
    vit_layers: int = 2,
    dropout_rate: float = 0.35,
    freeze_backbone: bool = False,
) -> keras.Model:
    """Construct the dual-branch EfficientNet-B0 + ViT + Attention Fusion model."""
    inputs = keras.Input(shape=input_shape, name="mri_input")

    # ------------------------------------------------------------------
    # Branch A: Local Spatial CNN (EfficientNet-B0 expects [0, 255] input)
    # ------------------------------------------------------------------
    effnet_input = keras.layers.Rescaling(255.0, name="effnet_input_rescale")(inputs)
    backbone = _load_efficientnet_backbone(effnet_input, weights=weights)
    if freeze_backbone:
        backbone.trainable = False

    cnn_proj = keras.layers.Dense(256, activation="relu", name="cnn_proj_dense")(backbone.output)
    cnn_proj = keras.layers.BatchNormalization(name="cnn_proj_bn")(cnn_proj)
    cnn_proj = keras.layers.Dropout(0.30, name="cnn_proj_dropout")(cnn_proj)

    # ------------------------------------------------------------------
    # Branch B: Global Patch Vision Transformer (16x16 patches -> 196 tokens)
    # ------------------------------------------------------------------
    grid_h = input_shape[0] // patch_size
    grid_w = input_shape[1] // patch_size
    num_patches = grid_h * grid_w

    patches = keras.layers.Conv2D(
        filters=vit_embed_dim,
        kernel_size=patch_size,
        strides=patch_size,
        padding="valid",
        name="vit_patch_conv",
    )(inputs)
    tokens = keras.layers.Reshape((num_patches, vit_embed_dim), name="vit_patch_reshape")(patches)

    pos_indices = keras.ops.arange(num_patches)
    pos_embed = keras.layers.Embedding(
        input_dim=num_patches,
        output_dim=vit_embed_dim,
        name="vit_pos_embedding",
    )(pos_indices)
    x = tokens + pos_embed

    for block_idx in range(vit_layers):
        x = _transformer_encoder_block(
            x,
            embed_dim=vit_embed_dim,
            num_heads=vit_heads,
            mlp_dim=vit_embed_dim * 2,
            dropout_rate=0.10,
            block_idx=block_idx,
        )

    x = keras.layers.LayerNormalization(epsilon=1e-6, name="vit_final_ln")(x)
    x = keras.layers.GlobalAveragePooling1D(name="vit_gap")(x)
    vit_proj = keras.layers.Dense(256, activation="relu", name="vit_proj_dense")(x)
    vit_proj = keras.layers.BatchNormalization(name="vit_proj_bn")(vit_proj)
    vit_proj = keras.layers.Dropout(0.30, name="vit_proj_dropout")(vit_proj)

    # ------------------------------------------------------------------
    # Attention Fusion (Squeeze-and-Excitation Gating -> 512-D) & Head
    # ------------------------------------------------------------------
    fused = keras.layers.Concatenate(name="fusion_concat")([cnn_proj, vit_proj])
    se_squeeze = keras.layers.Dense(64, activation="relu", name="fusion_se_reduce")(fused)
    se_excite = keras.layers.Dense(FUSION_FEATURE_DIM, activation="sigmoid", name="fusion_se_excite")(
        se_squeeze
    )
    fusion_features = keras.layers.Multiply(name="fusion_features")([fused, se_excite])

    head = keras.layers.Dropout(dropout_rate, name="head_dropout")(fusion_features)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(head)

    return keras.Model(inputs=inputs, outputs=outputs, name="neuroxai_hybrid_effnet_vit")


def build_feature_extractor(hybrid_model: keras.Model) -> keras.Model:
    """Return a sub-model outputting the 512-D ``fusion_features`` representation."""
    fusion_layer = hybrid_model.get_layer("fusion_features")
    return keras.Model(
        inputs=hybrid_model.input,
        outputs=fusion_layer.output,
        name="neuroxai_fusion_feature_extractor",
    )


def extract_features_batched(
    feature_extractor: keras.Model,
    images: np.ndarray,
    batch_size: int = 16,
) -> np.ndarray:
    """Extract (N, 512) float32 embeddings batch-wise to keep memory bounded."""
    n_samples = len(images)
    if n_samples == 0:
        return np.empty((0, FUSION_FEATURE_DIM), dtype=np.float32)

    features = np.empty((n_samples, FUSION_FEATURE_DIM), dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch = np.asarray(images[start:end], dtype=np.float32)
        preds = feature_extractor(batch, training=False).numpy()
        features[start:end] = preds.astype(np.float32)
    return features
