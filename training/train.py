"""End-to-end training & GWO optimization CLI for NeuroXAI.

Example (full production run):
    python training/train.py --dataset "C:/path/to/BrainTumorMRI" --train-per-class 1300 --epochs 30 --batch-size 16 --gwo-iters 20 --gwo-wolves 12 --output-dir backend/artifacts
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Dict, Optional

import keras
import numpy as np

from dataset_loader import (
    DEFAULT_CACHE_DIR,
    DEFAULT_SEED,
    SAMPLES_PER_CLASS_TRAIN,
    _close_memmap,
    create_tf_datasets,
    load_or_build_split_arrays,
)
from evaluate import evaluate_and_export_benchmarks
from gwo_selector import (
    DEFAULT_GWO_ITERS,
    DEFAULT_GWO_WOLVES,
    run_gwo_feature_selection,
    save_gwo_artifacts,
)
from model import build_feature_extractor, build_hybrid_model, extract_features_batched

DEFAULT_OUTPUT_DIR: Path = Path(__file__).resolve().parent.parent / "backend" / "artifacts"


def run_training_pipeline(
    dataset_root: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    train_per_class: int = SAMPLES_PER_CLASS_TRAIN,
    epochs: int = 30,
    batch_size: int = 16,
    gwo_iters: int = DEFAULT_GWO_ITERS,
    gwo_wolves: int = DEFAULT_GWO_WOLVES,
    learning_rate: float = 3e-4,
    seed: int = DEFAULT_SEED,
    weights: Optional[str] = "imagenet",
    use_cache: bool = True,
    cache_dir: Optional[str | Path] = DEFAULT_CACHE_DIR,
) -> Dict[str, Any]:
    """Train hybrid model, run GWO feature selection, evaluate, and export artifacts."""
    keras.utils.set_random_seed(seed)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, _, manifest = create_tf_datasets(
        dataset_root=dataset_root,
        batch_size=batch_size,
        samples_per_class=train_per_class,
        seed=seed,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )

    hybrid_model = build_hybrid_model(
        num_classes=len(manifest.class_names),
        weights=weights,
    )
    hybrid_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        ),
    ]

    history = hybrid_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    model_path = out_dir / "brain_hybrid_model.keras"
    hybrid_model.save(str(model_path))

    # Extract 512-D fusion_features batch-wise across splits
    feature_extractor = build_feature_extractor(hybrid_model)
    arrays = load_or_build_split_arrays(
        manifest=manifest,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )
    try:
        train_x, train_y = arrays["train"]
        val_x, val_y = arrays["val"]
        test_x, test_y = arrays["test"]

        train_features = extract_features_batched(feature_extractor, train_x, batch_size=batch_size)
        val_features = extract_features_batched(feature_extractor, val_x, batch_size=batch_size)
        test_features = extract_features_batched(feature_extractor, test_x, batch_size=batch_size)

        gwo_result = run_gwo_feature_selection(
            x_train=train_features,
            y_train=np.asarray(train_y, dtype=np.int32),
            x_val=val_features,
            y_val=np.asarray(val_y, dtype=np.int32),
            n_wolves=gwo_wolves,
            max_iter=gwo_iters,
            seed=seed,
        )
        save_gwo_artifacts(gwo_result, output_dir=out_dir)

        benchmarks = evaluate_and_export_benchmarks(
            hybrid_model=hybrid_model,
            feature_extractor=feature_extractor,
            gwo_result=gwo_result,
            manifest=manifest,
            test_x=test_x,
            test_y=test_y,
            test_features=test_features,
            training_history=history.history,
            output_dir=out_dir,
            batch_size=batch_size,
            seed=seed,
            n_wolves=gwo_wolves,
            max_iter=gwo_iters,
        )
    finally:
        for x_arr, _ in arrays.values():
            _close_memmap(x_arr)
        del arrays
        gc.collect()

    return benchmarks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train NeuroXAI Hybrid EfficientNet-B0 + ViT model and run GWO selection."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to Brain MRI dataset root containing Training/ and Testing/.",
    )
    parser.add_argument("--train-per-class", type=int, default=SAMPLES_PER_CLASS_TRAIN)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gwo-iters", type=int, default=DEFAULT_GWO_ITERS)
    parser.add_argument("--gwo-wolves", type=int, default=DEFAULT_GWO_WOLVES)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--weights",
        type=str,
        default="imagenet",
        choices=["imagenet", "none"],
        help="EfficientNetB0 backbone weights initialization.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable .npy disk caching under training/cache/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to export trained artifacts (default: backend/artifacts).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weights = None if args.weights.lower() == "none" else args.weights

    # Resolve relative --output-dir reliably from training/ if passed as ../backend/artifacts
    output_dir = args.output_dir
    if not output_dir.is_absolute() and not output_dir.parent.exists():
        candidate = (Path(__file__).resolve().parent / output_dir).resolve()
        if candidate.parent.exists():
            output_dir = candidate

    benchmarks = run_training_pipeline(
        dataset_root=args.dataset,
        output_dir=output_dir,
        train_per_class=args.train_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gwo_iters=args.gwo_iters,
        gwo_wolves=args.gwo_wolves,
        learning_rate=args.learning_rate,
        seed=args.seed,
        weights=weights,
        use_cache=not args.no_cache,
    )

    print(
        f"[NeuroXAI] Training & GWO complete. "
        f"Baseline Test Acc={benchmarks['baseline_hybrid']['test_accuracy']:.4f}, "
        f"Hybrid+GWO Test Acc={benchmarks['hybrid_gwo']['test_accuracy']:.4f}, "
        f"Selected Features={benchmarks['gwo_optimization']['selected_features']}/512"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
