"""Training entry point.

Usage (from project root):
    python -m src.train --dataset ravdess
    python -m src.train --dataset tess --data_dir data/tess
"""
import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks

from . import config
from .dataset import list_files, split_items, build_xy
from .features import compute_norm_stats, normalize
from .model import build_model, save_artifacts
from .evaluate import evaluate, plot_history


def main(args) -> None:
    tf.keras.utils.set_random_seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    data_dir = args.data_dir or config.DATA_DIR / args.dataset

    items = list_files(args.dataset, data_dir)
    classes = sorted({i[1] for i in items})
    print(f"Found {len(items)} files, classes: {classes}")

    train, val, test = split_items(items, args.dataset)
    print(f"Split -> train {len(train)}, val {len(val)}, test {len(test)}")

    print("Extracting features (augmentation on train only)...")
    X_tr, y_tr = build_xy(train, classes, do_augment=not args.no_augment, rng=rng)
    X_va, y_va = build_xy(val, classes)
    X_te, y_te = build_xy(test, classes)

    mean, std = compute_norm_stats(X_tr)
    X_tr, X_va, X_te = (normalize(x, mean, std) for x in (X_tr, X_va, X_te))

    model = build_model(X_tr.shape[1:], len(classes))
    model.summary()
    cbs = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=15,
                                restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=5, min_lr=1e-5),
    ]
    history = model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                        epochs=args.epochs, batch_size=config.BATCH_SIZE,
                        callbacks=cbs)

    plot_history(history)
    evaluate(model, X_te, y_te, classes)
    save_artifacts(model, mean, std, classes)
    print(f"Saved model to {config.MODELS_DIR}/ and reports to {config.REPORTS_DIR}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train speech emotion recognition model")
    ap.add_argument("--dataset", choices=["ravdess", "tess"], default="ravdess")
    ap.add_argument("--data_dir", default=None,
                    help="Defaults to data/<dataset>")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--no_augment", action="store_true")
    main(ap.parse_args())
