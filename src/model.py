"""Model definition plus saving/loading of model artifacts."""
import json

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from . import config


def build_model(input_shape, n_classes: int) -> tf.keras.Model:
    """CNN (Conv1D) feature extractor followed by a BiLSTM classifier."""
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(128, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(128))(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def save_artifacts(model, mean, std, classes) -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(config.MODEL_PATH)
    np.savez(config.NORM_PATH, mean=mean, std=std)
    config.CLASSES_PATH.write_text(json.dumps(classes))


def load_artifacts():
    """Return (model, mean, std, classes)."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{config.MODEL_PATH} not found. Train first: python -m src.train")
    model = tf.keras.models.load_model(config.MODEL_PATH)
    norm = np.load(config.NORM_PATH)
    classes = json.loads(config.CLASSES_PATH.read_text())
    return model, norm["mean"], norm["std"], classes
