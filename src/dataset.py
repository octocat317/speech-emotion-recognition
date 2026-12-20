"""Dataset discovery, label parsing, splitting and feature-matrix building."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from . import config
from .features import load_wave, extract_features, augment

RAVDESS_MAP = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
               "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
TESS_MAP = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry",
            "fear": "fearful", "disgust": "disgust", "ps": "surprised"}


def list_files(dataset: str, data_dir) -> list:
    """Return sorted list of (path, emotion_label, actor_id_or_None)."""
    items = []
    for path in Path(data_dir).rglob("*.wav"):
        name = path.stem
        if dataset == "ravdess":
            parts = name.split("-")
            if len(parts) != 7 or parts[2] not in RAVDESS_MAP:
                continue
            items.append((path, RAVDESS_MAP[parts[2]], int(parts[6])))
        elif dataset == "tess":
            key = name.split("_")[-1].lower()
            if key not in TESS_MAP:
                continue
            items.append((path, TESS_MAP[key], None))
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
    if not items:
        raise FileNotFoundError(
            f"No usable .wav files for '{dataset}' found in {data_dir}")
    return sorted(items, key=lambda t: str(t[0]))


def split_items(items: list, dataset: str):
    """Train/val/test split. RAVDESS is split by actor (speaker-independent)."""
    if dataset == "ravdess":
        train = [i for i in items if i[2] <= 18]
        val = [i for i in items if 19 <= i[2] <= 21]
        test = [i for i in items if i[2] >= 22]
        return train, val, test
    labels = [i[1] for i in items]
    train, rest = train_test_split(items, test_size=0.3, stratify=labels,
                                   random_state=config.SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=[i[1] for i in rest],
                                 random_state=config.SEED)
    return train, val, test


def build_xy(items: list, classes: list, do_augment: bool = False, rng=None):
    """Load audio and build (X, y). Augmentation should be used on train only."""
    X, y = [], []
    for path, label, _ in items:
        wav = load_wave(path)
        variants = [wav] + (augment(wav, rng) if do_augment else [])
        for v in variants:
            X.append(extract_features(v))
            y.append(classes.index(label))
    return np.stack(X), np.array(y)
