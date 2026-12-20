"""Audio loading, MFCC feature extraction and augmentation."""
import numpy as np
import librosa

from . import config


def fix_length(y: np.ndarray) -> np.ndarray:
    """Pad with zeros or truncate to a fixed number of samples."""
    n = int(config.SR * config.DURATION)
    return np.pad(y, (0, n - len(y))) if len(y) < n else y[:n]


def load_wave(path) -> np.ndarray:
    """Load audio, trim leading/trailing silence, pad/truncate to fixed length."""
    y, _ = librosa.load(str(path), sr=config.SR)
    y, _ = librosa.effects.trim(y, top_db=25)
    return fix_length(y)


def extract_features(y: np.ndarray) -> np.ndarray:
    """MFCC + delta-MFCC -> array of shape (time_frames, 2 * N_MFCC)."""
    mfcc = librosa.feature.mfcc(y=y, sr=config.SR, n_mfcc=config.N_MFCC,
                                hop_length=config.HOP_LENGTH)
    delta = librosa.feature.delta(mfcc)
    return np.vstack([mfcc, delta]).T.astype("float32")


def augment(y: np.ndarray, rng: np.random.Generator) -> list:
    """Return augmented copies of a waveform (noise, pitch shift)."""
    noisy = y + 0.005 * rng.standard_normal(len(y)) * np.max(np.abs(y))
    shifted = librosa.effects.pitch_shift(
        y, sr=config.SR, n_steps=float(rng.choice([-2, -1, 1, 2])))
    return [fix_length(noisy.astype("float32")), fix_length(shifted)]


def compute_norm_stats(X: np.ndarray):
    """Per-feature mean/std over (samples, time)."""
    return X.mean(axis=(0, 1)), X.std(axis=(0, 1)) + 1e-8


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std
