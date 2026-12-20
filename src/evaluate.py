"""Evaluation metrics and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from . import config


def plot_history(history) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, key, title in zip(ax, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        a.plot(history.history[key], label="train")
        a.plot(history.history[f"val_{key}"], label="val")
        a.set_title(title)
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, classes: list) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def evaluate(model, X_test, y_test, classes: list) -> float:
    """Print/save test metrics and confusion matrix. Returns test accuracy."""
    _, acc = model.evaluate(X_test, y_test, verbose=0)
    pred = model.predict(X_test, verbose=0).argmax(axis=1)
    report = classification_report(y_test, pred, labels=range(len(classes)),
                                   target_names=classes, zero_division=0)
    print(f"\nTEST accuracy: {acc:.4f}\n{report}")

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "classification_report.txt").write_text(
        f"Test accuracy: {acc:.4f}\n\n{report}")
    plot_confusion(confusion_matrix(y_test, pred, labels=range(len(classes))), classes)
    return acc
