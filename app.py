"""Inference app.

    python app.py --audio clip.wav     # command-line prediction
    python app.py                      # launches a web demo (needs: pip install gradio)
"""
import argparse

from src.features import load_wave, extract_features, normalize
from src.model import load_artifacts

_ARTIFACTS = None


def predict_emotion(audio_path) -> dict:
    """Return {emotion: probability} for an audio file."""
    global _ARTIFACTS
    if _ARTIFACTS is None:
        _ARTIFACTS = load_artifacts()
    model, mean, std, classes = _ARTIFACTS
    feats = normalize(extract_features(load_wave(audio_path)), mean, std)
    probs = model.predict(feats[None], verbose=0)[0]
    return {c: float(p) for c, p in zip(classes, probs)}


def run_cli(audio_path) -> None:
    result = predict_emotion(audio_path)
    best = max(result, key=result.get)
    print(f"\nPredicted emotion: {best.upper()}\n")
    for c, p in sorted(result.items(), key=lambda t: -t[1]):
        print(f"  {c:<10s} {p * 100:5.1f}%")


def run_web() -> None:
    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("Install gradio for the web demo: pip install gradio")
    gr.Interface(
        fn=predict_emotion,
        inputs=gr.Audio(sources=["upload", "microphone"], type="filepath"),
        outputs=gr.Label(num_top_classes=8),
        title="Speech Emotion Recognition",
        description="Upload or record a short speech clip to detect the emotion.",
    ).launch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", help="Path to a .wav file (omit to launch web demo)")
    a = ap.parse_args()
    run_cli(a.audio) if a.audio else run_web()
