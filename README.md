# Speech Emotion Recognition

A speech emotion recognition system built using TensorFlow/Keras, MFCC features and a CNN-BiLSTM network. It classifies short speech clips into eight emotions using the RAVDESS dataset.

## Features

* Recognizes 8 emotions: angry, calm, disgust, fearful, happy, neutral, sad and surprised.
* Extracts MFCC and delta-MFCC features using Librosa.
* Uses a CNN + Bidirectional LSTM model implemented with TensorFlow/Keras.
* Applies data augmentation (noise and pitch shifting) on the training set only.
* Uses a speaker-independent evaluation: test actors are never seen during training.
* Generates a confusion matrix, training curves and a per-class classification report.
* Provides a command-line predictor and an interactive Gradio web demo to upload or record audio.

## Dataset

This project uses the [RAVDESS](https://zenodo.org/records/1188976) (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset, speech portion.

* Total speech clips: 1,440
* Actors: 24 (12 male, 12 female)
* Number of classes: 8
* Format: WAV audio

The dataset is split by actor to ensure speaker-independent evaluation:

| Split | Actors | Clips |
|---|---|---|
| Training | 1-18 | 1,080 |
| Validation | 19-21 | 180 |
| Testing | 22-24 | 180 |

The code also supports the [TESS](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) dataset via `--dataset tess`.

## Feature Extraction

* Audio is loaded at 22.05 kHz, silence is trimmed, and each clip is padded or truncated to 3 seconds.
* 40 MFCCs plus 40 delta-MFCCs are extracted per frame.
* Each clip becomes a feature matrix of 130 frames × 80 features.
* Features are standardized using the mean and standard deviation of the training set.

## Model Architecture

The classification model is a CNN-BiLSTM consisting of:

* Two Conv1D layers (64 and 128 filters) with ReLU activation and batch normalization.
* Two max-pooling layers.
* A Bidirectional LSTM layer with 128 units.
* A fully connected layer with 64 units.
* Dropout for regularization.
* A softmax output layer with 8 classes.

The model is trained using:

* Optimizer: Adam
* Loss function: Sparse Categorical Cross-Entropy
* Learning rate: 0.001 (reduced automatically on plateau)
* Batch size: 32
* Epochs: up to 80, with early stopping (patience 15) restoring the best weights

## Project Structure

```
speech-emotion-recognition/
├── data/
│   └── ravdess/
├── models/
│   ├── ser_model.keras
│   ├── norm.npz
│   └── classes.json
├── reports/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   └── classification_report.txt
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── features.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```
git clone https://github.com/octocat317/speech-emotion-recognition.git
cd speech-emotion-recognition
```

Create a virtual environment and install the required dependencies:

```
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the RAVDESS speech audio (`Audio_Speech_Actors_01-24.zip`) and extract it into `data/ravdess/`.

## Training and Evaluation

Run the training script from the project root:

```
python -m src.train --dataset ravdess
```

Optional arguments: `--data_dir PATH`, `--epochs N`, `--no_augment`.

After training, the model is automatically evaluated on the held-out test actors. The trained model is saved in the `models/` directory, and the confusion matrix, training curves and classification report are saved in the `reports/` directory.

## Running the Application

Predict the emotion of a single audio file:

```
python app.py --audio data/ravdess/Actor_23/03-01-07-01-02-01-23.wav
```

Or launch the interactive Gradio web demo:

```
python app.py
```

Upload or record a speech clip to receive the predicted emotion and confidence scores for every class.

## Results

**Test Accuracy: 58.89%** (speaker-independent, 8 classes; random guessing is 12.5%)

| Emotion | Precision | Recall | F1-score |
|---|---|---|---|
| Angry | 0.81 | 0.71 | 0.76 |
| Calm | 0.62 | 0.62 | 0.62 |
| Disgust | 0.68 | 0.71 | 0.69 |
| Fearful | 0.65 | 0.54 | 0.59 |
| Happy | 0.35 | 0.38 | 0.36 |
| Neutral | 0.38 | 0.42 | 0.40 |
| Sad | 0.41 | 0.38 | 0.39 |
| Surprised | 0.72 | 0.88 | 0.79 |

### Confusion Matrix

![Confusion Matrix](reports/confusion_matrix.png)

Confusion matrix of the CNN-BiLSTM model on the RAVDESS test actors.

### Training Curves

![Training Curves](reports/training_curves.png)

Training and validation accuracy and loss across epochs.

### Analysis

* High-arousal emotions with distinctive pitch and energy patterns (surprised, angry, disgust) are recognized best.
* Happy, neutral and sad are the hardest classes and are frequently confused with each other.
* The model overfits: training accuracy reaches about 99% while validation accuracy stays near 58%. With only 18 training speakers, the model partly memorizes speaker voices. Early stopping restores the best weights to limit this.

## Future Improvements

* Add SpecAugment (time and frequency masking) and stronger regularization to reduce overfitting.
* Try log-mel spectrograms with a 2D CNN for comparison with MFCC features.
* Use pretrained speech representations such as wav2vec 2.0 or HuBERT.
* Combine multiple datasets (RAVDESS, TESS, EMO-DB) for better speaker diversity.
* Add attention layers to the sequence model.

## Technologies Used

* Python
* TensorFlow / Keras
* Librosa
* NumPy
* scikit-learn
* Matplotlib
* Gradio

## License

This project is intended for educational purposes. The RAVDESS dataset is subject to its own licensing and usage terms (CC BY-NC-SA 4.0).
