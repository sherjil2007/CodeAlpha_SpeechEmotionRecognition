"""
predict.py - load the saved models and predict the emotion of one recording.

The audio goes through EXACTLY the same steps as in training
(audio_processor -> feature_extraction), so predictions are comparable.

Command line example:
    python predict.py path/to/recording.wav
    python predict.py path/to/recording.wav --model SVM
"""

import argparse
import json
from typing import Dict, List, Optional

import joblib
import numpy as np

from audio_processor import AudioValidationError, load_and_preprocess
from feature_extraction import FEATURE_VECTOR_SIZE, extract_cnn_input, extract_feature_vector
from src.config import LABEL_ENCODER_PATH, MODEL_FILES, MODEL_INFO_PATH
from src.model_training import get_probabilities


class ModelNotFoundError(FileNotFoundError):
    """Raised when a trained model file does not exist yet."""


def load_model_info() -> Dict:
    """Read models/model_info.json (labels, selected model, audio settings)."""
    if not MODEL_INFO_PATH.exists():
        raise ModelNotFoundError(
            f"Model information not found: {MODEL_INFO_PATH}\nTrain the models first with:  python train_model.py"
        )
    return json.loads(MODEL_INFO_PATH.read_text())


def load_label_encoder():
    """Load the encoder that maps numbers back to emotion names."""
    if not LABEL_ENCODER_PATH.exists():
        raise ModelNotFoundError(
            f"Label encoder not found: {LABEL_ENCODER_PATH}\nTrain the models first with:  python train_model.py"
        )
    return joblib.load(LABEL_ENCODER_PATH)


def available_models() -> List[str]:
    """Names of the models that were trained and saved."""
    info = load_model_info()
    return [name for name in info["available_models"] if MODEL_FILES[name].exists()]


def load_classifier(model_key: str):
    """Load one saved model from disk (no retraining)."""
    if model_key not in MODEL_FILES:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {list(MODEL_FILES)}")
    path = MODEL_FILES[model_key]
    if not path.exists():
        raise ModelNotFoundError(f"Model file not found: {path}\nTrain the models first with:  python train_model.py")
    try:
        if model_key == "CNN":
            from tensorflow.keras.models import load_model

            return load_model(path)
        return joblib.load(path)
    except ModelNotFoundError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"The {model_key} model could not be loaded ({type(error).__name__}: {error}). "
            "It may have been trained with other library versions - re-run  python train_model.py."
        ) from error


def predict_waveform(waveform: np.ndarray, model_key: Optional[str] = None, model=None) -> Dict:
    """
    Predict from an already PREPROCESSED 3-second waveform.

    Returns a dict: emotion, probabilities {emotion: value}, model.
    """
    info = load_model_info()
    encoder = load_label_encoder()
    model_key = model_key or info["selected_model"]
    model = model if model is not None else load_classifier(model_key)

    vector = extract_feature_vector(waveform)
    if vector.size != FEATURE_VECTOR_SIZE:
        raise ValueError("Unexpected number of features extracted from the audio.")

    probabilities = get_probabilities(
        model_key,
        model,
        vectors=vector[np.newaxis, :],
        spectrograms=extract_cnn_input(waveform)[np.newaxis, ...],
    )[0]

    classes = list(encoder.classes_)
    best = int(np.argmax(probabilities))
    return {
        "emotion": classes[best],
        "probabilities": {name: float(p) for name, p in zip(classes, probabilities)},
        "model": model_key,
    }


def predict_file(source, model_key: Optional[str] = None, model=None) -> Dict:
    """Load a recording (path or bytes), preprocess it and predict its emotion."""
    _, waveform = load_and_preprocess(source)
    return predict_waveform(waveform, model_key, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the emotion of a speech recording.")
    parser.add_argument("audio_file", help="path to a .wav (or .mp3) file")
    parser.add_argument("--model", choices=list(MODEL_FILES), default=None, help="model to use (default: best model)")
    args = parser.parse_args()
    try:
        result = predict_file(args.audio_file, args.model)
        print(f"\nModel            : {result['model']}")
        print(f"Predicted emotion: {result['emotion'].upper()}")
        for name, value in sorted(result["probabilities"].items(), key=lambda item: -item[1]):
            print(f"  {name:<10} {value:6.1%}")
        print("\n(Model estimates for an educational demo - not a measurement of real feelings.)")
    except (ModelNotFoundError, AudioValidationError, ValueError, RuntimeError) as error:
        print(f"Error: {error}")
