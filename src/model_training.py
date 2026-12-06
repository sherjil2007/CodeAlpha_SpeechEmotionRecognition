"""
model_training.py - build and train the three emotion classifiers.

  Random Forest : many decision trees vote (works on the feature vectors)
  SVM           : finds the best boundary between emotions (features are scaled first)
  CNN           : a small convolutional neural network that "looks at" the Mel spectrogram

TensorFlow is imported only when the CNN is needed, so the Random Forest and
SVM still work if TensorFlow is not installed.
"""

from typing import Dict, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from feature_extraction import cnn_batch
from src.config import (
    CNN_BATCH_SIZE,
    CNN_EPOCHS,
    CNN_INPUT_SHAPE,
    EARLY_STOPPING_PATIENCE,
    RANDOM_STATE,
)


# ------------------------------------------------------ classical models
def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Random Forest on the statistical audio features (no scaling needed for trees)."""
    model = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",   # gives the smaller 'neutral' class more weight
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return model.fit(X_train, y_train)


def train_svm(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    """
    SVM with an RBF kernel. SVMs are sensitive to feature size, so a StandardScaler
    is part of the model and is fitted on the training data only.

    A plain SVM gives no probabilities, so it is wrapped in CalibratedClassifierCV,
    which learns to turn SVM scores into probability estimates (5-fold, training data only).
    """
    svm = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)),
        ]
    )
    return model.fit(X_train, y_train)


# ------------------------------------------------------------------- CNN
def tensorflow_available() -> bool:
    """True if TensorFlow can be imported."""
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


def build_cnn(n_classes: int, input_shape: Tuple[int, int, int] = CNN_INPUT_SHAPE):
    """
    Small CNN for Mel-spectrogram "images" (64 mel bands x 130 time frames x 1 channel).

    Each block: Convolution -> BatchNorm -> ReLU -> MaxPooling -> Dropout
    Head      : GlobalAveragePooling -> Dense(128, ReLU) -> Dropout -> Dense(Softmax)
    """
    from tensorflow.keras import layers, models, optimizers

    def conv_block(filters: int):
        return [
            layers.Conv2D(filters, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
        ]

    model = models.Sequential(
        [layers.Input(shape=input_shape)]
        + conv_block(32)
        + conv_block(64)
        + conv_block(128)
        + [
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(n_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",   # labels are integers 0..n_classes-1
        metrics=["accuracy"],
    )
    return model


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    epochs: int = CNN_EPOCHS,
) -> Tuple[object, Dict[str, list]]:
    """
    Train the CNN with early stopping on the VALIDATION loss (test speakers are never used here).
    Returns (model, history_dict).
    """
    import tensorflow as tf
    from tensorflow.keras import callbacks

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = build_cnn(n_classes)
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    stoppers = [
        callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]
    history = model.fit(
        cnn_batch(X_train), y_train,
        validation_data=(cnn_batch(X_val), y_val),
        epochs=epochs,
        batch_size=CNN_BATCH_SIZE,
        class_weight=class_weight,
        callbacks=stoppers,
        verbose=2,
    )
    clean_history = {key: [float(v) for v in values] for key, values in history.history.items()}
    return model, clean_history


# --------------------------------------------------------- common helper
def get_probabilities(model_key: str, model, vectors: np.ndarray = None, spectrograms: np.ndarray = None) -> np.ndarray:
    """
    Class probabilities, shape (n_samples, n_classes), for any of the three models.

    Random Forest / SVM use `vectors`; the CNN uses `spectrograms`.
    Column i corresponds to label-encoder class i.
    """
    if model_key == "CNN":
        if spectrograms is None:
            raise ValueError("The CNN needs spectrogram input.")
        return np.asarray(model.predict(cnn_batch(spectrograms), verbose=0))
    if vectors is None:
        raise ValueError(f"{model_key} needs a feature-vector input.")
    return model.predict_proba(vectors)
