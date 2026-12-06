"""
visualization.py - every chart used by train_model.py and the Streamlit app.

All functions return a matplotlib Figure. Audio plots use plain matplotlib
(imshow / plot), so no extra plotting library is needed.
"""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EMOTION_COLORS, HOP_LENGTH, SAMPLE_RATE

ACCENT = "#2b4c7e"
sns.set_theme(style="whitegrid")


def _finish(fig):
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ data charts
def plot_emotion_distribution(df: pd.DataFrame, title: str = "Emotion distribution"):
    """Bar chart of how many recordings each emotion has (shows class imbalance)."""
    counts = df["emotion"].value_counts().sort_index()
    colors = [EMOTION_COLORS.get(e, ACCENT) for e in counts.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=colors)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=9)
    ax.set_title(title)
    ax.set_ylabel("Number of recordings")
    ax.set_ylim(0, counts.max() * 1.15)
    plt.setp(ax.get_xticklabels(), rotation=25)
    return _finish(fig)


def plot_split_distribution(df: pd.DataFrame):
    """Recordings per emotion in the train / validation / test parts."""
    table = df.groupby(["split", "emotion"]).size().reset_index(name="count")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=table, x="emotion", y="count", hue="split", hue_order=["train", "val", "test"], ax=ax)
    ax.set_title("Recordings per emotion in each split (split by speaker)")
    plt.setp(ax.get_xticklabels(), rotation=25)
    return _finish(fig)


# ----------------------------------------------------------- model charts
def plot_training_history(history: Dict[str, List[float]]):
    """Two panels: accuracy and loss for the training and validation sets."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax_acc.plot(epochs, history["accuracy"], label="Training")
    ax_acc.plot(epochs, history["val_accuracy"], label="Validation")
    ax_acc.set_title("CNN accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.legend()
    ax_loss.plot(epochs, history["loss"], label="Training")
    ax_loss.plot(epochs, history["val_loss"], label="Validation")
    ax_loss.set_title("CNN loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.legend()
    return _finish(fig)


def plot_training_accuracy(history: Dict[str, List[float]]):
    """Training vs validation accuracy only."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(epochs, history["accuracy"], label="Training")
    ax.plot(epochs, history["val_accuracy"], label="Validation")
    ax.set_title("CNN accuracy")
    ax.set_xlabel("Epoch")
    ax.legend()
    return _finish(fig)


def plot_training_loss(history: Dict[str, List[float]]):
    """Training vs validation loss only."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(epochs, history["loss"], label="Training")
    ax.plot(epochs, history["val_loss"], label="Validation")
    ax.set_title("CNN loss")
    ax.set_xlabel("Epoch")
    ax.legend()
    return _finish(fig)


def plot_confusion_matrix(matrix, class_names: List[str], title: str = "Confusion matrix", normalize: bool = True):
    """
    Heat-map of the confusion matrix. Rows = real emotion, columns = predicted.
    With normalize=True each row shows the share of that emotion (so classes of different size compare fairly).
    """
    matrix = np.array(matrix, dtype=float)
    shown = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) if normalize else matrix
    fig, ax = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(shown, annot=True, fmt=".2f" if normalize else ".0f", cmap="Blues", cbar=False, ax=ax,
                xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1 if normalize else None)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("Actual emotion")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    return _finish(fig)


def plot_model_comparison(table: pd.DataFrame):
    """Grouped bars comparing the main test metrics of every model."""
    metrics = ["Test Accuracy", "Test Macro Precision", "Test Macro Recall", "Test Macro F1"]
    melted = table.melt(id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score")
    melted["Metric"] = melted["Metric"].str.replace("Test ", "", regex=False)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax, palette="viridis")
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on the test speakers")
    ax.set_xlabel("")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8)
    return _finish(fig)


def plot_probabilities(probabilities: Dict[str, float]):
    """Horizontal bars with the model's estimated probability for every emotion."""
    ordered = sorted(probabilities.items(), key=lambda item: item[1])
    names = [name.title() for name, _ in ordered]
    values = [value for _, value in ordered]
    colors = [EMOTION_COLORS.get(name, ACCENT) for name, _ in ordered]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.barh(names, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Estimated probability")
    ax.set_title("Model estimates per emotion")
    return _finish(fig)


# ------------------------------------------------------------ audio plots
def plot_waveform(samples: np.ndarray, sr: int = SAMPLE_RATE, title: str = "Waveform"):
    """Amplitude of the sound over time."""
    time = np.arange(len(samples)) / sr
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.plot(time, samples, color=ACCENT, linewidth=0.6)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.set_xlim(0, time[-1] if len(time) else 1)
    return _finish(fig)


def _time_extent(n_frames: int, sr: int):
    return [0, n_frames * HOP_LENGTH / sr]


def plot_mel_spectrogram(mel_db: np.ndarray, sr: int = SAMPLE_RATE, title: str = "Mel spectrogram (dB)"):
    """Mel spectrogram: time on the x-axis, mel frequency band on the y-axis, colour = loudness."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    extent = _time_extent(mel_db.shape[1], sr) + [0, mel_db.shape[0]]
    image = ax.imshow(mel_db, origin="lower", aspect="auto", cmap="magma", extent=extent)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Mel band")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, format="%+2.0f dB")
    return _finish(fig)


def plot_mfcc(mfcc: np.ndarray, sr: int = SAMPLE_RATE, title: str = "MFCC"):
    """MFCC coefficients over time."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    extent = _time_extent(mfcc.shape[1], sr) + [0, mfcc.shape[0]]
    image = ax.imshow(mfcc, origin="lower", aspect="auto", cmap="coolwarm", extent=extent)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("MFCC coefficient")
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
    return _finish(fig)
