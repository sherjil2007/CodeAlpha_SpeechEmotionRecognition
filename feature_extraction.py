"""
feature_extraction.py - turn a preprocessed 3-second waveform into numbers.

Two representations are produced:

1. A fixed-length FEATURE VECTOR (mean + standard deviation of six audio
   features) for Random Forest and SVM.
2. A fixed-size LOG-MEL SPECTROGRAM "image" for the CNN.

Audio features in plain English
  MFCC              the "shape" of the voice's frequency spectrum (timbre)
  Chroma            how much energy sits at each of the 12 musical pitch classes
  Mel spectrogram   energy per frequency band over time, on a human-hearing scale
  Spectral contrast difference between spectral peaks and valleys per band
  Zero-crossing     how often the waveform crosses zero (noisiness / sharpness)
  RMS energy        loudness over time
"""

from typing import Dict, List, Tuple

import librosa
import numpy as np

from src.config import (
    CLIP_SAMPLES,
    HOP_LENGTH,
    N_FFT,
    N_FRAMES_CNN,
    N_MELS_CNN,
    N_MELS_STATS,
    N_MFCC,
    SAMPLE_RATE,
)

N_CHROMA = 12
N_CONTRAST = 7   # 6 bands + 1 valley band (librosa default)

# Order matters: this is the order of the columns in the feature vector.
FEATURE_GROUPS: List[Tuple[str, int]] = [
    ("mfcc", N_MFCC),
    ("chroma", N_CHROMA),
    ("mel", N_MELS_STATS),
    ("contrast", N_CONTRAST),
    ("zcr", 1),
    ("rms", 1),
]
FEATURE_VECTOR_SIZE = 2 * sum(size for _, size in FEATURE_GROUPS)   # mean + std for every row


def _check_waveform(samples: np.ndarray) -> np.ndarray:
    """Make sure the waveform is 1-D float32 and exactly CLIP_SAMPLES long."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size != CLIP_SAMPLES:
        raise ValueError(
            f"Expected a 1-D waveform with {CLIP_SAMPLES} samples, got shape {samples.shape}. "
            "Run audio_processor.preprocess_audio() first."
        )
    return samples


def compute_feature_matrices(samples: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, np.ndarray]:
    """Frame-by-frame features. Each matrix has shape (n_features, n_time_frames)."""
    samples = _check_waveform(samples)
    mel_power = librosa.feature.melspectrogram(
        y=samples, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS_STATS
    )
    return {
        "mfcc": librosa.feature.mfcc(y=samples, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH),
        "chroma": librosa.feature.chroma_stft(y=samples, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH),
        "mel": librosa.power_to_db(mel_power, ref=np.max),
        "contrast": librosa.feature.spectral_contrast(y=samples, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH),
        "zcr": librosa.feature.zero_crossing_rate(samples, frame_length=N_FFT, hop_length=HOP_LENGTH),
        "rms": librosa.feature.rms(y=samples, frame_length=N_FFT, hop_length=HOP_LENGTH),
    }


def extract_feature_vector(samples: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Fixed-length vector for Random Forest / SVM:
    the mean and standard deviation over time of every feature row.
    """
    matrices = compute_feature_matrices(samples, sr)
    parts = []
    for name, size in FEATURE_GROUPS:
        matrix = matrices[name]
        if matrix.shape[0] != size:
            raise ValueError(f"Feature '{name}' has {matrix.shape[0]} rows, expected {size}.")
        parts.append(matrix.mean(axis=1))
        parts.append(matrix.std(axis=1))
    vector = np.concatenate(parts).astype(np.float32)

    if vector.size != FEATURE_VECTOR_SIZE:
        raise ValueError(f"Feature vector has {vector.size} values, expected {FEATURE_VECTOR_SIZE}.")
    if not np.all(np.isfinite(vector)):
        raise ValueError("The extracted features contain NaN or infinite values.")
    return vector


def feature_names() -> List[str]:
    """Readable column names matching extract_feature_vector()."""
    names = []
    for group, size in FEATURE_GROUPS:
        for statistic in ("mean", "std"):
            names.extend(f"{group}_{i + 1}_{statistic}" if size > 1 else f"{group}_{statistic}" for i in range(size))
    return names


def extract_cnn_input(samples: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Log-Mel spectrogram of fixed size (N_MELS_CNN x N_FRAMES_CNN), standardised
    to mean 0 / std 1 so every recording has a similar value range.
    """
    samples = _check_waveform(samples)
    mel_power = librosa.feature.melspectrogram(
        y=samples, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS_CNN
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max)

    # Force the exact width (should already match, this is a safety net)
    if log_mel.shape[1] < N_FRAMES_CNN:
        log_mel = np.pad(log_mel, ((0, 0), (0, N_FRAMES_CNN - log_mel.shape[1])), mode="minimum")
    log_mel = log_mel[:, :N_FRAMES_CNN]

    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)
    return log_mel.astype(np.float32)


def cnn_batch(spectrograms: np.ndarray) -> np.ndarray:
    """Add the 'channel' dimension Keras expects: (n, mels, frames) -> (n, mels, frames, 1)."""
    spectrograms = np.asarray(spectrograms, dtype=np.float32)
    if spectrograms.ndim == 2:
        spectrograms = spectrograms[np.newaxis, ...]
    return spectrograms[..., np.newaxis]
