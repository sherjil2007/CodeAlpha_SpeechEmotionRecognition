"""
preprocessing.py - turn the list of audio files into model-ready arrays.

For every file: load -> validate -> preprocess -> extract features.
Files that fail are skipped and reported (never silently ignored).
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from audio_processor import AudioValidationError, load_and_preprocess
from feature_extraction import extract_cnn_input, extract_feature_vector
from src.config import FEATURE_CACHE_PATH, PROCESSED_DIR


def build_feature_arrays(df: pd.DataFrame, progress_every: int = 100) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
    """
    Extract features for every row of df (needs a 'path' column).

    Returns (clean_df, X_vectors, X_spectrograms, problems) where clean_df only
    contains files that were processed successfully, in the same order as the arrays.
    """
    kept_rows, vectors, spectrograms, problems = [], [], [], []
    total = len(df)

    for number, (index, row) in enumerate(df.iterrows(), start=1):
        try:
            _, waveform = load_and_preprocess(Path(row["path"]))
            vectors.append(extract_feature_vector(waveform))
            spectrograms.append(extract_cnn_input(waveform))
            kept_rows.append(index)
        except (AudioValidationError, ValueError) as error:
            problems.append(f"{Path(row['path']).name}: {error}")
        except Exception as error:  # corrupted file or unexpected decoder problem
            problems.append(f"{Path(row['path']).name}: unexpected error {type(error).__name__}: {error}")

        if number % progress_every == 0 or number == total:
            print(f"  processed {number}/{total} files", flush=True)

    if not vectors:
        raise RuntimeError("No audio file could be processed. Check the dataset and your librosa installation.")

    clean_df = df.loc[kept_rows].reset_index(drop=True)
    return clean_df, np.vstack(vectors), np.stack(spectrograms), problems


def encode_labels(labels: pd.Series) -> Tuple[LabelEncoder, np.ndarray]:
    """Turn emotion names into numbers (angry -> 0, calm -> 1, ...)."""
    encoder = LabelEncoder()
    return encoder, encoder.fit_transform(labels)


def save_feature_cache(df: pd.DataFrame, vectors: np.ndarray, spectrograms: np.ndarray) -> None:
    """Save extracted features so you can retrain without re-reading every audio file."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FEATURE_CACHE_PATH,
        vectors=vectors,
        spectrograms=spectrograms,
        paths=df["path"].to_numpy(dtype=str),
    )


def load_feature_cache(df: pd.DataFrame):
    """
    Load cached features if they belong to exactly the same list of files.
    Returns (vectors, spectrograms) or None when the cache is missing/outdated.
    """
    if not FEATURE_CACHE_PATH.exists():
        return None
    try:
        cache = np.load(FEATURE_CACHE_PATH, allow_pickle=False)
        if list(cache["paths"]) != df["path"].astype(str).tolist():
            return None
        return cache["vectors"], cache["spectrograms"]
    except Exception:
        return None


def check_feature_matrix(vectors: np.ndarray) -> Dict:
    """Quick quality report of the feature matrix (missing / infinite values)."""
    return {
        "shape": list(vectors.shape),
        "nan_values": int(np.isnan(vectors).sum()),
        "infinite_values": int(np.isinf(vectors).sum()),
    }
