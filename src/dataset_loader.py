"""
dataset_loader.py - find the RAVDESS audio files and read their labels.

RAVDESS file names hold 7 numbers separated by dashes, for example
    03-01-06-01-02-01-12.wav
     |  |  |  |  |  |  |
     |  |  |  |  |  |  +-- actor number (01-24; odd = male, even = female)
     |  |  |  |  |  +----- repetition (01 or 02)
     |  |  |  |  +-------- statement ("Kids are talking..." / "Dogs are sitting...")
     |  |  |  +----------- emotional intensity (01 normal, 02 strong)
     |  |  +-------------- EMOTION (01 neutral, 02 calm, 03 happy, 04 sad,
     |  |                          05 angry, 06 fearful, 07 disgust, 08 surprised)
     |  +----------------- vocal channel (01 speech, 02 song)
     +-------------------- modality (03 = audio only)

Only SPEECH files (vocal channel 01) of the audio-only modality (03) are used.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ACTORS_PER_GENDER,
    RANDOM_STATE,
    RAVDESS_DIR,
    RAVDESS_EMOTIONS,
    RAVDESS_INTENSITY,
)


def parse_ravdess_filename(path: Path) -> Dict:
    """
    Read the labels hidden in a RAVDESS file name.
    Raises ValueError if the name does not follow the RAVDESS pattern.
    """
    parts = Path(path).stem.split("-")
    if len(parts) != 7 or not all(part.isdigit() for part in parts):
        raise ValueError(f"'{Path(path).name}' is not a valid RAVDESS file name.")

    modality, channel, emotion, intensity, statement, repetition, actor = parts
    if emotion not in RAVDESS_EMOTIONS:
        raise ValueError(f"Unknown emotion code '{emotion}' in '{Path(path).name}'.")

    actor_number = int(actor)
    return {
        "path": str(path),
        "modality": modality,
        "vocal_channel": channel,
        "emotion": RAVDESS_EMOTIONS[emotion],
        "intensity": RAVDESS_INTENSITY.get(intensity, intensity),
        "statement": statement,
        "repetition": repetition,
        "actor": actor_number,
        "gender": "male" if actor_number % 2 == 1 else "female",
    }


def scan_ravdess(data_dir: Path = RAVDESS_DIR) -> Tuple[pd.DataFrame, List[str]]:
    """
    Search data_dir (and all sub-folders) for RAVDESS speech WAV files.

    Returns (DataFrame, list_of_warnings). Files that are not RAVDESS speech
    recordings are skipped and mentioned in the warnings; nothing is invented.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}\n"
            "Download RAVDESS first:  python download_dataset.py   (see data/README.md)"
        )

    records, warnings = [], []
    for wav_path in sorted(data_dir.rglob("*.wav")):
        try:
            record = parse_ravdess_filename(wav_path)
        except ValueError as error:
            warnings.append(str(error))
            continue
        if record["modality"] != "03" or record["vocal_channel"] != "01":
            continue   # song files or video-only files are not part of this project
        records.append(record)

    if not records:
        raise FileNotFoundError(
            f"No RAVDESS speech .wav files were found under {data_dir}.\n"
            "Expected files like Actor_01/03-01-01-01-01-01-01.wav (see data/README.md)."
        )

    df = pd.DataFrame(records).drop(columns=["modality", "vocal_channel"])
    return df.reset_index(drop=True), warnings


def split_actors(df: pd.DataFrame, seed: int = RANDOM_STATE) -> Dict[str, List[int]]:
    """
    Choose which ACTORS go into train / validation / test.

    Whole speakers are kept together, so the model is always tested on voices it
    never heard in training (speaker-independent). The split is gender-balanced
    when enough actors of each gender exist.
    """
    rng = np.random.default_rng(seed)
    assignment = {"train": [], "val": [], "test": []}
    needed = sum(ACTORS_PER_GENDER.values())

    for gender in ("male", "female"):
        actors = sorted(df.loc[df["gender"] == gender, "actor"].unique().tolist())
        rng.shuffle(actors)
        if len(actors) >= needed:
            n_val, n_test = ACTORS_PER_GENDER["val"], ACTORS_PER_GENDER["test"]
        else:
            # Fewer actors than the full dataset: keep proportions (at least 1 val and 1 test if possible)
            n_val = 1 if len(actors) >= 3 else 0
            n_test = 1 if len(actors) >= 2 else 0
        assignment["val"] += actors[:n_val]
        assignment["test"] += actors[n_val:n_val + n_test]
        assignment["train"] += actors[n_val + n_test:]

    if not assignment["train"] or not assignment["test"]:
        raise ValueError("Not enough different actors to create a speaker-independent split.")
    return {key: sorted(int(a) for a in value) for key, value in assignment.items()}


def add_split_column(df: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Return a copy of df with a 'split' column ('train' / 'val' / 'test')."""
    actors = split_actors(df, seed)
    lookup = {actor: split for split, members in actors.items() for actor in members}
    df = df.copy()
    df["split"] = df["actor"].map(lookup)
    return df


def assert_no_speaker_leakage(df: pd.DataFrame) -> None:
    """Safety check: no actor may appear in more than one split."""
    per_actor = df.groupby("actor")["split"].nunique()
    leaking = per_actor[per_actor > 1]
    if len(leaking):
        raise AssertionError(f"Speaker leakage: actors {leaking.index.tolist()} appear in several splits.")
