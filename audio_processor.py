"""
audio_processor.py - load, validate and clean ONE audio recording.

This is the single entry point for audio, used by BOTH training and the
web app. Using the same code in both places guarantees that the model sees
new recordings processed exactly like its training recordings.

Steps:
  load_audio()        read file -> mono -> resample to 22 050 Hz -> validate
  preprocess_audio()  trim silence -> peak-normalise -> fixed 3 s length
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import librosa
import numpy as np

from src.config import (
    CLIP_SAMPLES,
    MAX_DURATION_SECONDS,
    MIN_DURATION_SECONDS,
    MIN_SPEECH_SECONDS,
    SAMPLE_RATE,
    TRIM_TOP_DB,
)

AudioSource = Union[str, Path, bytes, io.BytesIO]


class AudioValidationError(ValueError):
    """Raised with a friendly message when a recording cannot be used."""


@dataclass
class LoadedAudio:
    """A decoded recording (mono, resampled, but NOT yet trimmed)."""

    samples: np.ndarray            # float32 waveform at SAMPLE_RATE
    sample_rate: int               # always SAMPLE_RATE after loading
    original_sample_rate: Optional[int]   # sample rate stored in the file (if readable)
    duration: float                # seconds


def _original_sample_rate(source) -> Optional[int]:
    """Read the sample rate stored in the file header (None if it cannot be read)."""
    try:
        import soundfile as sf

        if isinstance(source, io.BytesIO):
            source.seek(0)
        rate = sf.info(source).samplerate
        if isinstance(source, io.BytesIO):
            source.seek(0)
        return int(rate)
    except Exception:
        if isinstance(source, io.BytesIO):
            source.seek(0)
        return None


def mp3_supported() -> bool:
    """True if this computer's SoundFile/libsndfile can decode MP3 (needs libsndfile 1.1 or newer)."""
    try:
        import soundfile as sf

        return "MP3" in sf.available_formats()
    except Exception:
        return False


def load_audio(source: AudioSource) -> LoadedAudio:
    """
    Decode a recording, convert it to mono at SAMPLE_RATE and validate it.

    source: a file path, or the raw bytes of an uploaded file.
    Raises AudioValidationError with a clear message if the audio is unusable.
    """
    if isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise AudioValidationError("The file is empty (0 bytes).")
        source = io.BytesIO(bytes(source))
    elif isinstance(source, (str, Path)) and not Path(source).exists():
        raise AudioValidationError(f"Audio file not found: {source}")

    original_rate = _original_sample_rate(source)

    try:
        # duration cap: never decode more than we are willing to accept (+1 s to detect "too long")
        samples, rate = librosa.load(source, sr=SAMPLE_RATE, mono=True, duration=MAX_DURATION_SECONDS + 1)
    except Exception as error:
        raise AudioValidationError(
            "The audio could not be decoded. The file may be corrupted or in an unsupported "
            f"format. (Details: {type(error).__name__})"
        ) from error

    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        raise AudioValidationError("The recording contains no audio samples.")
    if not np.all(np.isfinite(samples)):
        raise AudioValidationError("The recording contains invalid (NaN/infinite) values.")

    duration = samples.size / rate
    if duration < MIN_DURATION_SECONDS:
        raise AudioValidationError(
            f"The recording is too short ({duration:.2f} s). Please use at least {MIN_DURATION_SECONDS:g} s."
        )
    if duration > MAX_DURATION_SECONDS:
        raise AudioValidationError(
            f"The recording is too long. Please use a clip of at most {MAX_DURATION_SECONDS:g} seconds."
        )
    if float(np.max(np.abs(samples))) < 1e-4:
        raise AudioValidationError("The recording is silent (no audible sound was found).")

    return LoadedAudio(samples=samples, sample_rate=int(rate), original_sample_rate=original_rate, duration=duration)


def fix_length(samples: np.ndarray, target_length: int = CLIP_SAMPLES) -> np.ndarray:
    """Cut long clips and zero-pad short clips so every clip has the same length."""
    if samples.size >= target_length:
        return samples[:target_length]
    return np.pad(samples, (0, target_length - samples.size))


def preprocess_audio(samples: np.ndarray) -> np.ndarray:
    """
    Clean a loaded waveform so every recording is comparable:
      1. trim silence at the start and end
      2. peak-normalise (loudest point = 1.0), so recording volume does not matter
      3. pad / cut to exactly CLIP_SECONDS
    """
    trimmed, _ = librosa.effects.trim(samples, top_db=TRIM_TOP_DB)
    if trimmed.size < MIN_SPEECH_SECONDS * SAMPLE_RATE:
        raise AudioValidationError("Not enough speech was found in the recording (it is almost silent).")

    peak = float(np.max(np.abs(trimmed)))
    normalised = trimmed / peak if peak > 0 else trimmed
    return fix_length(normalised.astype(np.float32))


def load_and_preprocess(source: AudioSource):
    """Convenience: returns (LoadedAudio, preprocessed 3-second waveform)."""
    loaded = load_audio(source)
    return loaded, preprocess_audio(loaded.samples)
