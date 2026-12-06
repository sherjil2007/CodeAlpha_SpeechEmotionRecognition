"""
config.py - one place for every path and setting.

Training and prediction both import these values, so they can never
disagree about the sample rate, clip length or feature sizes.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAVDESS_DIR = DATA_DIR / "ravdess"
PROCESSED_DIR = DATA_DIR / "processed"      # cached features (not uploaded to GitHub)
FEATURE_CACHE_PATH = PROCESSED_DIR / "features.npz"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

MODEL_FILES = {
    "Random Forest": MODELS_DIR / "random_forest_model.pkl",
    "SVM": MODELS_DIR / "svm_model.pkl",
    "CNN": MODELS_DIR / "emotion_recognition_cnn.keras",
}
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
MODEL_INFO_PATH = MODELS_DIR / "model_info.json"

COMPARISON_CSV = RESULTS_DIR / "model_comparison.csv"
REPORT_TXT = RESULTS_DIR / "classification_report.txt"
CONFUSION_JSON = RESULTS_DIR / "confusion_matrices.json"
HISTORY_JSON = RESULTS_DIR / "cnn_history.json"
DATASET_SUMMARY_JSON = RESULTS_DIR / "dataset_summary.json"

# ------------------------------------------------------- audio settings
SAMPLE_RATE = 22050            # every file is resampled to this rate (Hz)
CLIP_SECONDS = 3.0             # every clip is padded / cut to exactly this length
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
TRIM_TOP_DB = 30               # silence threshold (dB below peak) used when trimming
MIN_DURATION_SECONDS = 0.5     # shorter recordings are rejected
MAX_DURATION_SECONDS = 20.0    # longer recordings are rejected (the app analyses 3 s)
MIN_SPEECH_SECONDS = 0.3       # recordings with less sound than this are "silent"
MAX_UPLOAD_MB = 10             # also set in .streamlit/config.toml

# --------------------------------------------------- feature settings
N_MFCC = 40
N_MELS_STATS = 128             # Mel bands used for the statistical feature vector
N_FFT = 2048
HOP_LENGTH = 512
N_MELS_CNN = 64                # height of the CNN spectrogram image
N_FRAMES_CNN = 1 + CLIP_SAMPLES // HOP_LENGTH   # width of the CNN spectrogram image (130)
CNN_INPUT_SHAPE = (N_MELS_CNN, N_FRAMES_CNN, 1)

# ----------------------------------------------------------- ML settings
RANDOM_STATE = 42
CNN_EPOCHS = 60
CNN_BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 12

# Speaker-independent split: number of ACTORS per gender in each part.
# RAVDESS has 24 actors (12 male, 12 female) -> 16 train / 4 validation / 4 test.
ACTORS_PER_GENDER = {"train": 8, "val": 2, "test": 2}

# --------------------------------------------------- RAVDESS label map
# Filename: 03-01-06-01-02-01-12.wav  -> the THIRD number is the emotion.
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
RAVDESS_INTENSITY = {"01": "normal", "02": "strong"}
RAVDESS_ZENODO_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"

# Colours used for emotions in charts and result cards
EMOTION_COLORS = {
    "neutral": "#6b7b8c", "calm": "#4aa3a2", "happy": "#e8a33d", "sad": "#4a6fa5",
    "angry": "#c8453b", "fearful": "#8e6bbf", "disgust": "#6f9a3d", "surprised": "#d96fa0",
}
