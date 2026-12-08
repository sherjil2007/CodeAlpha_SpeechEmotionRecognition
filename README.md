# AI Speech Emotion Recognition System

Predicts the emotion expressed in a speech recording using audio features, classical Machine Learning (Random Forest, SVM) and a Convolutional Neural Network, with an interactive Streamlit app.

> **Educational demonstration**, not a scientifically definitive emotion detector. See [Ethical considerations](#ethical-considerations).

## Internship information

| | |
|---|---|
| Internship | CodeAlpha Machine Learning Internship |
| Task | Task 2 - Emotion Recognition from Speech |
| Domain | Machine Learning / Deep Learning / Audio Processing |
| Language | Python 3 (3.10 - 3.12 recommended for TensorFlow) |

## Objective

Build a model that listens to a short speech clip and predicts the emotion, compare three approaches fairly, and serve the best one in a web app.

## Features

- Labels read automatically from RAVDESS file names; corrupted or invalid files are skipped and reported
- **Speaker-independent split**: whole actors go to train (16), validation (4) or test (4), so the model is tested on voices it never heard
- One shared audio pipeline for training and the app (mono, 22.05 kHz, trim silence, peak-normalise, fixed 3 s)
- Features: MFCC, chroma, Mel spectrogram, spectral contrast, zero-crossing rate, RMS energy
- Three models: Random Forest, SVM, CNN. The best is chosen on **validation** macro-F1; test speakers are only used for the final report
- Macro precision / recall / F1, confusion matrices, classification report, training curves
- Six-page Streamlit app with upload validation, audio player, waveform, Mel spectrogram, MFCC and probabilities
- Training verifies that each saved model can predict from a real audio file

## Technologies

| Library | Purpose |
|---|---|
| Librosa | load audio, resample, MFCC / Mel / chroma / contrast features |
| SoundFile | audio decoding backend, reads file headers |
| NumPy, Pandas | arrays and tables |
| Scikit-learn | Random Forest, SVM, scaling, metrics |
| TensorFlow / Keras | CNN |
| Matplotlib, Seaborn | charts |
| Streamlit | web app |
| Joblib | saving Random Forest, SVM and label encoder |

## Dataset

**RAVDESS** (Livingstone & Russo, 2018), speech part: 1,440 recordings, 24 actors (12 male, 12 female), 8 emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised), two sentences. Source: https://zenodo.org/records/1188976. License CC BY-NC-SA 4.0 (non-commercial). The file name encodes the label - details in [`data/README.md`](data/README.md).

**Download:**

```bash
python download_dataset.py
```

or download `Audio_Speech_Actors_01-24.zip` from Zenodo and unzip it into `data/ravdess/`. The dataset is not stored in this repository.

## Project structure

```
CodeAlpha_SpeechEmotionRecognition/
├── app.py                 Streamlit app
├── train_model.py         prepare data, train, compare, save
├── predict.py             load saved model and predict
├── audio_processor.py     load + validate + preprocess audio
├── feature_extraction.py  features for ML and CNN
├── download_dataset.py    download RAVDESS from Zenodo
├── requirements.txt
├── data/README.md         dataset instructions (data/ravdess/ holds the audio)
├── models/                saved models (created by training)
├── src/                   config, dataset_loader, preprocessing, model_training, evaluation, visualization
├── notebooks/exploratory_audio_analysis.ipynb
├── results/               model_comparison.csv, classification_report.txt, plots/ (created by training)
├── docs/                  beginner guide, video script, GitHub guide
└── screenshots/
```

## Installation (Windows)

```bash
python -m venv venv
venv\Scripts\activate            # CMD
.\venv\Scripts\Activate.ps1      # PowerShell
pip install -r requirements.txt
```

If PowerShell blocks the activation script: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

**MP3:** `soundfile` wheels for Windows include libsndfile 1.1+, which can decode MP3. The app shows the MP3 option only when decoding is supported. If it is not, upload WAV or convert with ffmpeg (`ffmpeg -i in.mp3 out.wav`).

## Train the models

```bash
python download_dataset.py     # get the data (once)
python train_model.py          # extract features, train, evaluate, save
```

Useful options: `--skip-cnn` (fast, Random Forest + SVM only), `--use-cache` (reuse extracted features), `--epochs 30`. Feature extraction takes a few minutes; the CNN is slower, especially on a CPU. If TensorFlow is not installed the script trains the two classical models and says so.

## Launch the app

```bash
streamlit run app.py
```

## Use the app

1. **Audio Upload**: choose a model, upload a WAV (max 10 MB, max 20 s), check the player and waveform, click **PREDICT EMOTION**
2. **Emotion Prediction**: predicted emotion and estimated probabilities
3. **Audio Visualization**: waveform, Mel spectrogram, MFCC, feature information
4. **Model Performance**: comparison table, confusion matrix, report, CNN curves

Invalid input (empty, corrupted, too short, too long, silent, too large) shows a friendly message instead of crashing.

## How prediction works

Audio -> mono 22.05 kHz -> trim silence -> normalise -> 3 s -> features -> model -> probabilities -> highest one is shown. Training and the app call the same functions, so preprocessing is identical.

**MFCC**: Mel-Frequency Cepstral Coefficients summarise the shape of the sound spectrum on a scale that mimics human hearing. They describe voice timbre compactly, which changes with emotion (for example tense, loud anger vs soft sadness).

## Model architectures

- **Random Forest**: 400 trees on a 378-number feature vector (mean + std of the six features), balanced class weights
- **SVM**: StandardScaler -> RBF SVM (C=10, balanced), probabilities via calibration
- **CNN**: input 64 x 130 log-Mel spectrogram -> 3 x [Conv2D 3x3 -> BatchNorm -> ReLU -> MaxPool -> Dropout 0.25] with 32/64/128 filters -> GlobalAveragePooling -> Dense 128 ReLU -> Dropout 0.5 -> Dense Softmax. Adam, sparse categorical cross-entropy, early stopping on validation loss

## Evaluation results

Results are produced by **your** training run and are not hard-coded here. After `python train_model.py` see `results/model_comparison.csv`, `results/classification_report.txt`, `results/plots/` and the Model Performance page. Paste your table here:

| Model | Val macro-F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---|---|---|---|---|
| *(fill in from results/model_comparison.csv)* | | | | | |

With only four test speakers the numbers are rough, and the CNN is not assumed to be best.

## Screenshots

| Home | Upload |
|---|---|
| ![Home](screenshots/01_home_dashboard.png) | ![Upload](screenshots/02_audio_upload.png) |

| Prediction | Spectrogram |
|---|---|
| ![Prediction](screenshots/07_emotion_prediction.png) | ![Mel](screenshots/05_mel_spectrogram.png) |

| Confusion matrix | Model comparison |
|---|---|
| ![CM](screenshots/08_confusion_matrix.png) | ![Compare](screenshots/09_model_comparison.png) |

## Limitations

- Actors performed the emotions in a studio; real speech is subtler
- 24 speakers, one accent, one language, two sentences
- Noise and microphone quality affect predictions
- Performance may differ across genders, ages, languages and cultures
- Few test speakers; no hyperparameter search or augmentation

## Ethical considerations

The model recognises acoustic patterns associated with dataset labels; it cannot know anyone's true feelings and can be wrong. It must not be used for high-stakes decisions about people (hiring, policing, insurance, education, health). Voice recordings are personal data: get consent and protect privacy. Uploaded audio in this app is processed in memory and not saved.

## Future improvements

More datasets (TESS, EMO-DB, CREMA-D), data augmentation, pre-trained audio models (wav2vec 2.0), leave-speakers-out cross-validation, fairness checks per group, real-time microphone input.

## Author

*Syed Sherjil shah * - CodeAlpha Machine Learning Intern
