# Beginner Guide

## Part A - Concepts, explained with this project

**Machine Learning**: a computer learns patterns from examples instead of hand-written rules. Here it learns from recordings labelled with an emotion.

**Deep Learning**: Machine Learning with many-layered neural networks. Our CNN is the deep-learning model.

**Speech Emotion Recognition (SER)**: predicting the emotion in a voice recording from how it sounds (pitch movement, loudness, voice quality), not from the words.

**Audio signal processing**: turning raw sound into useful numbers. Librosa does this.

**Sample rate**: how many audio measurements are stored per second. We convert every file to 22,050 per second so all files are comparable.

**Waveform**: the sound drawn as amplitude over time. Loud parts have tall swings.

**Frequency**: how fast the air vibrates, i.e. how high or low a sound is. A high-pitched, excited voice has more high-frequency energy.

**Spectrogram**: a picture of frequencies over time (x = time, y = frequency, colour = loudness).

**Mel spectrogram**: a spectrogram whose frequency axis follows human hearing, which separates low pitches finely and high pitches coarsely. This is the CNN's input "image".

**MFCC**: a compact summary of the spectrum's shape, built from the Mel spectrogram. It captures voice timbre, which shifts with emotion. We use 40 coefficients.

**Feature extraction**: converting audio into numbers a model can use (MFCC, chroma, Mel, spectral contrast, zero-crossing rate, RMS energy).

**Statistical summary (mean and std)**: a clip has many time frames, but Random Forest and SVM need a fixed-size input. Taking the mean and standard deviation of each feature over time gives 378 numbers per clip.

**Feature scaling**: putting numbers on a similar range so large values do not dominate. SVMs need it; we use StandardScaler inside the model (fitted on training data only).

**Classification**: choosing one category (an emotion) for each recording.

**Training data**: recordings from 16 actors the model learns from.

**Validation data**: 4 other actors used while developing - choosing the best model and stopping CNN training early.

**Testing data**: 4 more actors, used once at the end for honest final scores. Splitting by *actor* (speaker-independent) matters: if the same person were in both train and test, the model could just recognise the voice and look better than it is. That would be data leakage.

**Random Forest**: hundreds of decision trees that vote.

**Support Vector Machine (SVM)**: finds the boundary that separates emotion classes with the widest margin; the RBF kernel allows curved boundaries.

**Convolutional Neural Network (CNN)**: a network that slides small filters over an image to find patterns. On a spectrogram, filters find shapes such as pitch rises or energy bursts.

**Activation function (ReLU)**: lets the network learn non-linear patterns by keeping positive values and zeroing negatives.

**Pooling layer**: shrinks the image by keeping the strongest value in each small window, making the network faster and less sensitive to small shifts.

**Dropout**: randomly switches off neurons during training so the network cannot rely on any single one; reduces overfitting.

**Softmax**: the last layer; turns 8 raw scores into 8 probabilities that add up to 100 %.

**Overfitting**: memorising the training data and failing on new speakers. Warning sign: training accuracy keeps rising while validation accuracy stalls. Countermeasures here: dropout, early stopping, batch normalisation, speaker-independent validation.

**Class imbalance**: neutral has 96 recordings, other emotions 192. We use balanced class weights and macro averages so neutral is not ignored.

**Accuracy**: share of recordings predicted correctly. Can hide weak emotions.

**Precision (macro)**: when the model says "angry", how often it is right - averaged over all emotions.

**Recall (macro)**: of all truly angry recordings, how many the model finds - averaged over emotions.

**F1-score (macro)**: one number that balances precision and recall, averaged over emotions. We select the best model by validation macro-F1.

**Confusion matrix**: a table of actual vs predicted emotions. It shows which emotions get mixed up (commonly calm vs neutral, or happy vs surprised).

**Model prediction probability**: the model's confidence for each emotion. It is an estimate from patterns in the training data, not a measured fact about the speaker's feelings.

## Part B - File by file

| File | What it does |
|---|---|
| `src/config.py` | Every path and setting: sample rate 22,050 Hz, clip length 3 s, feature sizes, seed 42, RAVDESS label map |
| `audio_processor.py` | `load_audio` (decode, mono, resample, validate: empty / corrupt / too short / too long / silent) and `preprocess_audio` (trim, normalise, fix length). Used by training AND the app |
| `feature_extraction.py` | Computes the six features, the 378-number vector for RF/SVM and the 64 x 130 log-Mel input for the CNN |
| `src/dataset_loader.py` | Finds RAVDESS files, decodes labels from names, keeps speech only, builds the speaker-independent split and checks for leakage |
| `src/preprocessing.py` | Runs the audio and feature pipeline over all files, skips and reports bad files, encodes labels, caches features |
| `src/model_training.py` | Builds and trains Random Forest, SVM, CNN; `get_probabilities` gives a common output for all |
| `src/evaluation.py` | Macro metrics, confusion matrix, classification report |
| `src/visualization.py` | All charts (distribution, curves, confusion matrix, waveform, Mel, MFCC, probabilities) |
| `train_model.py` | The main script: data -> features -> train -> validate -> select -> test -> save -> verify |
| `predict.py` | Loads saved models and predicts from a file or waveform; clear errors if files are missing |
| `app.py` | The six-page Streamlit app; loads saved files only |
| `download_dataset.py` | Downloads and unzips RAVDESS |

**Why identical preprocessing matters:** if training trimmed silence but the app did not, the model would see a different kind of input and predictions would degrade. Both import the same two functions.

**How the best model is chosen:** highest macro-F1 on validation speakers. Test speakers are never used for choosing. The CNN is not assumed to win; with ~1,000 training clips, a Random Forest or SVM can do as well.

## Part C - Ethics and limitations

- The model recognises acoustic patterns tied to dataset labels. It cannot know someone's true feelings.
- Predictions can be wrong; actors' performed emotions differ from real ones.
- Accents, voices, speaking styles, microphones and background noise all change the result.
- Performance may differ across genders, ages, languages and cultures; RAVDESS has 24 actors with a North American accent.
- Do not use it for high-stakes decisions about people (hiring, policing, insurance, grading, health).
- Voice is personal data: get consent and protect privacy. This app processes uploads in memory and does not store them.
- This is an educational demonstration, not a scientifically definitive emotion detector.
