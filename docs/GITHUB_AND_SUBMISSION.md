# GitHub Upload, Screenshots and Submission Checklist

## 1. Run everything first (Windows)

```bash
python -m venv venv                  # private Python environment
venv\Scripts\activate                # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt      # install libraries (TensorFlow is large)
python download_dataset.py           # download RAVDESS (~200 MB, needs internet)
python train_model.py                # train and save models (CNN takes longest)
streamlit run app.py                 # open the app
```

Tip: run `python train_model.py --skip-cnn` first to check everything works quickly, then run it again without the flag. If `pip install tensorflow` fails, use Python 3.10, 3.11 or 3.12.

## 2. Upload to GitHub

1. On github.com click **New repository**, name it `CodeAlpha_SpeechEmotionRecognition`, make it Public, do NOT tick "Add a README", click **Create repository**.
2. Copy the repository URL it shows.
3. In the project folder:

```bash
git init
git add .
git commit -m "Complete Speech Emotion Recognition Project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CodeAlpha_SpeechEmotionRecognition.git
git push -u origin main
```

Replace the whole URL after `origin` with the one from step 2.

`.gitignore` keeps out `venv/`, caches, the dataset in `data/ravdess/`, cached features and checkpoints. The trained models (`models/`) and results (`results/`) are small and are uploaded so reviewers can open the app straight away. Keep your README results table and the files in `results/` consistent with the models you upload (same training run). Note the dataset license is non-commercial: link to it, do not re-upload it.

## 3. Screenshots

Save them in `screenshots/` with these names (the README uses some of them; add the rest as extra rows):

| File | What to capture |
|---|---|
| `01_home_dashboard.png` | Home page with metric cards |
| `02_audio_upload.png` | Upload page before predicting |
| `03_uploaded_audio_player.png` | Player, duration and sample-rate cards |
| `04_audio_waveform.png` | Waveform |
| `05_mel_spectrogram.png` | Audio Visualization, Mel tab |
| `06_mfcc_visualization.png` | Audio Visualization, MFCC tab |
| `07_emotion_prediction.png` | Result card with probabilities |
| `08_confusion_matrix.png` | Model Performance confusion matrix |
| `09_model_comparison.png` | Comparison table and chart |
| `10_model_performance_dashboard.png` | Whole Model Performance page |

Add one to the README with `![Description](screenshots/01_home_dashboard.png)`. Then `git add .`, `git commit -m "Add screenshots"`, `git push`.

## 4. Final submission checklist

- [ ] Dataset downloaded (1440 files) and `python train_model.py` ran without errors
- [ ] `streamlit run app.py` opens, and all six pages work
- [ ] Uploading a WAV gives a prediction; an empty or corrupted file shows a friendly error
- [ ] README results table filled from `results/model_comparison.csv`
- [ ] Name added in README and on the About page in `app.py`
- [ ] Screenshots added
- [ ] Repository public, named `CodeAlpha_SpeechEmotionRecognition`; no `venv/`, no dataset pushed
- [ ] Video recorded with your real numbers (`docs/VIDEO_SCRIPT.md`)
- [ ] LinkedIn post with video, GitHub link and CodeAlpha tag
- [ ] Submission form completed with the repository link
- [ ] You can explain: MFCC, speaker-independent split, why accuracy alone is not enough, macro-F1, overfitting, and the ethical limits
