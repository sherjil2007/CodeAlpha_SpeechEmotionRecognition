"""
app.py - AI Speech Emotion Recognition System (Streamlit web app).

Start it with:   streamlit run app.py

The app only LOADS models created by train_model.py; it never trains.
Audio is processed with the same code used in training (audio_processor.py
and feature_extraction.py).
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from audio_processor import AudioValidationError, load_and_preprocess, mp3_supported
from feature_extraction import FEATURE_GROUPS, FEATURE_VECTOR_SIZE, compute_feature_matrices
from predict import ModelNotFoundError, available_models, load_classifier, load_model_info, predict_waveform
from src import visualization as viz
from src.config import (
    CLIP_SECONDS,
    COMPARISON_CSV,
    CONFUSION_JSON,
    DATASET_SUMMARY_JSON,
    EMOTION_COLORS,
    HISTORY_JSON,
    MAX_DURATION_SECONDS,
    MAX_UPLOAD_MB,
    PLOTS_DIR,
    REPORT_TXT,
    SAMPLE_RATE,
)

APP_TITLE = "AI Speech Emotion Recognition System"
PAGES = ["Home Dashboard", "Audio Upload", "Emotion Prediction", "Audio Visualization",
         "Model Performance", "About Project"]

st.set_page_config(page_title=APP_TITLE, page_icon="🎙️", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1200px;}
      .hero {background: linear-gradient(120deg, #1b2a41 0%, #324a5f 100%); color: #ffffff;
             padding: 1.6rem 1.8rem; border-radius: 12px; margin-bottom: 1.2rem;}
      .hero h1 {color: #ffffff; font-size: 1.9rem; margin: 0 0 .35rem 0; padding: 0;}
      .hero p {color: #d6e0ea; margin: 0;}
      .card {background: #f5f3ee; border: 1px solid #e3dfd5; border-radius: 10px; padding: .9rem 1.1rem; height: 100%;}
      .card .label {color: #5b5a55; font-size: .82rem; margin-bottom: .15rem;}
      .card .value {color: #1b2a41; font-size: 1.5rem; font-weight: 700; line-height: 1.25;}
      .card .note {color: #77756e; font-size: .78rem; margin-top: .15rem;}
      .chip {display: inline-block; padding: .2rem .7rem; margin: .15rem .2rem .15rem 0; border-radius: 999px;
             color: #ffffff; font-size: .85rem; font-weight: 600;}
      .result {border-radius: 12px; padding: 1.3rem 1.5rem; margin: .5rem 0 1rem 0; background: #f5f3ee; color: #1b2a41;}
      .result .small {color: #5b5a55; font-size: .85rem;}
      .result h1 {margin: .1rem 0 .2rem 0; font-size: 2.4rem; padding: 0; letter-spacing: .04em;}
      .app-footer {text-align: center; color: #77756e; font-size: .82rem; margin-top: 2.2rem;
                   padding-top: .8rem; border-top: 1px solid #e3dfd5;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------ loaders
@st.cache_data(show_spinner=False)
def get_info():
    """models/model_info.json (None if the models were not trained yet)."""
    try:
        return load_model_info()
    except ModelNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_json(path_text: str):
    """Read a JSON results file (None if missing)."""
    try:
        with open(path_text, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def get_comparison():
    try:
        return pd.read_csv(COMPARISON_CSV)
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner="Loading model ...")
def get_classifier(model_key: str):
    return load_classifier(model_key)


# ---------------------------------------------------------- UI helpers
def show_figure(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def card(label: str, value: str, note: str = ""):
    note_html = f'<div class="note">{note}</div>' if note else ""
    st.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>{note_html}</div>',
                unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def emotion_chips(emotions):
    html = "".join(f'<span class="chip" style="background:{EMOTION_COLORS.get(e, "#2b4c7e")}">{e.title()}</span>'
                   for e in emotions)
    st.markdown(html, unsafe_allow_html=True)


def needs_training():
    st.error("The trained models were not found.")
    st.markdown("Download the dataset and train the models first, then reload this page:")
    st.code("python download_dataset.py\npython train_model.py", language="bash")


def footer():
    st.markdown('<div class="app-footer">Developed for educational purposes as part of the CodeAlpha Machine '
                "Learning Internship. An educational demonstration, not a scientifically definitive emotion detector."
                "</div>", unsafe_allow_html=True)


def selected_row(table: pd.DataFrame, name: str):
    return table[table["Model"] == name].iloc[0]


# --------------------------------------------------------------- pages
def page_home():
    hero(APP_TITLE, "Recognise the emotion expressed in speech with Machine Learning and Deep Learning.")
    info, table = get_info(), get_comparison()
    summary = get_json(str(DATASET_SUMMARY_JSON))
    if info is None or table is None or summary is None:
        needs_training()
        return
    best = selected_row(table, info["selected_model"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Recordings used", f"{summary['recordings_used']:,}", f"{summary['actors']} actors")
    with c2:
        card("Emotions", str(len(info["classes"])), "classes the model can predict")
    with c3:
        card("Selected model", info["selected_model"], "best on validation speakers")
    with c4:
        card("Test accuracy", f"{best['Test Accuracy']:.1%}", "on unseen speakers")

    st.write("")
    st.subheader("Key evaluation metrics (test speakers, macro-averaged)")
    m1, m2, m3 = st.columns(3)
    with m1:
        card("Precision", f"{best['Test Macro Precision']:.1%}")
    with m2:
        card("Recall", f"{best['Test Macro Recall']:.1%}")
    with m3:
        card("F1-Score", f"{best['Test Macro F1']:.1%}")
    st.caption("Only a few speakers form the test set, so treat these numbers as rough estimates.")

    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Project objective")
        st.write("Build a model that listens to a short speech recording and predicts which emotion the speaker "
                 "was acting, using acoustic features such as pitch patterns, energy and voice timbre.")
        st.subheader("Supported emotions")
        emotion_chips(info["classes"])
        st.subheader("Dataset")
        st.write(f"**RAVDESS** speech recordings (professional actors reading two sentences in different emotions). "
                 f"Source: {summary['source']}")
    with right:
        st.subheader("How speech emotion recognition works")
        st.markdown(
            "1. **Record** a short speech clip.\n"
            "2. **Clean** it: mono, 22.05 kHz, trim silence, normalise volume, fixed 3 seconds.\n"
            "3. **Extract features** such as MFCC, chroma, Mel spectrogram, spectral contrast, zero-crossing rate and energy.\n"
            "4. **Classify** with a trained model (Random Forest, SVM or CNN).\n"
            "5. **Show** the most likely emotion with model-estimated probabilities."
        )
        st.info("Go to **Audio Upload** in the sidebar to try your own recording.")


def page_upload():
    hero("Audio Upload", "Upload a short speech recording and predict its emotion.")
    info = get_info()
    if info is None:
        needs_training()
        return
    try:
        models = available_models()
    except ModelNotFoundError as error:
        st.error(str(error))
        return

    default_index = models.index(info["selected_model"]) if info["selected_model"] in models else 0
    model_key = st.selectbox("Model", models, index=default_index,
                             help="The selected model is the best one on validation speakers.")

    formats = ["wav"] + (["mp3"] if mp3_supported() else [])
    st.caption(f"Supported formats: {', '.join(f.upper() for f in formats)} | "
               f"maximum size {MAX_UPLOAD_MB} MB | maximum length {MAX_DURATION_SECONDS:g} s | "
               f"the model analyses the first {CLIP_SECONDS:g} s of speech.")
    if not mp3_supported():
        st.caption("MP3 is disabled because your SoundFile/libsndfile version cannot decode it (see README).")

    uploaded = st.file_uploader("Choose an audio file", type=formats)
    if uploaded is None:
        st.info("Upload a WAV file to begin.")
        return

    data = uploaded.getvalue()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller file.")
        return

    try:
        loaded, waveform = load_and_preprocess(data)
    except AudioValidationError as error:
        st.error(f"This recording cannot be used: {error}")
        return
    except Exception as error:  # never crash the app on a strange file
        st.error(f"Unexpected problem while reading the audio: {type(error).__name__}. Try another file.")
        return

    st.session_state["audio"] = {"name": uploaded.name, "loaded": loaded, "waveform": waveform}

    st.subheader(uploaded.name)
    st.audio(data)
    c1, c2, c3 = st.columns(3)
    with c1:
        card("Duration", f"{loaded.duration:.2f} s")
    with c2:
        original = f"{loaded.original_sample_rate:,} Hz" if loaded.original_sample_rate else "unknown"
        card("Original sample rate", original)
    with c3:
        card("Processing sample rate", f"{loaded.sample_rate:,} Hz", "audio is resampled to this")
    show_figure(viz.plot_waveform(loaded.samples, loaded.sample_rate, "Uploaded audio waveform"))

    if st.button("PREDICT EMOTION", type="primary"):
        try:
            with st.spinner("Analysing the recording ..."):
                result = predict_waveform(waveform, model_key, model=get_classifier(model_key))
            result["file"] = uploaded.name
            st.session_state["result"] = result
            st.success("Prediction ready. Open **Emotion Prediction** in the sidebar to see the result.")
        except (ModelNotFoundError, RuntimeError, ValueError) as error:
            st.error(f"The prediction could not be completed: {error}")


def page_prediction():
    hero("Emotion Prediction", "The model's estimate for the last uploaded recording.")
    result = st.session_state.get("result")
    if not result:
        st.info("No prediction yet. Go to **Audio Upload**, upload a file and click PREDICT EMOTION.")
        return

    emotion = result["emotion"]
    color = EMOTION_COLORS.get(emotion, "#2b4c7e")
    st.markdown(
        f'<div class="result" style="border-left: 10px solid {color};">'
        f'<div class="small">Predicted emotion - model: {result["model"]} - file: {result["file"]}</div>'
        f"<h1>{emotion.upper()}</h1>"
        f'<div class="small">This is the pattern the model matches best. It does not know how the speaker truly feels.</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Estimated probabilities")
        for name, value in sorted(result["probabilities"].items(), key=lambda item: -item[1]):
            st.write(f"**{name.title()}**: {value:.0%}")
            st.progress(min(max(value, 0.0), 1.0))
    with right:
        show_figure(viz.plot_probabilities(result["probabilities"]))
    st.caption("These percentages are model estimates based on acoustic patterns in the training data. They are not "
               "objectively measured emotional certainty, and probabilities from different models are not directly comparable.")


def page_visualization():
    hero("Audio Visualization", "See what the model sees: waveform, Mel spectrogram and MFCC.")
    audio = st.session_state.get("audio")
    if not audio:
        st.info("Upload a recording on the **Audio Upload** page first.")
        return

    loaded, waveform = audio["loaded"], audio["waveform"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("File", audio["name"])
    with c2:
        card("Duration", f"{loaded.duration:.2f} s")
    with c3:
        original = f"{loaded.original_sample_rate:,} Hz" if loaded.original_sample_rate else "unknown"
        card("Original sample rate", original)
    with c4:
        card("Processed length", f"{CLIP_SECONDS:g} s", f"{loaded.sample_rate:,} Hz")
    st.write("")

    try:
        matrices = compute_feature_matrices(waveform)
    except Exception as error:
        st.error(f"Features could not be computed: {error}")
        return

    tab_original, tab_clean, tab_mel, tab_mfcc, tab_features = st.tabs(
        ["Original waveform", "Processed waveform", "Mel spectrogram", "MFCC", "Feature information"])
    with tab_original:
        show_figure(viz.plot_waveform(loaded.samples, loaded.sample_rate, "Original audio (mono, resampled)"))
    with tab_clean:
        show_figure(viz.plot_waveform(waveform, loaded.sample_rate, "After trimming silence, normalising and fixing the length"))
    with tab_mel:
        show_figure(viz.plot_mel_spectrogram(matrices["mel"], loaded.sample_rate))
    with tab_mfcc:
        show_figure(viz.plot_mfcc(matrices["mfcc"], loaded.sample_rate))
    with tab_features:
        table = pd.DataFrame(
            [{"Feature": name.upper() if name in ("mfcc", "zcr", "rms") else name.title(),
              "Values per frame": size,
              "Frames": matrices[name].shape[1],
              "Values in vector (mean + std)": 2 * size} for name, size in FEATURE_GROUPS]
        )
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.write(f"Total feature-vector length for Random Forest / SVM: **{FEATURE_VECTOR_SIZE}** numbers. "
                 "The CNN uses a 64 x 130 log-Mel spectrogram instead.")


def page_performance():
    hero("Model Performance", "Real results measured on speakers the models never saw in training.")
    info, table = get_info(), get_comparison()
    confusion = get_json(str(CONFUSION_JSON))
    if info is None or table is None or confusion is None:
        needs_training()
        return

    st.success(f"Selected model: **{info['selected_model']}** - {info['selection_rule'].lower()}.")
    st.subheader("Model comparison")
    display = table.copy()
    display.insert(1, "Selected", ["yes" if m == info["selected_model"] else "" for m in display["Model"]])
    for column in display.columns[2:]:
        display[column] = display[column].round(3)
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption("Macro averages treat every emotion equally. The best model was chosen on validation speakers; "
               "the test speakers were used only for these final scores. Higher accuracy does not automatically "
               "mean a model is reliable.")

    with st.expander("What do these metrics mean?"):
        st.markdown(
            "- **Accuracy**: share of all recordings predicted correctly.\n"
            "- **Precision (macro)**: when the model says an emotion, how often it is right, averaged over emotions.\n"
            "- **Recall (macro)**: of all recordings of an emotion, how many the model finds, averaged over emotions.\n"
            "- **F1 (macro)**: balance of precision and recall, averaged over emotions.\n"
            "- **Confusion matrix**: shows which emotions get mixed up (rows = actual, columns = predicted).")

    show_figure(viz.plot_model_comparison(table))

    classes = confusion["classes"]
    st.subheader("Confusion matrix")
    names = list(confusion["matrices"].keys())
    chosen = st.selectbox("Model", names, index=names.index(info["selected_model"]) if info["selected_model"] in names else 0)
    left, right = st.columns([3, 2])
    with left:
        show_figure(viz.plot_confusion_matrix(confusion["matrices"][chosen], classes, f"{chosen} - test speakers"))
    with right:
        recall = pd.DataFrame({"emotion": classes, "recognised correctly": [confusion["per_class_recall"][chosen][c] for c in classes]})
        recall["recognised correctly"] = recall["recognised correctly"].round(2)
        st.write("Share of each emotion recognised correctly")
        st.dataframe(recall, use_container_width=True, hide_index=True)

    st.subheader("Classification report")
    if REPORT_TXT.exists():
        st.code(REPORT_TXT.read_text(encoding="utf-8"), language="text")

    st.subheader("Dataset balance")
    for filename in ("emotion_distribution.png", "split_distribution.png"):
        if (PLOTS_DIR / filename).exists():
            st.image(str(PLOTS_DIR / filename))
    st.caption("'Neutral' has fewer recordings than the other emotions, so macro averages and class weights are used.")

    st.subheader("CNN training history")
    history = get_json(str(HISTORY_JSON))
    if history:
        left, right = st.columns(2)
        with left:
            show_figure(viz.plot_training_accuracy(history))
        with right:
            show_figure(viz.plot_training_loss(history))
        st.caption("A large gap between training and validation curves is a sign of overfitting. Early stopping "
                   "keeps the weights from the best validation epoch.")
    else:
        st.info("The CNN was not trained in this run (TensorFlow missing or --skip-cnn used).")


def page_about():
    hero("About Project", "Objective, method, limitations and responsible use.")
    st.subheader("Project objective")
    st.write("Predict the emotion expressed in a speech recording using audio features and Machine Learning, "
             "and present the system in an interactive web app. CodeAlpha Machine Learning Internship - Task 2.")
    left, right = st.columns(2)
    with left:
        st.subheader("Dataset")
        st.write("RAVDESS (Livingstone & Russo, 2018): 1,440 speech recordings from 24 professional actors "
                 "(12 male, 12 female) in a North American accent, 8 emotions, 2 sentences. "
                 "License CC BY-NC-SA 4.0 (non-commercial). Source: https://zenodo.org/records/1188976")
        st.subheader("Algorithms")
        st.markdown("- Random Forest (statistical audio features)\n- Support Vector Machine with feature scaling\n"
                    "- Convolutional Neural Network on a log-Mel spectrogram")
        st.subheader("Audio processing")
        st.markdown("Mono conversion, resampling to 22.05 kHz, silence trimming, peak normalisation, fixed 3 s length. "
                    "Features: MFCC, chroma, Mel spectrogram, spectral contrast, zero-crossing rate, RMS energy.")
        st.subheader("Technologies")
        st.write("Python, NumPy, Pandas, Librosa, SoundFile, Scikit-learn, TensorFlow/Keras, Matplotlib, Seaborn, Streamlit, Joblib")
        st.subheader("Workflow")
        st.markdown("1. Read labels from RAVDESS file names\n2. Split by speaker into train / validation / test\n"
                    "3. Extract features\n4. Train three models\n5. Select by validation macro-F1\n"
                    "6. Evaluate on test speakers\n7. Save models and serve them in Streamlit")
    with right:
        st.subheader("Limitations")
        st.markdown("- Actors *performed* the emotions; real-life emotions are subtler\n"
                    "- Only 24 speakers, one accent, one language, two sentences\n"
                    "- Background noise and microphone quality can change predictions\n"
                    "- Accuracy may differ across genders, ages, languages and cultures\n"
                    "- Only a handful of test speakers, so scores are rough")
        st.subheader("Future improvements")
        st.markdown("- Train on more datasets (TESS, EMO-DB, CREMA-D) and real-world speech\n"
                    "- Data augmentation (noise, pitch, speed)\n- Pre-trained audio models (wav2vec 2.0)\n"
                    "- Leave-speakers-out cross-validation and per-group fairness checks\n- Real-time microphone input")
        st.subheader("Responsible use")
        st.warning("The model recognises acoustic patterns linked to dataset labels. It cannot know a person's true "
                   "feelings, can be wrong, and must not be used for high-stakes decisions such as hiring, "
                   "policing, insurance, grading or medical judgements. Handle voice recordings with proper privacy "
                   "and consent.")
    st.subheader("Developer")
    st.write("*Add your name here* - CodeAlpha Machine Learning Intern")


def main():
    st.sidebar.markdown("## 🎙️ Speech Emotion AI")
    st.sidebar.caption("Educational demonstration")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.sidebar.markdown("---")
    info = get_info()
    if info:
        st.sidebar.caption(f"Selected model: {info['selected_model']}  \nEmotions: {len(info['classes'])}")
    {
        "Home Dashboard": page_home,
        "Audio Upload": page_upload,
        "Emotion Prediction": page_prediction,
        "Audio Visualization": page_visualization,
        "Model Performance": page_performance,
        "About Project": page_about,
    }[page]()
    footer()


main()
