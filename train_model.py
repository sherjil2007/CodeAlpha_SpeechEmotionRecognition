"""
train_model.py - prepare the data, train and compare the models, save everything.

Run with:
    python train_model.py                 # Random Forest + SVM + CNN
    python train_model.py --skip-cnn      # only Random Forest + SVM (fast)
    python train_model.py --use-cache     # reuse features extracted earlier
    python train_model.py --epochs 30     # shorter CNN training

Steps
 1. Find the RAVDESS speech files and read the emotion labels from file names
 2. Split the ACTORS (speakers) into train / validation / test
 3. Extract audio features (same code the web app uses)
 4. Train Random Forest, SVM and CNN on the training speakers
 5. Choose the best model by macro-F1 on the VALIDATION speakers
 6. Report all metrics on the TEST speakers (never used for training or choosing)
 7. Save models, results tables and charts, then verify the saved models work
"""

import argparse
import json
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts into files, no pop-up windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from src import visualization as viz  # noqa: E402
from src.config import (  # noqa: E402
    CLIP_SECONDS,
    CNN_EPOCHS,
    COMPARISON_CSV,
    CONFUSION_JSON,
    DATASET_SUMMARY_JSON,
    HISTORY_JSON,
    LABEL_ENCODER_PATH,
    MODEL_FILES,
    MODEL_INFO_PATH,
    MODELS_DIR,
    PLOTS_DIR,
    RAVDESS_DIR,
    REPORT_TXT,
    RESULTS_DIR,
    SAMPLE_RATE,
)
from src.dataset_loader import add_split_column, assert_no_speaker_leakage, scan_ravdess  # noqa: E402
from src.evaluation import compute_metrics, make_confusion_matrix, make_report, per_class_recall  # noqa: E402
from src.model_training import (  # noqa: E402
    get_probabilities,
    tensorflow_available,
    train_cnn,
    train_random_forest,
    train_svm,
)
from src.preprocessing import (  # noqa: E402
    build_feature_arrays,
    check_feature_matrix,
    encode_labels,
    load_feature_cache,
    save_feature_cache,
)
from feature_extraction import FEATURE_VECTOR_SIZE  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train the Speech Emotion Recognition models.")
    parser.add_argument("--data-dir", default=str(RAVDESS_DIR), help="folder containing the RAVDESS audio")
    parser.add_argument("--skip-cnn", action="store_true", help="train only Random Forest and SVM")
    parser.add_argument("--use-cache", action="store_true", help="reuse features saved by a previous run")
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS, help="maximum CNN epochs")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    for folder in (MODELS_DIR, RESULTS_DIR, PLOTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ 1. find the files
    print("Step 1/6: scanning the dataset ...")
    df, name_warnings = scan_ravdess(args.data_dir)
    print(f"  {len(df)} speech recordings from {df['actor'].nunique()} actors")
    for warning in name_warnings[:5]:
        print(f"  [skipped] {warning}")

    # ------------------------------------------- 2. speaker-independent split
    df = add_split_column(df)
    assert_no_speaker_leakage(df)
    print("Step 2/6: speaker-independent split (actors never shared between parts)")
    for part in ("train", "val", "test"):
        actors = sorted(df.loc[df["split"] == part, "actor"].unique().tolist())
        print(f"  {part:<5}: {int((df['split'] == part).sum()):4d} recordings, actors {actors}")

    # ------------------------------------------------ 3. extract features
    print("Step 3/6: extracting audio features (this can take a few minutes) ...")
    cached = load_feature_cache(df) if args.use_cache else None
    if cached is not None:
        vectors, spectrograms = cached
        problems = []
        print("  loaded features from cache")
    else:
        df, vectors, spectrograms, problems = build_feature_arrays(df)
        save_feature_cache(df, vectors, spectrograms)
    quality = check_feature_matrix(vectors)
    print(f"  feature matrix {quality['shape']} | NaN: {quality['nan_values']} | infinite: {quality['infinite_values']}")
    if problems:
        print(f"  [!] {len(problems)} file(s) skipped because they could not be processed:")
        for problem in problems[:10]:
            print(f"      - {problem}")

    encoder, y = encode_labels(df["emotion"])
    class_names = encoder.classes_.tolist()
    print(f"  emotions: {class_names}")

    split = df["split"].to_numpy()
    masks = {part: split == part for part in ("train", "val", "test")}
    for part, mask in masks.items():
        if not mask.any():
            raise RuntimeError(f"The '{part}' split is empty - check the dataset.")

    # -------------------------------------------------- 4. train models
    print("Step 4/6: training models on the TRAINING speakers ...")
    trained = {}
    history = None

    print("  - Random Forest")
    trained["Random Forest"] = train_random_forest(vectors[masks["train"]], y[masks["train"]])
    print("  - SVM")
    trained["SVM"] = train_svm(vectors[masks["train"]], y[masks["train"]])

    if args.skip_cnn:
        print("  - CNN skipped (--skip-cnn)")
    elif not tensorflow_available():
        print("  - CNN skipped: TensorFlow is not installed (pip install tensorflow)")
    else:
        print("  - CNN (may take several minutes on a CPU)")
        trained["CNN"], history = train_cnn(
            spectrograms[masks["train"]], y[masks["train"]],
            spectrograms[masks["val"]], y[masks["val"]],
            n_classes=len(class_names), epochs=args.epochs,
        )

    # ------------------------------------------------- 5. evaluate
    print("Step 5/6: evaluating ...")
    rows, matrices, reports, recalls = [], {}, {}, {}
    for name, model in trained.items():
        probabilities = {
            part: get_probabilities(name, model, vectors=vectors[masks[part]], spectrograms=spectrograms[masks[part]])
            for part in ("val", "test")
        }
        val_pred = probabilities["val"].argmax(axis=1)
        test_pred = probabilities["test"].argmax(axis=1)
        val_metrics = compute_metrics(y[masks["val"]], val_pred)
        test_metrics = compute_metrics(y[masks["test"]], test_pred)

        matrices[name] = make_confusion_matrix(y[masks["test"]], test_pred, len(class_names))
        reports[name] = make_report(y[masks["test"]], test_pred, class_names)
        recalls[name] = per_class_recall(matrices[name], class_names)
        rows.append(
            {
                "Model": name,
                "Validation Macro F1": val_metrics["f1_macro"],
                "Test Accuracy": test_metrics["accuracy"],
                "Test Macro Precision": test_metrics["precision_macro"],
                "Test Macro Recall": test_metrics["recall_macro"],
                "Test Macro F1": test_metrics["f1_macro"],
            }
        )

    table = pd.DataFrame(rows).sort_values("Validation Macro F1", ascending=False).reset_index(drop=True)
    best_name = table.iloc[0]["Model"]   # chosen on VALIDATION data only
    print("\n" + table.round(3).to_string(index=False))
    print(f"\nSelected model: {best_name} (highest macro-F1 on the validation speakers)")
    print("Remember: only a few test speakers are used, so these scores are rough estimates.")

    # -------------------------------------------------- 6. save
    print("\nStep 6/6: saving models, results and charts ...")
    for name, model in trained.items():
        if name == "CNN":
            model.save(MODEL_FILES[name])
        else:
            joblib.dump(model, MODEL_FILES[name])
    joblib.dump(encoder, LABEL_ENCODER_PATH)

    # remove an old CNN file if this run did not train one (keeps files consistent)
    for name, path in MODEL_FILES.items():
        if name not in trained and path.exists():
            path.unlink()

    versions = {"scikit-learn": sklearn.__version__}
    try:
        import librosa
        versions["librosa"] = librosa.__version__
    except Exception:
        pass
    if "CNN" in trained:
        import tensorflow as tf
        versions["tensorflow"] = tf.__version__

    MODEL_INFO_PATH.write_text(
        json.dumps(
            {
                "trained_at": datetime.now().isoformat(timespec="seconds"),
                "selected_model": best_name,
                "selection_rule": "Highest macro-F1 on the validation speakers",
                "available_models": list(trained.keys()),
                "classes": class_names,
                "sample_rate": SAMPLE_RATE,
                "clip_seconds": CLIP_SECONDS,
                "feature_vector_size": FEATURE_VECTOR_SIZE,
                "library_versions": versions,
            },
            indent=2,
        )
    )

    table.to_csv(COMPARISON_CSV, index=False)
    header = (
        "Speech Emotion Recognition - classification reports on the TEST speakers\n"
        f"Selected model (by validation macro-F1): {best_name}\n"
        f"Test recordings: {int(masks['test'].sum())}\n"
    )
    REPORT_TXT.write_text(header + "".join(f"\n{'=' * 60}\n{name}\n{'=' * 60}\n{text}" for name, text in reports.items()))
    CONFUSION_JSON.write_text(json.dumps({"classes": class_names, "matrices": matrices, "per_class_recall": recalls}, indent=2))
    if history is not None:
        HISTORY_JSON.write_text(json.dumps(history, indent=2))

    DATASET_SUMMARY_JSON.write_text(
        json.dumps(
            {
                "dataset": "RAVDESS - Ryerson Audio-Visual Database of Emotional Speech and Song (speech recordings only)",
                "source": "https://zenodo.org/records/1188976",
                "recordings_used": int(len(df)),
                "actors": int(df["actor"].nunique()),
                "emotion_counts": df["emotion"].value_counts().sort_index().to_dict(),
                "split_counts": df["split"].value_counts().to_dict(),
                "split_actors": {p: sorted(df.loc[df["split"] == p, "actor"].unique().tolist()) for p in ("train", "val", "test")},
                "skipped_files": len(problems),
                "skipped_details": problems[:20],
                "feature_vector_size": FEATURE_VECTOR_SIZE,
            },
            indent=2,
        )
    )

    charts = {
        "emotion_distribution.png": viz.plot_emotion_distribution(df),
        "split_distribution.png": viz.plot_split_distribution(df),
        "model_comparison.png": viz.plot_model_comparison(table),
    }
    for name, matrix in matrices.items():
        charts[f"confusion_matrix_{name.lower().replace(' ', '_')}.png"] = viz.plot_confusion_matrix(
            matrix, class_names, f"{name} - confusion matrix (test speakers)"
        )
    if history is not None:
        charts["cnn_training_history.png"] = viz.plot_training_history(history)
        charts["cnn_accuracy.png"] = viz.plot_training_accuracy(history)
        charts["cnn_loss.png"] = viz.plot_training_loss(history)
    for filename, figure in charts.items():
        figure.savefig(PLOTS_DIR / filename, dpi=150)
        plt.close(figure)

    # ----------------------------- verify the saved models really work
    print("Verifying saved models on one test recording ...")
    from predict import predict_file

    sample_path = df.loc[masks["test"], "path"].iloc[0]
    for name in trained:
        result = predict_file(sample_path, model_key=name)
        print(f"  {name:<14} -> {result['emotion']}")

    print(f"\nDone. Models: {MODELS_DIR} | Results: {RESULTS_DIR}")
    print("Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
