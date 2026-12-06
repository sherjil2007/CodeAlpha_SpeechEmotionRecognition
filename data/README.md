# Dataset: RAVDESS (speech)

**Ryerson Audio-Visual Database of Emotional Speech and Song** - Livingstone & Russo (2018), PLoS ONE.

- Official download: https://zenodo.org/records/1188976
- File needed: `Audio_Speech_Actors_01-24.zip` (about 200 MB, audio-only speech)
- License: CC BY-NC-SA 4.0 (attribution, **non-commercial** use)
- Not uploaded to GitHub because of its size (see `.gitignore`)

## Get the data

Automatic (needs internet):

    python download_dataset.py

Manual: download the zip from the Zenodo page, then unzip it so the folders sit inside `data/ravdess/`:

    data/ravdess/Actor_01/03-01-01-01-01-01-01.wav
    data/ravdess/Actor_01/03-01-01-01-01-02-01.wav
    ...
    data/ravdess/Actor_24/...

The loader searches all sub-folders, so extra nesting from unzipping does not matter. You should end up with **1440** `.wav` files.

## How file names encode the labels

`03-01-06-01-02-01-12.wav` = modality - vocal channel - **emotion** - intensity - statement - repetition - actor

| Code | Emotion | | Code | Meaning |
|---|---|---|---|---|
| 01 | neutral | | intensity 01 / 02 | normal / strong |
| 02 | calm | | statement 01 / 02 | "Kids are talking by the door" / "Dogs are sitting by the door" |
| 03 | happy | | actor | 01-24; odd = male, even = female |
| 04 | sad | | | |
| 05 | angry | | | |
| 06 | fearful | | | |
| 07 | disgust | | | |
| 08 | surprised | | | |

Neutral has no "strong" version, so it has fewer recordings (96) than the other emotions (192 each): the classes are slightly imbalanced.

## Limitations

24 professional actors, North American accent, two fixed sentences, **acted** emotions recorded in a studio. Models trained on it may not work on spontaneous real-world speech.
