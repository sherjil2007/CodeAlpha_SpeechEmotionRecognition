"""
download_dataset.py - download and unpack the RAVDESS speech dataset.

Run with:   python download_dataset.py

Source : Zenodo record 1188976 (official RAVDESS release by Livingstone & Russo)
File   : Audio_Speech_Actors_01-24.zip  (about 200 MB)
License: CC BY-NC-SA 4.0 (non-commercial, attribution required)

If the automatic download fails (no internet, firewall), download the zip
by hand from https://zenodo.org/records/1188976 and unzip it into data/ravdess/
"""

import sys
import urllib.request
import zipfile

from src.config import RAVDESS_DIR, RAVDESS_ZENODO_URL


def _progress(blocks: int, block_size: int, total_size: int) -> None:
    if total_size > 0:
        percent = min(100, blocks * block_size * 100 / total_size)
        sys.stdout.write(f"\rDownloading ... {percent:5.1f}%")
        sys.stdout.flush()


def main() -> None:
    RAVDESS_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(RAVDESS_DIR.rglob("*.wav"))
    if existing:
        print(f"Found {len(existing)} .wav files in {RAVDESS_DIR}. Nothing to download.")
        return

    zip_path = RAVDESS_DIR / "Audio_Speech_Actors_01-24.zip"
    try:
        print(f"Downloading RAVDESS speech audio from Zenodo ...\n{RAVDESS_ZENODO_URL}")
        urllib.request.urlretrieve(RAVDESS_ZENODO_URL, zip_path, _progress)
        print("\nUnpacking ...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(RAVDESS_DIR)
        zip_path.unlink()
    except Exception as error:
        print(f"\n[!] Automatic download failed: {error}")
        print("Please download the file manually:")
        print("  1. Open https://zenodo.org/records/1188976")
        print("  2. Download  Audio_Speech_Actors_01-24.zip")
        print(f"  3. Unzip it into  {RAVDESS_DIR}")
        sys.exit(1)

    count = len(list(RAVDESS_DIR.rglob("*.wav")))
    print(f"Done. {count} .wav files are now in {RAVDESS_DIR} (expected 1440).")


if __name__ == "__main__":
    main()
