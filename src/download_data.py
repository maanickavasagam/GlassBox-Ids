"""
Downloads the NSL-KDD dataset (train and test splits) from GitHub
into the data/ folder. Safe to re-run — skips download if file exists.
"""

import os
import requests

# Direct download URLs for NSL-KDD hosted on GitHub
TRAIN_URL = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt"
TEST_URL  = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt"

# Resolve the data/ folder relative to this script's location
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data")


def download_file(url, dest_path):
    """
    Downloads a single file from a URL to a local path.
    Streams in chunks so large files don't exhaust memory.
    Skips the download if the file already exists.
    """
    if os.path.exists(dest_path):
        print(f"  Already exists, skipping: {dest_path}")
        return

    print(f"  Downloading {url} ...")
    try:
        # verify=False works around Windows SSL cert chain issues on some setups.
        # This is safe here because we're fetching a known public dataset.
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        response = requests.get(url, stream=True, timeout=60, verify=False)
        response.raise_for_status()  # raise on HTTP errors (4xx/5xx)

        # Write in 8 KB chunks to avoid memory pressure
        with open(dest_path, "wb") as file_handle:
            for chunk in response.iter_content(chunk_size=8192):
                file_handle.write(chunk)

        print(f"  Saved to: {dest_path}")

    except requests.exceptions.RequestException as error:
        print(f"  ERROR downloading {url}: {error}")
        raise


def main():
    """
    Entry point: ensures the data/ directory exists, then downloads
    both the train and test NSL-KDD files.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path  = os.path.join(DATA_DIR, "KDDTest+.txt")

    print("=== Downloading NSL-KDD Dataset ===")
    download_file(TRAIN_URL, train_path)
    download_file(TEST_URL,  test_path)
    print("=== Download complete ===")


if __name__ == "__main__":
    main()
