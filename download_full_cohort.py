from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import urllib.request
import pandas as pd
from tqdm import tqdm
import wfdb

CSV_FILE = "mimic_ecg_thyroid_profiles.csv"
SAVE_DIR = Path("data/mimic_ecg")
MIRRORS = [
    "https://physionet-open.s3.amazonaws.com/mimic-iv-ecg/1.0",
    "https://physionet.org/files/mimic-iv-ecg/1.0",
]
MAX_WORKERS = 12
RETRIES = 3


def download_single_record(rel_path: str) -> tuple[str, bool, str]:
    for ext in (".hea", ".dat"):
        local_file = SAVE_DIR / f"{rel_path}{ext}"
        if local_file.exists() and local_file.stat().st_size > 0:
            continue

        local_file.parent.mkdir(parents=True, exist_ok=True)
        temp_file = local_file.with_suffix(f"{ext}.part")
        downloaded = False
        last_err = ""

        for attempt in range(RETRIES):
            for base_url in MIRRORS:
                try:
                    urllib.request.urlretrieve(f"{base_url}/{rel_path}{ext}", temp_file)
                    if temp_file.exists() and temp_file.stat().st_size > 0:
                        temp_file.replace(local_file)
                        downloaded = True
                        break
                except Exception as exc:
                    last_err = str(exc)
            if downloaded:
                break
            time.sleep(1.5 * (attempt + 1))

        if not downloaded:
            if temp_file.exists():
                temp_file.unlink()
            return rel_path, False, last_err

    return rel_path, True, "ok"


def main():
    df = pd.read_csv(CSV_FILE)
    unique_paths = df["waveform_path"].dropna().unique().tolist()
    print(f"Found {len(unique_paths)} unique ECG recordings in {CSV_FILE}.")

    failed = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(download_single_record, p): p for p in unique_paths}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading ECGs"):
            rel_path, ok, msg = future.result()
            if not ok:
                failed.append((rel_path, msg))

    # Keep only verified rows and save a clean training manifest
    failed_set = {p for p, _ in failed}
    clean_df = df[~df["waveform_path"].isin(failed_set)].reset_index(drop=True)
    clean_df.to_csv("verified_thyroid_ecg_manifest.csv", index=False)

    print(f"\nCompleted: {len(unique_paths) - len(failed)} / {len(unique_paths)} recordings ready.")
    print(f"Saved clean manifest: verified_thyroid_ecg_manifest.csv ({len(clean_df)} rows)")
    if failed:
        print(f"Failed ({len(failed)}): re-run this script anytime to retry only missing files.")

    # Quick integrity check on the first downloaded recording
    sample_path = SAVE_DIR / clean_df.loc[0, "waveform_path"]
    rec = wfdb.rdrecord(str(sample_path))
    print(f"Verified sample waveform shape: {rec.p_signal.shape} | Leads: {rec.sig_name}")


if __name__ == "__main__":
    main()