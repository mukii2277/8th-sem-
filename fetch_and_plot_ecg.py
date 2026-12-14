from pathlib import Path
import urllib.request
import pandas as pd
import wfdb
import matplotlib.pyplot as plt

CSV_FILE = "mimic_ecg_thyroid_profiles.csv"
SAVE_DIR = Path("data/mimic_ecg")
BASE_URL = "https://physionet.org/files/mimic-iv-ecg/1.0"

# 1. Load your BigQuery CSV index
df = pd.read_csv(CSV_FILE)
print(f"Total rows in CSV: {len(df)}")
print(df["electrical_profile"].value_counts(), "\n")

# 2. Download the actual ECG waveform files (.hea and .dat) for the first 10 rows
sample_df = df.head(10)
for rel_path in sample_df["waveform_path"]:
    for ext in (".hea", ".dat"):
        local_file = SAVE_DIR / f"{rel_path}{ext}"
        if not local_file.exists():
            local_file.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{BASE_URL}/{rel_path}{ext}", local_file)

print("Downloaded 10 real 12-lead ECG samples into:", SAVE_DIR)

# 3. Load 1 sample ECG and plot Lead II (first 5 seconds) to verify
row = sample_df.iloc[0]
record = wfdb.rdrecord(str(SAVE_DIR / row["waveform_path"]))
ecg_signal = record.p_signal  # Shape: (5000, 12) -> 5000 time steps, 12 leads
lead_names = record.sig_name  # ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1'...'V6']

print("ECG Matrix Shape:", ecg_signal.shape)
print("Leads:", lead_names)
print("Assigned Profile:", row["electrical_profile"], "| HR:", row["hr_bpm"], "bpm")

lead_ii_idx = lead_names.index("II")
plt.figure(figsize=(12, 3))
plt.plot(ecg_signal[:2500, lead_ii_idx], color="#0b5394", linewidth=1)
plt.title(f"12-Lead ECG Sample (Lead II) | Profile: {row['electrical_profile']} | HR: {row['hr_bpm']} bpm")
plt.xlabel("Samples (500 Hz = 5 seconds)")
plt.ylabel("Voltage (mV)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("sample_ecg_wave.png", dpi=150)
print("Saved waveform image to sample_ecg_wave.png")