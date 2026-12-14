from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import numpy as np
import pandas as pd
import wfdb


CONFIG = {
    "mimic_ecg_dir": Path("data/mimic_ecg"),
    # Option A: Use your own pre-built thyroid metadata CSV (if available)
    "thyroid_metadata_csv": Path("data/thyroid_metadata.csv"),
    # Option B: Auto-build thyroid cohort from MIMIC-IV hosp/ tables if Option A doesn't exist
    "mimic_hosp_dir": Path("data/mimic_hosp"),
    "output_dir": Path("data/audit"),
    # Set True to only read .dat waveforms for thyroid-matched subjects (saves hours on full MIMIC-IV-ECG)
    "audit_matched_subjects_only": True,
    "lab_window_days": 30,
    "min_duration_sec": 5.0,
    "flatline_std_tol": 1e-6,
    "num_workers": 8,
}

STANDARD_12_LEADS = [
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]

THYROID_DRUG_PATTERN = (
    r"levothyroxine|synthroid|liothyronine|cytomel|"
    r"methimazole|tapazole|propylthiouracil|carbimazole"
)


def normalize_lead_name(name: str) -> str:
    return str(name).strip().upper().replace("ECG", "").replace("-", "").replace("_", "")


def find_table_file(folder: Path, stem: str) -> Path | None:
    for ext in (".csv.gz", ".csv"):
        candidate = folder / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def load_mimic_ecg_index(ecg_dir: Path) -> pd.DataFrame:
    record_list_path = find_table_file(ecg_dir, "record_list")
    if record_list_path is not None:
        df = pd.read_csv(record_list_path)
        df["subject_id"] = pd.to_numeric(df["subject_id"], errors="coerce").astype("Int64")
        df["study_id"] = pd.to_numeric(df["study_id"], errors="coerce").astype("Int64")
        df["ecg_time"] = pd.to_datetime(df["ecg_time"], errors="coerce")
        df["record_rel_path"] = df["path"].astype(str).str.strip()
    else:
        hea_files = sorted(ecg_dir.rglob("*.hea"))
        if not hea_files:
            raise FileNotFoundError(f"No record_list.csv or .hea files found in {ecg_dir}")
        rows = []
        for hea in hea_files:
            rel_no_ext = hea.relative_to(ecg_dir).with_suffix("").as_posix()
            p_match = re.search(r"/p(\d+)/", f"/{rel_no_ext}")
            s_match = re.search(r"/s(\d+)/", f"/{rel_no_ext}")
            rows.append({
                "subject_id": int(p_match.group(1)) if p_match else pd.NA,
                "study_id": int(s_match.group(1)) if s_match else int(hea.stem),
                "ecg_time": pd.NaT,
                "record_rel_path": rel_no_ext,
            })
        df = pd.DataFrame(rows)
        df["subject_id"] = df["subject_id"].astype("Int64")
        df["study_id"] = df["study_id"].astype("Int64")

    mm_path = find_table_file(ecg_dir, "machine_measurements")
    if mm_path is not None:
        mm_cols = [
            "study_id", "bandwidth", "filtering",
            "rr_interval", "p_onset", "p_end",
            "qrs_onset", "qrs_end", "t_end",
        ]
        header_cols = pd.read_csv(mm_path, nrows=0).columns.tolist()
        use_cols = [c for c in mm_cols if c in header_cols]
        mm_df = pd.read_csv(mm_path, usecols=use_cols)
        mm_df["study_id"] = pd.to_numeric(mm_df["study_id"], errors="coerce").astype("Int64")
        mm_df = mm_df.drop_duplicates(subset=["study_id"])
        df = df.merge(mm_df, on="study_id", how="left")

    return df


def build_thyroid_cohort_from_hosp(
    hosp_dir: Path,
    ecg_index: pd.DataFrame,
    lab_window_days: int,
) -> pd.DataFrame:
    d_lab_path = find_table_file(hosp_dir, "d_labitems")
    lab_path = find_table_file(hosp_dir, "labevents")
    diag_path = find_table_file(hosp_dir, "diagnoses_icd")
    rx_path = find_table_file(hosp_dir, "prescriptions")

    if not any([lab_path, diag_path]):
        return pd.DataFrame()

    cohort = ecg_index[["subject_id", "study_id", "ecg_time"]].dropna(subset=["subject_id"]).copy()
    valid_subjects = set(cohort["subject_id"].dropna().astype(int).tolist())

    # 1. Extract thyroid ICD-9 / ICD-10 diagnoses per subject
    if diag_path is not None:
        diag = pd.read_csv(diag_path, usecols=["subject_id", "icd_code", "icd_version"])
        diag = diag[diag["subject_id"].isin(valid_subjects)].copy()
        diag["icd_code"] = diag["icd_code"].astype(str).str.strip().str.upper()

        is_hypo = (
            ((diag["icd_version"] == 10) & diag["icd_code"].str.startswith(("E02", "E03")))
            | ((diag["icd_version"] == 9) & diag["icd_code"].str.startswith(("243", "244")))
        )
        is_hyper = (
            ((diag["icd_version"] == 10) & diag["icd_code"].str.startswith("E05"))
            | ((diag["icd_version"] == 9) & diag["icd_code"].str.startswith("242"))
        )
        is_other_thyroid = (
            ((diag["icd_version"] == 10) & diag["icd_code"].str.startswith(("E00", "E01", "E04", "E06", "E07")))
            | ((diag["icd_version"] == 9) & diag["icd_code"].str.startswith(("240", "241", "245", "246")))
        )

        diag["icd_group"] = np.select(
            [is_hypo, is_hyper, is_other_thyroid],
            ["hypothyroid", "hyperthyroid", "other_thyroid"],
            default="none",
        )
        thyroid_diag = diag[diag["icd_group"] != "none"]
        subj_diag = (
            thyroid_diag.groupby("subject_id")["icd_group"]
            .apply(lambda s: ",".join(sorted(set(s))))
            .reset_index(name="icd_thyroid_groups")
        )
        cohort = cohort.merge(subj_diag, on="subject_id", how="left")

    # 2. Match nearest TSH, FT4, FT3 within +/- lab_window_days of ecg_time
    if d_lab_path is not None and lab_path is not None:
        d_lab = pd.read_csv(d_lab_path)
        blood_labs = d_lab[d_lab["fluid"].astype(str).str.lower() == "blood"].copy()
        label_lower = blood_labs["label"].astype(str).str.lower()

        tsh_ids = set(blood_labs[label_lower.str.contains("thyroid stimulating hormone|^tsh$", regex=True)]["itemid"])
        ft4_ids = set(blood_labs[label_lower.str.contains("thyroxine.*free|free t4", regex=True)]["itemid"])
        ft3_ids = set(blood_labs[label_lower.str.contains("triiodothyronine.*free|free t3", regex=True)]["itemid"])
        target_itemids = tsh_ids | ft4_ids | ft3_ids

        if target_itemids:
            lab_chunks = []
            for chunk in pd.read_csv(
                lab_path,
                usecols=["subject_id", "itemid", "charttime", "valuenum"],
                chunksize=500_000,
            ):
                sub = chunk[
                    chunk["subject_id"].isin(valid_subjects)
                    & chunk["itemid"].isin(target_itemids)
                    & chunk["valuenum"].notna()
                ]
                if not sub.empty:
                    lab_chunks.append(sub)

            if lab_chunks:
                labs = pd.concat(lab_chunks, ignore_index=True)
                labs["charttime"] = pd.to_datetime(labs["charttime"], errors="coerce")
                labs = labs.dropna(subset=["charttime"])

                for analyte_name, item_set in [("TSH", tsh_ids), ("FT4", ft4_ids), ("FT3", ft3_ids)]:
                    sub_lab = labs[labs["itemid"].isin(item_set)].sort_values("charttime")
                    if sub_lab.empty:
                        continue
                    valid_ecg = cohort[["study_id", "subject_id", "ecg_time"]].dropna(subset=["ecg_time"]).sort_values("ecg_time")
                    matched_lab = pd.merge_asof(
                        valid_ecg,
                        sub_lab[["subject_id", "charttime", "valuenum"]],
                        left_on="ecg_time",
                        right_on="charttime",
                        by="subject_id",
                        direction="nearest",
                        tolerance=pd.Timedelta(days=lab_window_days),
                    )
                    matched_lab = matched_lab.rename(columns={"valuenum": analyte_name})[["study_id", analyte_name]]
                    cohort = cohort.merge(matched_lab, on="study_id", how="left")

    # 3. Determine pre-medication vs. on-medication status from prescriptions
    if rx_path is not None:
        rx_chunks = []
        for chunk in pd.read_csv(
            rx_path,
            usecols=["subject_id", "starttime", "drug"],
            chunksize=500_000,
        ):
            sub = chunk[
                chunk["subject_id"].isin(valid_subjects)
                & chunk["drug"].astype(str).str.contains(THYROID_DRUG_PATTERN, case=False, regex=True, na=False)
            ]
            if not sub.empty:
                rx_chunks.append(sub)

        if rx_chunks:
            rx = pd.concat(rx_chunks, ignore_index=True)
            rx["starttime"] = pd.to_datetime(rx["starttime"], errors="coerce")
            first_rx = rx.groupby("subject_id")["starttime"].min().reset_index(name="first_thyroid_rx_time")
            cohort = cohort.merge(first_rx, on="subject_id", how="left")
            cohort["treatment_phase"] = np.where(
                cohort["first_thyroid_rx_time"].isna(),
                "no_rx_recorded",
                np.where(
                    cohort["ecg_time"] < cohort["first_thyroid_rx_time"],
                    "pre_medication",
                    "on_medication",
                ),
            )

    # Derive biochemical / ICD thyroid_status if TSH or ICD is present
    tsh_col = cohort["TSH"] if "TSH" in cohort.columns else pd.Series(np.nan, index=cohort.index)
    icd_col = cohort["icd_thyroid_groups"].fillna("") if "icd_thyroid_groups" in cohort.columns else pd.Series("", index=cohort.index)

    cohort["thyroid_status"] = np.select(
        [
            tsh_col > 4.5,
            tsh_col < 0.4,
            tsh_col.between(0.4, 4.5),
            icd_col.str.contains("hypothyroid"),
            icd_col.str.contains("hyperthyroid"),
        ],
        [
            "hypothyroid",
            "hyperthyroid",
            "euthyroid",
            "hypothyroid",
            "hyperthyroid",
        ],
        default="unlabeled",
    )

    return cohort[cohort["thyroid_status"] != "unlabeled"].copy()


def audit_wfdb_record(row_dict: dict, ecg_dir: Path, cfg: dict) -> dict:
    rel_path = row_dict["record_rel_path"]
    base_path = ecg_dir / rel_path
    hea_file = base_path.with_suffix(".hea")
    dat_file = base_path.with_suffix(".dat")

    result = {
        "study_id": row_dict["study_id"],
        "subject_id": row_dict["subject_id"],
        "record_rel_path": rel_path,
        "hea_exists": hea_file.exists(),
        "dat_exists": dat_file.exists(),
        "load_ok": False,
        "error": "",
        "fs_hz": np.nan,
        "n_channels": 0,
        "n_samples": 0,
        "duration_sec": np.nan,
        "missing_leads": "",
        "exact_lead_order": False,
        "nan_or_inf_count": 0,
        "flat_leads": "",
        "max_abs_mv": np.nan,
        "is_valid_12lead": False,
    }

    if not (result["hea_exists"] and result["dat_exists"]):
        result["error"] = "missing_hea_or_dat"
        return result

    try:
        record = wfdb.rdrecord(str(base_path))
        signals = record.p_signal.T if record.p_signal is not None else record.d_signal.T.astype(np.float64)
        leads = [normalize_lead_name(ch) for ch in record.sig_name]
        fs = float(record.fs)
    except Exception as exc:
        result["error"] = str(exc)
        return result

    n_channels, n_samples = signals.shape
    duration_sec = n_samples / fs if fs > 0 else np.nan
    lead_set = set(leads)
    missing = [ld for ld in STANDARD_12_LEADS if ld not in lead_set]
    exact_order = leads == STANDARD_12_LEADS

    nan_inf = int(np.isnan(signals).sum() + np.isinf(signals).sum())
    finite_sig = np.nan_to_num(signals, nan=0.0, posinf=0.0, neginf=0.0)
    stds = np.std(finite_sig, axis=1)
    flat = [leads[i] for i in range(n_channels) if stds[i] <= cfg["flatline_std_tol"]]
    max_mv = float(np.max(np.abs(finite_sig))) if finite_sig.size else np.nan

    is_valid = (
        len(missing) == 0
        and nan_inf == 0
        and len(flat) == 0
        and duration_sec >= cfg["min_duration_sec"]
    )

    result.update({
        "load_ok": True,
        "fs_hz": fs,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "duration_sec": round(duration_sec, 3),
        "missing_leads": ",".join(missing),
        "exact_lead_order": exact_order,
        "nan_or_inf_count": nan_inf,
        "flat_leads": ",".join(flat),
        "max_abs_mv": round(max_mv, 4),
        "is_valid_12lead": is_valid,
    })
    return result


def run_mimic_ecg_audit(cfg: dict):
    cfg["output_dir"].mkdir(parents=True, exist_ok=True)
    ecg_index = load_mimic_ecg_index(cfg["mimic_ecg_dir"])
    print(f"Indexed {len(ecg_index)} ECG records across {ecg_index['subject_id'].nunique()} subjects in {cfg['mimic_ecg_dir']}")

    # Load or build clinical thyroid metadata
    meta_df = pd.DataFrame()
    if cfg["thyroid_metadata_csv"].exists():
        meta_df = pd.read_csv(cfg["thyroid_metadata_csv"])
        print(f"Loaded existing thyroid metadata: {len(meta_df)} rows from {cfg['thyroid_metadata_csv']}")
    elif cfg["mimic_hosp_dir"].exists():
        print(f"Building thyroid cohort from MIMIC-IV hosp tables in {cfg['mimic_hosp_dir']}...")
        meta_df = build_thyroid_cohort_from_hosp(cfg["mimic_hosp_dir"], ecg_index, cfg["lab_window_days"])
        if not meta_df.empty:
            built_path = cfg["output_dir"] / "built_thyroid_metadata.csv"
            meta_df.to_csv(built_path, index=False)
            print(f"Saved auto-extracted thyroid metadata ({len(meta_df)} rows) to {built_path}")

    # Align metadata with ECG index
    if not meta_df.empty:
        for col in ("subject_id", "study_id"):
            if col in meta_df.columns:
                meta_df[col] = pd.to_numeric(meta_df[col], errors="coerce").astype("Int64")

        merge_keys = ["study_id"] if "study_id" in meta_df.columns else ["subject_id"]
        drop_overlap = [c for c in ["subject_id", "ecg_time"] if c in meta_df.columns and c not in merge_keys]
        aligned_index = ecg_index.merge(meta_df.drop(columns=drop_overlap), on=merge_keys, how="inner")
        to_audit = aligned_index if cfg["audit_matched_subjects_only"] else ecg_index
    else:
        print("No clinical thyroid metadata found yet — auditing MIMIC-IV-ECG waveforms directly.")
        aligned_index = ecg_index.copy()
        to_audit = ecg_index

    records = to_audit[["study_id", "subject_id", "record_rel_path"]].to_dict("records")
    print(f"Auditing {len(records)} WFDB records using {cfg['num_workers']} threads...")

    audit_rows = []
    with ThreadPoolExecutor(max_workers=cfg["num_workers"]) as pool:
        futures = [pool.submit(audit_wfdb_record, r, cfg["mimic_ecg_dir"], cfg) for r in records]
        for idx, fut in enumerate(as_completed(futures), start=1):
            audit_rows.append(fut.result())
            if idx % 5000 == 0:
                print(f"  Audited {idx}/{len(records)} records...")

    signal_df = pd.DataFrame(audit_rows)
    full_report = aligned_index.merge(
        signal_df.drop(columns=["subject_id", "record_rel_path"]),
        on="study_id",
        how="left",
    )

    if "thyroid_status" not in full_report.columns:
        full_report["thyroid_status"] = "unlabeled"

    full_report["ready_for_modeling"] = (
        full_report["is_valid_12lead"].fillna(False)
        & full_report["subject_id"].notna()
    )
    if not meta_df.empty:
        full_report["ready_for_modeling"] &= ~full_report["thyroid_status"].isin(["unlabeled", "", "nan"])

    audit_csv = cfg["output_dir"] / "mimic_ecg_audit_report.csv"
    clean_csv = cfg["output_dir"] / "clean_aligned_manifest.csv"

    full_report.to_csv(audit_csv, index=False)
    clean_df = full_report[full_report["ready_for_modeling"]].copy()
    clean_df.to_csv(clean_csv, index=False)

    print("\n=== MIMIC-IV-ECG AUDIT SUMMARY ===")
    print(f"Waveforms audited          : {len(signal_df)}")
    print(f"Valid 12-lead signals      : {int(signal_df['is_valid_12lead'].sum())}")
    print(f"Missing .hea/.dat files    : {int((~signal_df['hea_exists'] | ~signal_df['dat_exists']).sum())}")
    print(f"Ready for modeling         : {len(clean_df)}")

    if not signal_df.empty:
        print("\nSampling rates (Hz):")
        print(signal_df["fs_hz"].value_counts(dropna=False).to_string())

    if not clean_df.empty and "thyroid_status" in clean_df.columns:
        print("\nCohort breakdown (recordings | unique subjects):")
        summary = clean_df.groupby("thyroid_status").agg(
            recordings=("study_id", "count"),
            unique_subjects=("subject_id", "nunique"),
        )
        print(summary.to_string())

        if "treatment_phase" in clean_df.columns:
            print("\nTreatment phase breakdown:")
            print(clean_df["treatment_phase"].value_counts(dropna=False).to_string())

            paired = clean_df.groupby("subject_id")["treatment_phase"].nunique()
            n_paired = int((paired >= 2).sum())
            print(f"\nSubjects with both pre-medication and on-medication ECGs: {n_paired}")

    print(f"\nSaved full audit report to : {audit_csv}")
    print(f"Saved clean manifest to    : {clean_csv}")


if __name__ == "__main__":
    run_mimic_ecg_audit(CONFIG)