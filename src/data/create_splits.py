#!/usr/bin/env python
"""
Create patient-level train/val/test splits for CBIS-DDSM.
Critical: prevents data leakage by ensuring no patient appears in multiple splits.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
import json


def extract_patient_id(path_series):
    """Extract patient ID from CBIS-DDSM image paths.
    Paths typically look like: /P_00001/... or similar.
    Adjust regex if your path format differs.
    """
    # Try common patterns
    extracted = path_series.astype(str).str.extract(r'(P_\d+)')[0]
    if extracted.isna().all():
        # Fallback: try other patterns
        extracted = path_series.astype(str).str.extract(r'(patient_\d+)', flags=re.IGNORECASE)[0]
    return extracted


def load_and_combine_csvs(csv_dir):
    """Load all 4 CSVs and combine into one dataframe with split labels."""
    csv_dir = Path(csv_dir)

    files = {
        'mass_train': 'mass_case_description_train_set.csv',
        'mass_test': 'mass_case_description_test_set.csv',
        'calc_train': 'calc_case_description_train_set.csv',
        'calc_test': 'calc_case_description_test_set.csv',
    }

    dfs = []
    for split_name, fname in files.items():
        fpath = csv_dir / fname
        if not fpath.exists():
            print(f"⚠️  Missing: {fpath}")
            continue
        df = pd.read_csv(fpath)
        df['original_split'] = split_name
        df['abnormality_type'] = 'mass' if 'mass' in split_name else 'calcification'
        dfs.append(df)
        print(f"Loaded {fname}: {len(df)} rows")

    if not dfs:
        raise FileNotFoundError("No CSV files found!")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"\nCombined: {len(combined)} total rows")
    return combined


def find_patient_id_column(df):
    """Find the column containing patient IDs."""
    # Check explicit patient ID columns first
    for col in df.columns:
        if 'patient' in col.lower() and 'id' in col.lower():
            return col

    # Check for any ID column
    for col in df.columns:
        if col.lower() in ['patient_id', 'patientid', 'subject_id', 'subjectid']:
            return col

    # Try to extract from image path columns
    path_cols = [c for c in df.columns if any(k in c.lower() for k in ['path', 'image', 'file', 'dcm', 'jpg'])]
    for col in path_cols:
        extracted = extract_patient_id(df[col])
        if not extracted.isna().all():
            df['patient_id_extracted'] = extracted
            return 'patient_id_extracted'

    raise ValueError("Could not find patient ID column. Check your CSV structure.")


def create_patient_splits(df, patient_col, train_frac=0.7, val_frac=0.15, test_frac=0.15, random_state=42):
    """Create patient-level splits using GroupShuffleSplit.

    Returns: dataframe with new 'split' column (train/val/test)
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, "Fractions must sum to 1"

    patients = df[patient_col].unique()
    n_patients = len(patients)
    print(f"\nTotal unique patients: {n_patients}")

    # First split: train vs (val+test)
    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_frac, random_state=random_state)
    train_idx, temp_idx = next(gss1.split(patients, groups=patients))

    train_patients = patients[train_idx]
    temp_patients = patients[temp_idx]

    # Second split: val vs test from remaining
    val_ratio = val_frac / (val_frac + test_frac)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_ratio, random_state=random_state)
    val_idx, test_idx = next(gss2.split(temp_patients, groups=temp_patients))

    val_patients = temp_patients[val_idx]
    test_patients = temp_patients[test_idx]

    print(f"Train patients: {len(train_patients)} ({len(train_patients)/n_patients*100:.1f}%)")
    print(f"Val patients:   {len(val_patients)} ({len(val_patients)/n_patients*100:.1f}%)")
    print(f"Test patients:  {len(test_patients)} ({len(test_patients)/n_patients*100:.1f}%)")

    # Verify no overlap
    assert len(set(train_patients) & set(val_patients)) == 0
    assert len(set(train_patients) & set(test_patients)) == 0
    assert len(set(val_patients) & set(test_patients)) == 0
    print("✅ No patient overlap between splits")

    # Assign splits
    split_map = {}
    for p in train_patients:
        split_map[p] = 'train'
    for p in val_patients:
        split_map[p] = 'val'
    for p in test_patients:
        split_map[p] = 'test'

    df['split'] = df[patient_col].map(split_map)

    # Print split distribution
    print(f"\nSplit distribution (rows):")
    print(df['split'].value_counts())
    print(f"\nSplit distribution by abnormality type:")
    print(pd.crosstab(df['split'], df['abnormality_type']))

    if 'pathology' in df.columns:
        print(f"\nSplit distribution by pathology:")
        print(pd.crosstab(df['split'], df['pathology']))

    return df


def main():
    csv_dir = Path("../data/cbis-ddsm/csv")
    output_dir = Path("../splits")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Creating patient-level splits for CBIS-DDSM")
    print("=" * 60)

    # Load and combine
    df = load_and_combine_csvs(csv_dir)

    # Find patient ID column
    patient_col = find_patient_id_column(df)
    print(f"\nUsing patient ID column: '{patient_col}'")
    print(f"Unique patients: {df[patient_col].nunique()}")

    # Create splits
    df = create_patient_splits(df, patient_col)

    # Save split file (patient_id, split) - reuse for ALL experiments
    split_file = output_dir / "patient_splits.csv"
    split_df = df[[patient_col, 'split']].drop_duplicates().sort_values(patient_col)
    split_df.to_csv(split_file, index=False)
    print(f"\n💾 Saved patient splits to: {split_file}")

    # Save full annotated dataframe
    full_file = output_dir / "full_annotated.csv"
    df.to_csv(full_file, index=False)
    print(f"💾 Saved full annotated data to: {full_file}")

    # Save split info as JSON for easy loading
    info = {
        'patient_col': patient_col,
        'train_patients': df[df['split'] == 'train'][patient_col].unique().tolist(),
        'val_patients': df[df['split'] == 'val'][patient_col].unique().tolist(),
        'test_patients': df[df['split'] == 'test'][patient_col].unique().tolist(),
        'n_train': int((df['split'] == 'train').sum()),
        'n_val': int((df['split'] == 'val').sum()),
        'n_test': int((df['split'] == 'test').sum()),
    }
    with open(output_dir / "split_info.json", 'w') as f:
        json.dump(info, f, indent=2)

    print("\n✅ Done! Use 'splits/patient_splits.csv' for all experiments.")
    print("   This ensures consistent patient-level splits across runs.")


if __name__ == "__main__":
    import re  # for extract_patient_id fallback
    main()