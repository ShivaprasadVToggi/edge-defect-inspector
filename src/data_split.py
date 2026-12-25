import hashlib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def compute_md5(file_path):
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hasher.update(chunk)
    return hasher.hexdigest()

def audit_duplicates(df_audit):
    df = df_audit.copy()
    df['md5_hash'] = df['file_path'].apply(lambda x: compute_md5(x))
    dup_groups = df.groupby('md5_hash')
    canonical_records = []
    excluded_records = []
    
    for md5, group in dup_groups:
        canonical_records.append(group.iloc[0])
        if len(group) > 1:
            for _, row in group.iloc[1:].iterrows():
                excluded_records.append(row)
    return pd.DataFrame(canonical_records), pd.DataFrame(excluded_records)

def create_deterministic_splits(df_clean, seed=42):
    df_sorted = df_clean.sort_values(by=['class', 'file_path']).reset_index(drop=True)
    train_df, temp_df = train_test_split(df_sorted, test_size=0.30, random_state=seed, stratify=df_sorted['class'])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, stratify=temp_df['class'])
    return train_df.copy(), val_df.copy(), test_df.copy()

def create_calibration_set(train_df, num_per_class=25, seed=42):
    return train_df.groupby('class').apply(lambda x: x.sample(n=num_per_class, random_state=seed)).reset_index(drop=True)
