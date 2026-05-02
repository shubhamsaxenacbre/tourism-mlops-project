"""
data_preparation.py
Loads tourism.csv from Hugging Face, cleans it, splits into train/test,
and uploads both splits back to the Hugging Face dataset hub.
Called in the 'data-prep' job of the GitHub Actions pipeline.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi, hf_hub_download, login

HF_TOKEN        = os.environ.get('HF_TOKEN')
HF_DATASET_REPO = os.environ.get('HF_DATASET_REPO', '<YOUR_HF_USERNAME>/tourism-package-dataset')

login(token=HF_TOKEN)

# ── 1. Load from Hugging Face ─────────────────────────────────────────────────
print('Loading dataset from Hugging Face...')
csv_path = hf_hub_download(
    repo_id=HF_DATASET_REPO,
    filename='tourism.csv',
    repo_type='dataset',
)
df = pd.read_csv(csv_path)
print(f'Raw dataset shape: {df.shape}')
print(f'Target distribution:\n{df["ProdTaken"].value_counts(normalize=True).round(3)}')

# ── 2. Clean ──────────────────────────────────────────────────────────────────
# Drop identifier and unnamed index columns
df.drop(columns=['Unnamed: 0', 'CustomerID'], inplace=True, errors='ignore')

# Separate feature types
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

# Exclude target from numeric imputation list
num_feat_cols = [c for c in num_cols if c != 'ProdTaken']

# Impute missing values
for col in num_feat_cols:
    df[col].fillna(df[col].median(), inplace=True)
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print(f'After cleaning — shape: {df.shape}, missing: {df.isnull().sum().sum()}')

# ── 3. Split ──────────────────────────────────────────────────────────────────
X = df.drop(columns=['ProdTaken'])
y = df['ProdTaken']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_df = X_train.copy()
train_df['ProdTaken'] = y_train
test_df = X_test.copy()
test_df['ProdTaken'] = y_test

os.makedirs('tourism_project/data', exist_ok=True)
train_df.to_csv('tourism_project/data/train.csv', index=False)
test_df.to_csv('tourism_project/data/test.csv', index=False)

print(f'Train size: {len(train_df):,}  |  Test size: {len(test_df):,}')
print(f'Train target distribution: {y_train.value_counts().to_dict()}')
print(f'Test  target distribution: {y_test.value_counts().to_dict()}')

# ── 4. Upload to Hugging Face ─────────────────────────────────────────────────
api = HfApi()
for fname in ['train.csv', 'test.csv']:
    api.upload_file(
        path_or_fileobj=f'tourism_project/data/{fname}',
        path_in_repo=fname,
        repo_id=HF_DATASET_REPO,
        repo_type='dataset',
    )
    print(f'Uploaded {fname} to {HF_DATASET_REPO}')

print('Data preparation complete!')
