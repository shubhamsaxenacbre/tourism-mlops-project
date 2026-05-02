"""
register_data.py
Uploads the raw tourism.csv dataset to the Hugging Face dataset hub.
Called in the 'register-dataset' job of the GitHub Actions pipeline.
"""
import os
from huggingface_hub import HfApi, login

HF_TOKEN       = os.environ.get('HF_TOKEN')
HF_DATASET_REPO = os.environ.get('HF_DATASET_REPO', '<YOUR_HF_USERNAME>/tourism-package-dataset')

login(token=HF_TOKEN)
api = HfApi()

# Create the dataset repository (if it does not already exist)
api.create_repo(repo_id=HF_DATASET_REPO, repo_type='dataset', exist_ok=True)

# Upload the raw CSV
api.upload_file(
    path_or_fileobj='tourism_project/data/tourism.csv',
    path_in_repo='tourism.csv',
    repo_id=HF_DATASET_REPO,
    repo_type='dataset',
)
print(f'Dataset uploaded to: https://huggingface.co/datasets/{HF_DATASET_REPO}')
