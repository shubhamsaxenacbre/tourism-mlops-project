"""
host.py
Creates a Hugging Face Space (Docker SDK) and uploads all deployment
files: app.py, requirements.txt, and Dockerfile.
Called in the 'deploy-hosting' job of the GitHub Actions pipeline.
"""
import os
from huggingface_hub import HfApi, login

HF_TOKEN      = os.environ.get('HF_TOKEN')
HF_SPACE_REPO = os.environ.get('HF_SPACE_REPO', '<YOUR_HF_USERNAME>/tourism-package-app')
HF_MODEL_REPO = os.environ.get('HF_MODEL_REPO', '<YOUR_HF_USERNAME>/tourism-package-model')

login(token=HF_TOKEN)
api = HfApi()

# Create the Hugging Face Space (docker SDK — supports Streamlit via Dockerfile)
api.create_repo(
    repo_id=HF_SPACE_REPO,
    repo_type='space',
    space_sdk='docker',
    exist_ok=True,
)
print(f'Space ready: https://huggingface.co/spaces/{HF_SPACE_REPO}')

# Deployment files to upload
deploy_files = {
    'tourism_project/deployment/app.py':           'app.py',
    'tourism_project/deployment/requirements.txt': 'requirements.txt',
    'tourism_project/deployment/Dockerfile':       'Dockerfile',
}

for local_path, repo_path in deploy_files.items():
    if os.path.exists(local_path):
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=HF_SPACE_REPO,
            repo_type='space',
        )
        print(f'  Uploaded: {repo_path}')
    else:
        print(f'  WARNING: {local_path} not found, skipping.')

print('\nDeployment complete!')
print(f'App URL  : https://huggingface.co/spaces/{HF_SPACE_REPO}')
print(f'Note     : Set HF_MODEL_REPO={HF_MODEL_REPO} in your Space environment variables.')
