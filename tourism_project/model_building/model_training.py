"""
model_training.py
Loads train/test data from Hugging Face, tunes multiple classifiers with
GridSearchCV, logs all experiments to MLflow, and uploads the best model
to the Hugging Face model hub.
Called in the 'model-training' job of the GitHub Actions pipeline.
"""
import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier, RandomForestClassifier,
    AdaBoostClassifier, GradientBoostingClassifier
)
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)
from huggingface_hub import HfApi, hf_hub_download, login

HF_TOKEN        = os.environ.get('HF_TOKEN')
HF_DATASET_REPO = os.environ.get('HF_DATASET_REPO', '<YOUR_HF_USERNAME>/tourism-package-dataset')
HF_MODEL_REPO   = os.environ.get('HF_MODEL_REPO',   '<YOUR_HF_USERNAME>/tourism-package-model')

login(token=HF_TOKEN)

# ── 1. Load Data from Hugging Face ────────────────────────────────────────────
print('Loading train/test data from Hugging Face...')
train_path = hf_hub_download(repo_id=HF_DATASET_REPO, filename='train.csv', repo_type='dataset')
test_path  = hf_hub_download(repo_id=HF_DATASET_REPO, filename='test.csv',  repo_type='dataset')

train_df = pd.read_csv(train_path)
test_df  = pd.read_csv(test_path)

X_train = train_df.drop(columns=['ProdTaken'])
y_train = train_df['ProdTaken']
X_test  = test_df.drop(columns=['ProdTaken'])
y_test  = test_df['ProdTaken']

print(f'Train: {X_train.shape}  |  Test: {X_test.shape}')

# ── 2. Define Preprocessing ───────────────────────────────────────────────────
CAT_FEATURES = ['TypeofContact', 'Occupation', 'Gender', 'ProductPitched',
                'MaritalStatus', 'Designation']
NUM_FEATURES = [c for c in X_train.columns if c not in CAT_FEATURES]

preprocessor = ColumnTransformer([
    ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), CAT_FEATURES),
    ('num', 'passthrough', NUM_FEATURES)
], remainder='drop')

# ── 3. Define Models and Hyperparameter Grids ─────────────────────────────────
MODELS_PARAMS = {
    'DecisionTree': (
        DecisionTreeClassifier(random_state=42),
        {
            'model__max_depth':        [3, 5, 10, None],
            'model__min_samples_split': [2, 5, 10],
            'model__criterion':         ['gini', 'entropy']
        }
    ),
    'Bagging': (
        BaggingClassifier(random_state=42),
        {
            'model__n_estimators': [10, 50, 100],
            'model__max_samples': [0.5, 0.8, 1.0]
        }
    ),
    'RandomForest': (
        RandomForestClassifier(random_state=42),
        {
            'model__n_estimators': [50, 100, 200],
            'model__max_depth':    [5, 10, None],
            'model__min_samples_split': [2, 5]
        }
    ),
    'AdaBoost': (
        AdaBoostClassifier(random_state=42),
        {
            'model__n_estimators':  [50, 100, 200],
            'model__learning_rate': [0.1, 0.5, 1.0]
        }
    ),
    'GradientBoosting': (
        GradientBoostingClassifier(random_state=42),
        {
            'model__n_estimators':  [50, 100, 200],
            'model__learning_rate': [0.05, 0.1, 0.2],
            'model__max_depth':     [3, 5]
        }
    ),
    'XGBoost': (
        XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0),
        {
            'model__n_estimators':  [50, 100, 200],
            'model__learning_rate': [0.05, 0.1, 0.2],
            'model__max_depth':     [3, 5, 7]
        }
    ),
}

# ── 4. Train, Tune, and Log with MLflow ───────────────────────────────────────
mlflow.set_experiment('Tourism_Package_Prediction')

best_pipeline  = None
best_model_name = ''
best_f1        = 0.0
results        = []

for name, (clf, param_grid) in MODELS_PARAMS.items():
    print(f'\nTuning {name}...')
    with mlflow.start_run(run_name=name):
        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('model', clf)
        ])
        gs = GridSearchCV(pipe, param_grid, cv=5, scoring='f1', n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)

        best_est = gs.best_estimator_
        y_pred   = best_est.predict(X_test)
        y_proba  = best_est.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy':  accuracy_score(y_test, y_pred),
            'f1_score':  f1_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall':    recall_score(y_test, y_pred),
            'roc_auc':   roc_auc_score(y_test, y_proba),
        }

        # Log best hyperparameters (strip 'model__' prefix for readability)
        clean_params = {k.replace('model__', ''): v for k, v in gs.best_params_.items()}
        mlflow.log_params(clean_params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(best_est, name)

        results.append({'Model': name, **metrics, **clean_params})

        print(f'  Best params : {clean_params}')
        print(f'  F1={metrics["f1_score"]:.4f}  AUC={metrics["roc_auc"]:.4f}  Acc={metrics["accuracy"]:.4f}')

        if metrics['f1_score'] > best_f1:
            best_f1         = metrics['f1_score']
            best_pipeline   = best_est
            best_model_name = name

# ── 5. Summary ────────────────────────────────────────────────────────────────
print('\n' + '='*60)
print('MODEL COMPARISON SUMMARY')
print('='*60)
summary_df = pd.DataFrame(results)[['Model', 'accuracy', 'f1_score', 'precision', 'recall', 'roc_auc']]
print(summary_df.sort_values('f1_score', ascending=False).to_string(index=False))
print(f'\nBest Model: {best_model_name}  (F1 = {best_f1:.4f})')

# ── 6. Save and Upload Best Model ─────────────────────────────────────────────
os.makedirs('tourism_project/model_building', exist_ok=True)
model_path = 'tourism_project/model_building/best_model.joblib'
joblib.dump(best_pipeline, model_path)
print(f'Best model saved to: {model_path}')

api = HfApi()
api.create_repo(repo_id=HF_MODEL_REPO, repo_type='model', exist_ok=True)

# Upload model artifact
api.upload_file(
    path_or_fileobj=model_path,
    path_in_repo='best_model.joblib',
    repo_id=HF_MODEL_REPO,
    repo_type='model',
)

# Upload a model card
model_card = f"""---
language: en
tags:
  - tourism
  - classification
  - sklearn
---

# Tourism Wellness Package — Purchase Prediction Model

**Best algorithm:** {best_model_name}  
**F1 Score:** {best_f1:.4f}  

Trained with GridSearchCV over 6 algorithms (Decision Tree, Bagging,
Random Forest, AdaBoost, Gradient Boosting, XGBoost).
"""
with open('tourism_project/model_building/README.md', 'w') as f:
    f.write(model_card)

api.upload_file(
    path_or_fileobj='tourism_project/model_building/README.md',
    path_in_repo='README.md',
    repo_id=HF_MODEL_REPO,
    repo_type='model',
)

print(f'Best model ({best_model_name}) uploaded to: https://huggingface.co/{HF_MODEL_REPO}')
