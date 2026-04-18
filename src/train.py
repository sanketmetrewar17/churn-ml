"""
Training entrypoint.

Usage:
    python -m src.train

After training, view results:
    mlflow ui
    # then open http://localhost:5000
"""
import json
import logging

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR, CATEGORICAL_FEATURES, DATA_PATH, DECISION_THRESHOLD,
    NUMERIC_FEATURES, PARAM_GRIDS, RAW_FEATURES, SEED,
)
from src.features import ChurnFeatureEngineer, build_preprocessor, get_feature_names

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

EXPERIMENT_NAME = 'telco-churn'
TRACKING_URI = f'sqlite:///{ARTIFACTS_DIR.parent / "mlflow.db"}'


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.drop(columns=['customerID'])
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    return df


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_pipelines(scale_pos_weight: float) -> dict[str, Pipeline]:
    preprocessor = build_preprocessor()
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=SEED,
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, class_weight='balanced',
            random_state=SEED, n_jobs=-1,
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200, scale_pos_weight=scale_pos_weight,
            eval_metric='logloss', random_state=SEED, n_jobs=-1, verbosity=0,
        ),
        'LightGBM': LGBMClassifier(
            n_estimators=200, class_weight='balanced',
            random_state=SEED, n_jobs=-1, verbose=-1,
        ),
    }
    return {
        name: Pipeline(steps=[
            ('engineer',     ChurnFeatureEngineer()),
            ('preprocessor', preprocessor),
            ('classifier',   model),
        ])
        for name, model in models.items()
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    return {
        'accuracy':  round(accuracy_score(y, y_pred), 4),
        'roc_auc':   round(roc_auc_score(y, y_prob), 4),
        'f1':        round(f1_score(y, y_pred), 4),
        'precision': round(precision_score(y, y_pred), 4),
        'recall':    round(recall_score(y, y_pred), 4),
    }


# ---------------------------------------------------------------------------
# MLflow helpers
# ---------------------------------------------------------------------------

def _log_baseline_run(
    name: str,
    pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> tuple[float, dict]:
    """Fit one model, log a baseline MLflow run, return (cv_roc_auc, test_metrics)."""
    with mlflow.start_run(run_name=name):
        mlflow.set_tag('model_type', name)
        mlflow.set_tag('stage', 'baseline')
        mlflow.log_param('seed', SEED)

        # Cross-validation
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1,
        )
        mlflow.log_metrics({
            'cv_roc_auc_mean': round(cv_scores.mean(), 4),
            'cv_roc_auc_std':  round(cv_scores.std(), 4),
        })

        # Fit on full train, evaluate on test
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        mlflow.log_metrics({f'test_{k}': v for k, v in metrics.items()})

        log.info('  %-22s  CV %.4f +/- %.4f  |  test ROC-AUC %.4f',
                 name, cv_scores.mean(), cv_scores.std(), metrics['roc_auc'])

    return cv_scores.mean(), metrics


def _log_tuned_run(
    name: str,
    pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metadata: dict,
) -> tuple[Pipeline, dict]:
    """Tune one model, log a tuned MLflow run, return (best_estimator, test_metrics)."""
    with mlflow.start_run(run_name=f'{name} (tuned)'):
        mlflow.set_tag('model_type', name)
        mlflow.set_tag('stage', 'tuned')

        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=PARAM_GRIDS[name],
            n_iter=40,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
            scoring='roc_auc',
            n_jobs=-1,
            random_state=SEED,
            refit=True,
            verbose=0,
        )
        search.fit(X_train, y_train)

        best_params = {
            k.replace('classifier__', ''): v
            for k, v in search.best_params_.items()
        }
        mlflow.log_params(best_params)
        mlflow.log_metric('cv_roc_auc_best', round(search.best_score_, 4))

        tuned_pipeline = search.best_estimator_
        metrics = evaluate(tuned_pipeline, X_test, y_test)
        mlflow.log_metrics({f'test_{k}': v for k, v in metrics.items()})

        # Log the sklearn model (includes ChurnFeatureEngineer + preprocessor + classifier)
        mlflow.sklearn.log_model(
            tuned_pipeline,
            name='model',
            input_example=X_test.iloc[:3],
        )

        # Log metadata JSON as an artifact
        meta_path = ARTIFACTS_DIR / 'model_metadata.json'
        metadata.update({
            'best_params': best_params,
            'test_roc_auc': metrics['roc_auc'],
            'test_f1': metrics['f1'],
        })
        with open(meta_path, 'w') as fh:
            json.dump(metadata, fh, indent=2)
        mlflow.log_artifact(str(meta_path))

        log.info('Tuned %s: CV best %.4f  |  test ROC-AUC %.4f',
                 name, search.best_score_, metrics['roc_auc'])
        log.info('Best params: %s', best_params)

    return tuned_pipeline, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(SEED)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # ── Load & split ──────────────────────────────────────────────────────
    log.info('Loading data from %s', DATA_PATH)
    df = load_data()
    X = df[RAW_FEATURES]
    y = df['Churn']
    log.info('Dataset: %d rows, churn rate %.1f%%', len(df), y.mean() * 100)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y,
    )
    log.info('Train: %d  |  Test: %d', len(X_train), len(X_test))

    # ── Baseline runs (one MLflow run per model) ──────────────────────────
    scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
    pipelines = build_pipelines(scale_pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    log.info('Running baseline comparison (logged to MLflow experiment: %s)', EXPERIMENT_NAME)
    cv_scores, test_results = {}, {}
    for name, pipe in pipelines.items():
        cv_scores[name], test_results[name] = _log_baseline_run(
            name, pipe, X_train, y_train, X_test, y_test, cv,
        )

    # ── Pick best by test ROC-AUC ─────────────────────────────────────────
    best_name = max(test_results, key=lambda n: test_results[n]['roc_auc'])
    log.info('Best model: %s  (test ROC-AUC = %.4f)',
             best_name, test_results[best_name]['roc_auc'])

    # ── Tune best model (one more MLflow run) ────────────────────────────
    log.info('Tuning %s (40 iter x 5-fold)...', best_name)
    metadata = {
        'model_name':           best_name,
        'input_features':       RAW_FEATURES,
        'numeric_features':     NUMERIC_FEATURES,
        'categorical_features': CATEGORICAL_FEATURES,
        'decision_threshold':   DECISION_THRESHOLD,
    }
    tuned_pipeline, tuned_metrics = _log_tuned_run(
        best_name, pipelines[best_name],
        X_train, y_train, X_test, y_test,
        metadata,
    )

    # ── Save pipeline locally as well ─────────────────────────────────────
    model_path = ARTIFACTS_DIR / 'churn_model.pkl'
    joblib.dump(tuned_pipeline, model_path)
    log.info('Pipeline saved -> %s', model_path)

    # ── Feature importance ────────────────────────────────────────────────
    feature_names = get_feature_names(tuned_pipeline.named_steps['preprocessor'])
    classifier = tuned_pipeline.named_steps['classifier']
    if hasattr(classifier, 'feature_importances_'):
        importances = classifier.feature_importances_
    elif hasattr(classifier, 'coef_'):
        importances = np.abs(classifier.coef_[0])
    else:
        importances = None

    if importances is not None:
        feat_imp = (
            pd.DataFrame({'feature': feature_names, 'importance': importances})
            .sort_values('importance', ascending=False)
        )
        log.info('Top 10 features:\n%s', feat_imp.head(10).to_string(index=False))

    log.info('Done. Run `mlflow ui` to explore results.')
    return tuned_pipeline, tuned_metrics


if __name__ == '__main__':
    main()
