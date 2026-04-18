from pathlib import Path

SEED = 42
DATA_PATH = Path('WA_Fn-UseC_-Telco-Customer-Churn.csv')
ARTIFACTS_DIR = Path('artifacts')

RAW_FEATURES = [
    'SeniorCitizen', 'gender', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
    'MonthlyCharges', 'TotalCharges',
]

# Features available after ChurnFeatureEngineer runs inside the pipeline
NUMERIC_FEATURES = [
    'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
    'monthly_per_tenure', 'num_services', 'has_bundle',
]

CATEGORICAL_FEATURES = [
    'gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
    'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
    'PaperlessBilling', 'PaymentMethod', 'tenure_group',
]

DECISION_THRESHOLD = 0.5

PARAM_GRIDS = {
    'Logistic Regression': {
        'classifier__C':       [0.001, 0.01, 0.1, 1, 10, 100],
        'classifier__solver':  ['lbfgs', 'saga'],
        'classifier__penalty': ['l2'],
    },
    'Random Forest': {
        'classifier__n_estimators':      [100, 200, 300, 500],
        'classifier__max_depth':         [None, 5, 10, 15, 20],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf':  [1, 2, 4],
        'classifier__max_features':      ['sqrt', 'log2'],
    },
    'XGBoost': {
        'classifier__n_estimators':     [100, 200, 300],
        'classifier__max_depth':        [3, 4, 5, 6],
        'classifier__learning_rate':    [0.01, 0.05, 0.1, 0.2],
        'classifier__subsample':        [0.7, 0.8, 0.9, 1.0],
        'classifier__colsample_bytree': [0.6, 0.8, 1.0],
        'classifier__gamma':            [0, 0.1, 0.2],
    },
    'LightGBM': {
        'classifier__n_estimators':     [100, 200, 300],
        'classifier__max_depth':        [-1, 5, 10, 15],
        'classifier__learning_rate':    [0.01, 0.05, 0.1, 0.2],
        'classifier__num_leaves':       [31, 50, 70, 100],
        'classifier__subsample':        [0.7, 0.8, 0.9, 1.0],
        'classifier__colsample_bytree': [0.6, 0.8, 1.0],
    },
}
