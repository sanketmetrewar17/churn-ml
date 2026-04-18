import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise feature engineering. fit() is a no-op — nothing is learned from data."""

    SERVICE_COLS = [
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies',
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # Tenure groups (business intuition: new/mid/loyal customers)
        X['tenure_group'] = pd.cut(
            X['tenure'], bins=[0, 12, 24, 48, 72],
            labels=['0-12mo', '12-24mo', '24-48mo', '48-72mo'],
        )
        # Charge-to-tenure ratio (value density)
        X['monthly_per_tenure'] = X['MonthlyCharges'] / (X['tenure'] + 1)
        # Number of add-on services purchased
        X['num_services'] = X[self.SERVICE_COLS].apply(
            lambda row: (row == 'Yes').sum(), axis=1
        )
        # Has phone + internet bundle
        X['has_bundle'] = (
            (X['PhoneService'] == 'Yes') & (X['InternetService'] != 'No')
        ).astype(int)
        return X


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe',     OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer(transformers=[
        ('num', numeric_transformer,  NUMERIC_FEATURES),
        ('cat', categorical_transformer, CATEGORICAL_FEATURES),
    ])


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    ohe = preprocessor.named_transformers_['cat']['ohe']
    cat_names = ohe.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    return NUMERIC_FEATURES + cat_names
