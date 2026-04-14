import os
import pickle
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

PREPROCESSOR_PATH = os.path.join('artifacts', 'preprocessor.pkl')

NUMERICAL_FEATURES   = ['study_hours']
CATEGORICAL_FEATURES = ['gender', 'race_ethnicity', 'parental_level_of_education',
                         'lunch', 'test_preparation_course']

SUBJECTS = ['math', 'chemistry', 'physics', 'english', 'linux', 'python']
TARGET_COLS = [f'{s}_score' for s in SUBJECTS]


def build_preprocessor():
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, NUMERICAL_FEATURES),
        ('cat', cat_pipeline, CATEGORICAL_FEATURES),
    ])
    return preprocessor


def get_feature_target(df):
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = {s: df[f'{s}_score'].values for s in SUBJECTS if f'{s}_score' in df.columns}
    return X, y


def transform_data(train_path, test_path):
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    X_train, y_train = get_feature_target(train_df)
    X_test,  y_test  = get_feature_target(test_df)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t  = preprocessor.transform(X_test)

    os.makedirs('artifacts', exist_ok=True)
    with open(PREPROCESSOR_PATH, 'wb') as f:
        pickle.dump(preprocessor, f)

    print(f'Preprocessor saved to {PREPROCESSOR_PATH}')
    return X_train_t, X_test_t, y_train, y_test


if __name__ == '__main__':
    transform_data('artifacts/train.csv', 'artifacts/test.csv')
