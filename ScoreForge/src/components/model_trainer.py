import os
import pickle
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

from src.components.data_ingestion import ingest_data
from src.components.data_transformation import transform_data, SUBJECTS

MODELS = {
    'Linear Regression':    LinearRegression(),
    'Ridge':                Ridge(alpha=1.0),
    'Decision Tree':        DecisionTreeRegressor(random_state=42),
    'Random Forest':        RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting':    GradientBoostingRegressor(n_estimators=100, random_state=42),
}


def train_models():
    print('=== Data Ingestion ===')
    train_path, test_path = ingest_data()

    print('\n=== Data Transformation ===')
    X_train, X_test, y_train, y_test = transform_data(train_path, test_path)

    print('\n=== Model Training ===')
    os.makedirs('artifacts', exist_ok=True)

    report = {}
    for subject in SUBJECTS:
        if subject not in y_train:
            print(f'  Skipping {subject} (no target column)')
            continue

        best_score = -999
        best_model = None
        best_name  = ''

        for name, model in MODELS.items():
            m = type(model)(**model.get_params())  # fresh copy
            m.fit(X_train, y_train[subject])
            preds = m.predict(X_test)
            r2 = r2_score(y_test[subject], preds)
            if r2 > best_score:
                best_score = r2
                best_model = m
                best_name  = name

        model_path = os.path.join('artifacts', f'model_{subject}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(best_model, f)

        report[subject] = {'model': best_name, 'r2': round(best_score, 4)}
        print(f'  {subject:12s} -> {best_name:25s}  R2={best_score:.4f}')

    print('\n=== Training Complete ===')
    for subj, info in report.items():
        print(f'  {subj}: {info["model"]} (R²={info["r2"]})')

    return report


if __name__ == '__main__':
    train_models()
