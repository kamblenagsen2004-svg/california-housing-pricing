"""Model training, leak-free preprocessing pipeline, evaluation, and artifact export."""

from typing import Dict, List

import joblib
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_PATH, MODELS_DIR, RANDOM_STATE
from src.data_prep import prepare_datasets


def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """Construct a leak-free ColumnTransformer for numerical and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def get_candidate_models(random_state: int = RANDOM_STATE) -> Dict[str, RegressorMixin]:
    """Instantiate candidate regression estimators."""
    return {
        "Ridge": Ridge(alpha=1.0, random_state=random_state),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=random_state,
        ),
    }


def train_and_evaluate() -> None:
    """Train candidate pipelines, compare test metrics, and persist the best pipeline."""
    X_train, X_test, y_train, y_test, num_cols, cat_cols = prepare_datasets()
    candidates = get_candidate_models(random_state=RANDOM_STATE)

    results = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        print(f"Training {model_name}...")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                ("regressor", estimator),
            ]
        )

        # Fit preprocessing + model strictly on training data
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        results.append(
            {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            }
        )
        trained_pipelines[model_name] = pipeline

    results_df = pd.DataFrame(results).sort_values(by="RMSE", ascending=True)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON ON TEST SET (Sorted by RMSE)")
    print("=" * 60)
    print(
        results_df.to_string(
            index=False,
            formatters={
                "MAE": "{:,.4f}".format,
                "RMSE": "{:,.4f}".format,
                "R2": "{:.4f}".format,
            },
        )
    )
    print("=" * 60 + "\n")

    best_model_name = str(results_df.iloc[0]["Model"])
    best_pipeline = trained_pipelines[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Best model '{best_model_name}' saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_evaluate()