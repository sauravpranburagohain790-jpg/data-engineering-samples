"""
ml_feature_pipeline.py
----------------------
Reusable feature engineering pipeline for ML model training.
Handles categorical encoding, numerical scaling,
feature selection, and train/test splitting with
full reproducibility support.

Author: Saurav Pran Bura Gohain
"""

import pandas as pd
import numpy as np
import logging
import json
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class FeaturePipelineConfig:
    target_column: str
    numeric_features: List[str]
    categorical_features: List[str]
    drop_columns: List[str] = field(default_factory=list)
    test_size: float = 0.2
    random_state: int = 42
    top_k_features: Optional[int] = None       # None = keep all
    impute_numeric_strategy: str = "median"
    impute_categorical_strategy: str = "most_frequent"


@dataclass
class FeaturePipelineOutput:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: List[str]
    pipeline: ColumnTransformer
    config: FeaturePipelineConfig
    metadata: Dict = field(default_factory=dict)


class FeatureEngineeringPipeline:
    """
    Reproducible ML feature pipeline with:
    - Automatic imputation (configurable strategy)
    - Numerical scaling (StandardScaler)
    - Categorical encoding (OneHot)
    - Optional feature selection (SelectKBest)
    - Train/test split with stratification
    - Serialisable pipeline for inference reuse
    """

    def __init__(self, config: FeaturePipelineConfig):
        self.config = config
        self._pipeline: Optional[ColumnTransformer] = None

    def _build_preprocessor(self) -> ColumnTransformer:
        """Build sklearn ColumnTransformer for numeric + categorical features."""
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy=self.config.impute_numeric_strategy)),
            ("scaler",  StandardScaler()),
        ])

        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy=self.config.impute_categorical_strategy)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        return ColumnTransformer(transformers=[
            ("num", numeric_transformer,  self.config.numeric_features),
            ("cat", categorical_transformer, self.config.categorical_features),
        ], remainder="drop")

    def _get_feature_names(self, preprocessor: ColumnTransformer) -> List[str]:
        """Extract output feature names after transformation."""
        numeric_names = self.config.numeric_features

        cat_encoder = preprocessor.named_transformers_["cat"]["encoder"]
        categorical_names = list(cat_encoder.get_feature_names_out(
            self.config.categorical_features
        ))

        return numeric_names + categorical_names

    def fit_transform(self, df: pd.DataFrame) -> FeaturePipelineOutput:
        """
        Full pipeline execution:
        1. Drop irrelevant columns
        2. Split features and target
        3. Train/test split
        4. Fit preprocessor on train, transform both splits
        5. Optional feature selection
        6. Return structured output
        """
        logger.info(f"Starting feature pipeline. Input shape: {df.shape}")
        start = datetime.utcnow()

        # Drop configured columns
        df = df.drop(columns=self.config.drop_columns, errors="ignore")

        # Separate features and target
        if self.config.target_column not in df.columns:
            raise ValueError(f"Target column '{self.config.target_column}' not found")

        X = df.drop(columns=[self.config.target_column])
        y = df[self.config.target_column]

        logger.info(
            f"Features: {len(self.config.numeric_features)} numeric, "
            f"{len(self.config.categorical_features)} categorical"
        )
        logger.info(f"Target distribution:\n{y.value_counts()}")

        # Train/test split with stratification (for classification)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y if y.nunique() < 20 else None,
        )
        logger.info(
            f"Split: train={len(X_train):,}, test={len(X_test):,} "
            f"({self.config.test_size*100:.0f}% test)"
        )

        # Fit preprocessor on train only — no data leakage
        preprocessor = self._build_preprocessor()
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed  = preprocessor.transform(X_test)

        self._pipeline = preprocessor
        feature_names = self._get_feature_names(preprocessor)

        # Optional feature selection
        if self.config.top_k_features:
            selector = SelectKBest(f_classif, k=self.config.top_k_features)
            X_train_transformed = selector.fit_transform(X_train_transformed, y_train)
            X_test_transformed  = selector.transform(X_test_transformed)
            feature_names = [
                feature_names[i] for i in selector.get_support(indices=True)
            ]
            logger.info(
                f"Feature selection: kept {len(feature_names)} "
                f"of {len(self._get_feature_names(preprocessor))} features"
            )

        X_train_df = pd.DataFrame(X_train_transformed, columns=feature_names)
        X_test_df  = pd.DataFrame(X_test_transformed,  columns=feature_names)

        duration = (datetime.utcnow() - start).total_seconds()
        logger.info(
            f"Pipeline complete in {duration:.2f}s. "
            f"Output shape: train={X_train_df.shape}, test={X_test_df.shape}"
        )

        return FeaturePipelineOutput(
            X_train=X_train_df,
            X_test=X_test_df,
            y_train=y_train.reset_index(drop=True),
            y_test=y_test.reset_index(drop=True),
            feature_names=feature_names,
            pipeline=preprocessor,
            config=self.config,
            metadata={
                "run_timestamp": datetime.utcnow().isoformat(),
                "input_rows": len(df),
                "input_cols": len(df.columns),
                "output_features": len(feature_names),
                "duration_seconds": duration,
            }
        )

    def save_pipeline(self, output: FeaturePipelineOutput, path: str) -> None:
        """Serialise fitted pipeline for reuse at inference time."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(output.pipeline, f)
        logger.info(f"Pipeline saved to: {path}")

    @staticmethod
    def load_pipeline(path: str) -> ColumnTransformer:
        """Load serialised pipeline for inference."""
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        logger.info(f"Pipeline loaded from: {path}")
        return pipeline


# ── Example usage ───────────────────────────────────────────
if __name__ == "__main__":
    # Synthetic dataset
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        "customer_id":    range(n),
        "age":            np.random.randint(18, 80, n).astype(float),
        "income":         np.random.normal(60000, 20000, n),
        "tenure_months":  np.random.randint(1, 120, n).astype(float),
        "num_products":   np.random.randint(1, 10, n).astype(float),
        "region":         np.random.choice(["North", "South", "East", "West"], n),
        "segment":        np.random.choice(["SMB", "Enterprise", "Consumer"], n),
        "churn":          np.random.choice([0, 1], n, p=[0.8, 0.2]),
    })
    # Introduce some missing values
    df.loc[np.random.choice(n, 50), "income"] = np.nan
    df.loc[np.random.choice(n, 30), "region"] = np.nan

    config = FeaturePipelineConfig(
        target_column="churn",
        numeric_features=["age", "income", "tenure_months", "num_products"],
        categorical_features=["region", "segment"],
        drop_columns=["customer_id"],
        test_size=0.2,
        random_state=42,
        top_k_features=5,
    )

    pipeline = FeatureEngineeringPipeline(config)
    output = pipeline.fit_transform(df)

    print(f"\nTraining set shape: {output.X_train.shape}")
    print(f"Test set shape:     {output.X_test.shape}")
    print(f"Selected features:  {output.feature_names}")
    print(f"\nMetadata:\n{json.dumps(output.metadata, indent=2)}")
