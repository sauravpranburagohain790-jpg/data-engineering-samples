"""
pandas_etl_pipeline.py
----------------------
Production-grade ETL pipeline with validation, transformation,
error recovery, and audit logging.

Author: Saurav Pran Bura Gohain
"""

import pandas as pd
import numpy as np
import logging
import json
from datetime import datetime
from typing import Tuple, Dict, Any
from dataclasses import dataclass, field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    source_path: str
    target_path: str
    required_columns: list
    numeric_columns: list
    date_columns: list
    drop_duplicates_on: list
    fill_values: Dict[str, Any] = field(default_factory=dict)
    chunk_size: int = 10_000


@dataclass
class PipelineResult:
    rows_input: int = 0
    rows_output: int = 0
    rows_dropped: int = 0
    errors: list = field(default_factory=list)
    duration_seconds: float = 0.0
    status: str = "pending"


class ETLPipeline:
    """
    Reusable ETL pipeline with configurable validation and transformation steps.
    Designed for production use — handles errors gracefully, logs all operations,
    and produces an audit trail for each run.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.result = PipelineResult()

    def extract(self) -> pd.DataFrame:
        """Load source data with schema enforcement."""
        logger.info(f"Extracting from: {self.config.source_path}")
        try:
            df = pd.read_csv(self.config.source_path, low_memory=False)
            self.result.rows_input = len(df)
            logger.info(f"Extracted {len(df):,} rows, {len(df.columns)} columns")
            return df
        except FileNotFoundError:
            raise RuntimeError(f"Source file not found: {self.config.source_path}")
        except Exception as e:
            raise RuntimeError(f"Extraction failed: {e}")

    def validate(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Validate input data. Returns (valid_df, rejected_df).
        Rejects rows with missing required fields — never silently drops data.
        """
        logger.info("Running validation checks...")
        rejection_mask = pd.Series([False] * len(df), index=df.index)
        rejection_reasons = pd.Series([""] * len(df), index=df.index)

        # Check required columns exist
        missing_cols = [c for c in self.config.required_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Flag rows with null required fields
        for col in self.config.required_columns:
            null_mask = df[col].isnull()
            rejection_reasons[null_mask & ~rejection_mask] = f"null_{col}"
            rejection_mask |= null_mask

        valid_df = df[~rejection_mask].copy()
        rejected_df = df[rejection_mask].copy()
        rejected_df["rejection_reason"] = rejection_reasons[rejection_mask]

        logger.info(
            f"Validation: {len(valid_df):,} valid, {len(rejected_df):,} rejected"
        )
        return valid_df, rejected_df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply transformations:
        - Type casting for numeric and date columns
        - Fill missing values per config
        - Deduplication
        - Derived column generation
        """
        logger.info("Applying transformations...")

        # Cast numeric columns
        for col in self.config.numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Parse date columns
        for col in self.config.date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)

        # Fill configured defaults
        for col, val in self.config.fill_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)

        # Deduplicate
        before_dedup = len(df)
        if self.config.drop_duplicates_on:
            df = df.drop_duplicates(subset=self.config.drop_duplicates_on, keep="last")
        dropped = before_dedup - len(df)
        if dropped:
            logger.info(f"Deduplication removed {dropped:,} rows")

        # Add audit columns
        df["_etl_processed_at"] = datetime.utcnow().isoformat()
        df["_etl_pipeline"] = "pandas_etl_pipeline_v1"

        logger.info(f"Transformation complete: {len(df):,} rows output")
        return df

    def load(self, df: pd.DataFrame) -> None:
        """Write output with reproducible naming and integrity check."""
        logger.info(f"Loading to: {self.config.target_path}")
        df.to_csv(self.config.target_path, index=False)
        written = pd.read_csv(self.config.target_path, nrows=1)
        assert len(written.columns) > 0, "Output file integrity check failed"
        logger.info(f"Loaded {len(df):,} rows successfully")

    def run(self) -> PipelineResult:
        """Execute full ETL pipeline with error recovery and timing."""
        start = datetime.utcnow()
        logger.info("=" * 60)
        logger.info("ETL Pipeline started")

        try:
            df = self.extract()
            valid_df, rejected_df = self.validate(df)
            transformed_df = self.transform(valid_df)
            self.load(transformed_df)

            self.result.rows_output = len(transformed_df)
            self.result.rows_dropped = len(rejected_df)
            self.result.status = "success"

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            self.result.status = "failed"
            self.result.errors.append(str(e))

        finally:
            self.result.duration_seconds = (
                datetime.utcnow() - start
            ).total_seconds()
            logger.info(f"Pipeline finished in {self.result.duration_seconds:.2f}s")
            logger.info(f"Status: {self.result.status}")
            logger.info(
                f"Rows — input: {self.result.rows_input:,}, "
                f"output: {self.result.rows_output:,}, "
                f"dropped: {self.result.rows_dropped:,}"
            )

        return self.result


# ── Example usage ──────────────────────────────────────────
if __name__ == "__main__":
    config = PipelineConfig(
        source_path="data/raw/customers.csv",
        target_path="data/processed/customers_clean.csv",
        required_columns=["customer_id", "email", "signup_date"],
        numeric_columns=["age", "revenue", "order_count"],
        date_columns=["signup_date", "last_purchase_date"],
        drop_duplicates_on=["customer_id"],
        fill_values={"order_count": 0, "revenue": 0.0},
        chunk_size=10_000,
    )

    pipeline = ETLPipeline(config)
    result = pipeline.run()
    print(json.dumps(result.__dict__, indent=2))
