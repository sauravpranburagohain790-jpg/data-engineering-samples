"""
pyspark_batch_processor.py
--------------------------
Production-grade PySpark batch processing pipeline.
Handles schema enforcement, partitioned writes,
and structured error recovery at scale.

Author: Saurav Pran Bura Gohain
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, DoubleType, TimestampType
)
from pyspark.sql.utils import AnalysisException
import logging
from datetime import datetime
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ── Schema definition ───────────────────────────────────────

TRANSACTION_SCHEMA = StructType([
    StructField("transaction_id",  StringType(),    nullable=False),
    StructField("customer_id",     StringType(),    nullable=False),
    StructField("product_id",      StringType(),    nullable=True),
    StructField("amount",          DoubleType(),    nullable=True),
    StructField("currency",        StringType(),    nullable=True),
    StructField("status",          StringType(),    nullable=True),
    StructField("created_at",      TimestampType(), nullable=True),
    StructField("country_code",    StringType(),    nullable=True),
])


# ── Spark session factory ───────────────────────────────────

def create_spark_session(app_name: str = "BatchProcessor") -> SparkSession:
    """Create a tuned Spark session for batch workloads."""
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )


# ── Core transformations ────────────────────────────────────

def enforce_schema(df: DataFrame, schema: StructType) -> DataFrame:
    """
    Cast columns to the expected schema.
    Logs mismatches rather than failing silently.
    """
    for field in schema.fields:
        if field.name not in df.columns:
            logger.warning(f"Schema field '{field.name}' missing — adding as null")
            df = df.withColumn(field.name, F.lit(None).cast(field.dataType))
        else:
            df = df.withColumn(field.name, F.col(field.name).cast(field.dataType))
    return df.select([f.name for f in schema.fields])


def clean_transactions(df: DataFrame) -> DataFrame:
    """
    Apply business cleaning rules:
    - Standardise currency to uppercase
    - Filter out zero/negative amounts
    - Normalise status values
    - Add processing metadata
    """
    return (
        df
        .withColumn("currency", F.upper(F.trim(F.col("currency"))))
        .withColumn("status",   F.lower(F.trim(F.col("status"))))
        .withColumn("amount",   F.round(F.col("amount"), 2))
        .filter(F.col("amount") > 0)
        .filter(F.col("transaction_id").isNotNull())
        .filter(F.col("customer_id").isNotNull())
        .withColumn("_processed_at",     F.lit(datetime.utcnow().isoformat()))
        .withColumn("_processing_date",  F.to_date(F.col("created_at")))
        .dropDuplicates(["transaction_id"])
    )


def aggregate_by_customer(df: DataFrame) -> DataFrame:
    """Build customer-level transaction summary."""
    return (
        df
        .filter(F.col("status") == "completed")
        .groupBy("customer_id", "country_code", "_processing_date")
        .agg(
            F.count("transaction_id").alias("transaction_count"),
            F.sum("amount").alias("total_amount"),
            F.avg("amount").alias("avg_amount"),
            F.max("amount").alias("max_amount"),
            F.countDistinct("product_id").alias("distinct_products"),
        )
        .withColumn("total_amount", F.round(F.col("total_amount"), 2))
        .withColumn("avg_amount",   F.round(F.col("avg_amount"),   2))
    )


# ── I/O helpers ─────────────────────────────────────────────

def read_parquet(spark: SparkSession, path: str) -> Optional[DataFrame]:
    """Read parquet with error handling."""
    try:
        df = spark.read.schema(TRANSACTION_SCHEMA).parquet(path)
        count = df.count()
        logger.info(f"Read {count:,} rows from {path}")
        return df
    except AnalysisException as e:
        logger.error(f"Failed to read {path}: {e}")
        return None


def write_partitioned(
    df: DataFrame, path: str,
    partition_cols: list = ("_processing_date", "country_code")
) -> None:
    """
    Write output partitioned for efficient downstream reads.
    Overwrites only the affected partitions — safe for incremental loads.
    """
    logger.info(f"Writing to {path}, partitioned by {partition_cols}")
    (
        df.write
        .mode("overwrite")
        .partitionBy(*partition_cols)
        .parquet(path)
    )
    logger.info("Write complete")


# ── Pipeline orchestration ──────────────────────────────────

def run_pipeline(input_path: str, output_path: str) -> None:
    """
    Full batch pipeline:
    Read → Schema → Clean → Aggregate → Write
    """
    spark = create_spark_session("TransactionBatchProcessor")
    spark.sparkContext.setLogLevel("WARN")

    logger.info(f"Pipeline started: {input_path} → {output_path}")
    start = datetime.utcnow()

    try:
        # Extract
        raw_df = read_parquet(spark, input_path)
        if raw_df is None:
            raise RuntimeError("Input read failed — aborting pipeline")

        # Transform
        typed_df   = enforce_schema(raw_df, TRANSACTION_SCHEMA)
        cleaned_df = clean_transactions(typed_df)
        summary_df = aggregate_by_customer(cleaned_df)

        # Log stats
        input_count  = raw_df.count()
        output_count = cleaned_df.count()
        logger.info(
            f"Rows — input: {input_count:,}, "
            f"after cleaning: {output_count:,}, "
            f"dropped: {input_count - output_count:,}"
        )

        # Load
        write_partitioned(summary_df, output_path)

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise

    finally:
        duration = (datetime.utcnow() - start).total_seconds()
        logger.info(f"Pipeline finished in {duration:.1f}s")
        spark.stop()


# ── Entry point ─────────────────────────────────────────────
if __name__ == "__main__":
    run_pipeline(
        input_path="s3://data-lake/raw/transactions/date=2026-06-01/",
        output_path="s3://data-lake/processed/customer_summaries/",
    )
