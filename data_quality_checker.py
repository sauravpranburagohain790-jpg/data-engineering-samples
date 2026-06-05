"""
data_quality_checker.py
-----------------------
Configurable data quality validation framework.
Supports rule-based checks, custom validators, and
structured JSON reports for downstream alerting.

Author: Saurav Pran Bura Gohain
"""

import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime
from typing import Callable, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class Severity(str, Enum):
    CRITICAL = "critical"   # Pipeline must halt
    WARNING  = "warning"    # Log and continue
    INFO     = "info"       # Informational only


@dataclass
class QualityRule:
    name: str
    description: str
    severity: Severity
    check_fn: Callable[[pd.DataFrame], pd.Series]  # Returns boolean mask of passing rows
    threshold: float = 1.0  # Minimum pass rate (0.0-1.0)


@dataclass
class RuleResult:
    rule_name: str
    severity: str
    total_rows: int
    passed_rows: int
    failed_rows: int
    pass_rate: float
    threshold: float
    passed: bool
    sample_failures: list = field(default_factory=list)


@dataclass
class QualityReport:
    dataset: str
    run_timestamp: str
    total_rows: int
    rules_passed: int
    rules_failed: int
    overall_status: str
    results: List[RuleResult] = field(default_factory=list)


class DataQualityChecker:
    """
    Reusable, configurable data quality framework.

    Usage:
        checker = DataQualityChecker(df, dataset_name="orders")
        checker.add_rule(QualityRule(...))
        report = checker.run()
    """

    def __init__(self, df: pd.DataFrame, dataset_name: str = "dataset"):
        self.df = df
        self.dataset_name = dataset_name
        self.rules: List[QualityRule] = []
        self._results: List[RuleResult] = []

    def add_rule(self, rule: QualityRule) -> "DataQualityChecker":
        """Fluent interface — chain multiple add_rule calls."""
        self.rules.append(rule)
        return self

    def _evaluate_rule(self, rule: QualityRule) -> RuleResult:
        """Evaluate a single rule and capture sample failures."""
        try:
            pass_mask = rule.check_fn(self.df)
            fail_mask = ~pass_mask
            total = len(self.df)
            passed = int(pass_mask.sum())
            failed = int(fail_mask.sum())
            pass_rate = passed / total if total > 0 else 0.0
            threshold_met = pass_rate >= rule.threshold

            # Capture up to 3 sample failure rows for debugging
            sample_failures = []
            if failed > 0:
                sample_df = self.df[fail_mask].head(3)
                sample_failures = sample_df.to_dict(orient="records")

            return RuleResult(
                rule_name=rule.name,
                severity=rule.severity.value,
                total_rows=total,
                passed_rows=passed,
                failed_rows=failed,
                pass_rate=round(pass_rate, 4),
                threshold=rule.threshold,
                passed=threshold_met,
                sample_failures=sample_failures,
            )
        except Exception as e:
            logger.error(f"Rule '{rule.name}' evaluation error: {e}")
            return RuleResult(
                rule_name=rule.name,
                severity=rule.severity.value,
                total_rows=len(self.df),
                passed_rows=0,
                failed_rows=len(self.df),
                pass_rate=0.0,
                threshold=rule.threshold,
                passed=False,
                sample_failures=[{"error": str(e)}],
            )

    def run(self) -> QualityReport:
        """Run all rules and produce a structured quality report."""
        logger.info(f"Running {len(self.rules)} quality checks on '{self.dataset_name}'")
        self._results = [self._evaluate_rule(rule) for rule in self.rules]

        critical_failures = [
            r for r in self._results
            if not r.passed and r.severity == Severity.WARNING.value
        ]
        hard_failures = [
            r for r in self._results
            if not r.passed and r.severity == Severity.CRITICAL.value
        ]

        if hard_failures:
            status = "FAILED"
        elif critical_failures:
            status = "WARNING"
        else:
            status = "PASSED"

        report = QualityReport(
            dataset=self.dataset_name,
            run_timestamp=datetime.utcnow().isoformat(),
            total_rows=len(self.df),
            rules_passed=sum(1 for r in self._results if r.passed),
            rules_failed=sum(1 for r in self._results if not r.passed),
            overall_status=status,
            results=self._results,
        )

        self._log_report(report)
        return report

    def _log_report(self, report: QualityReport) -> None:
        logger.info(f"Quality check complete — Status: {report.overall_status}")
        for r in report.results:
            icon = "✓" if r.passed else "✗"
            logger.info(
                f"  [{icon}] {r.rule_name}: "
                f"{r.pass_rate*100:.1f}% pass rate "
                f"({r.failed_rows:,} failures) [{r.severity.upper()}]"
            )

    def to_json(self, report: QualityReport) -> str:
        """Serialize report to JSON for alerting systems."""
        def _serialize(obj):
            if hasattr(obj, "__dict__"):
                return obj.__dict__
            return str(obj)
        return json.dumps(report.__dict__, default=_serialize, indent=2)


# ── Built-in rule factories ─────────────────────────────────

def not_null_rule(column: str, severity: Severity = Severity.CRITICAL) -> QualityRule:
    return QualityRule(
        name=f"not_null_{column}",
        description=f"Column '{column}' must not contain nulls",
        severity=severity,
        check_fn=lambda df: df[column].notnull(),
        threshold=1.0,
    )

def unique_rule(column: str, severity: Severity = Severity.CRITICAL) -> QualityRule:
    return QualityRule(
        name=f"unique_{column}",
        description=f"Column '{column}' must be unique",
        severity=severity,
        check_fn=lambda df: ~df[column].duplicated(keep=False),
        threshold=1.0,
    )

def range_rule(
    column: str, min_val: float, max_val: float,
    severity: Severity = Severity.WARNING
) -> QualityRule:
    return QualityRule(
        name=f"range_{column}_{min_val}_{max_val}",
        description=f"Column '{column}' must be between {min_val} and {max_val}",
        severity=severity,
        check_fn=lambda df: df[column].between(min_val, max_val),
        threshold=0.99,
    )

def regex_rule(
    column: str, pattern: str,
    severity: Severity = Severity.WARNING
) -> QualityRule:
    return QualityRule(
        name=f"regex_{column}",
        description=f"Column '{column}' must match pattern: {pattern}",
        severity=severity,
        check_fn=lambda df: df[column].astype(str).str.match(pattern),
        threshold=0.95,
    )


# ── Example usage ───────────────────────────────────────────
if __name__ == "__main__":
    # Sample dataset
    df = pd.DataFrame({
        "customer_id": [1, 2, 2, 4, None],
        "email": ["a@b.com", "c@d.com", "invalid", "e@f.com", "g@h.com"],
        "age": [25, 130, 30, -5, 40],
        "revenue": [100.0, 200.0, None, 50.0, 300.0],
    })

    checker = (
        DataQualityChecker(df, dataset_name="customers")
        .add_rule(not_null_rule("customer_id"))
        .add_rule(not_null_rule("email"))
        .add_rule(unique_rule("customer_id"))
        .add_rule(range_rule("age", 0, 120))
        .add_rule(regex_rule("email", r"^[\w\.-]+@[\w\.-]+\.\w+$"))
        .add_rule(not_null_rule("revenue", severity=Severity.WARNING))
    )

    report = checker.run()
    print(checker.to_json(report))
