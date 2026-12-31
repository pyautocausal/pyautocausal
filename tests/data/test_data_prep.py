"""Tests for the unified schema-driven ``pyautocausal.data`` package."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pyautocausal.core import DatasetSchema, TreatmentKind
from pyautocausal.data import (
    AutoCleaner,
    CastTypesStep,
    CausalDesignStep,
    ConvertCategoricalsStep,
    DataPrepPipeline,
    DataStep,
    DataValidationError,
    DropDuplicatesStep,
    MissingDataStep,
    RequireColumnsStep,
    StandardizeTimeStep,
    TreatmentCheckStep,
)


def _panel_df() -> pd.DataFrame:
    rows = []
    for unit in ["u1", "u2", "u3", "u4"]:
        treated = unit in {"u1", "u2"}
        for t in [2019, 2020, 2021, 2022]:
            rows.append(
                {
                    "id_unit": unit,
                    "t": t,
                    "treat": int(treated and t >= 2021),
                    "y": 10.0 + (2.0 if treated and t >= 2021 else 0.0),
                    "x1": 1.5,
                }
            )
    return pd.DataFrame(rows)


def test_require_columns_and_unique_names():
    schema = DatasetSchema(outcome="y", treatment="treat")
    step = RequireColumnsStep()
    df = pd.DataFrame({"y": [1.0, 2.0]})
    with pytest.raises(DataValidationError, match="Missing required columns"):
        step.apply(df, schema)

    dup_cols = pd.DataFrame([[1.0, 0, 2.0]], columns=["y", "treat", "y"])
    with pytest.raises(DataValidationError, match="unique"):
        step.apply(dup_cols, schema)


def test_missing_data_schema_scope_ignores_unrelated_wide_columns():
    schema = DatasetSchema(outcome="y", treatment="treat", controls=("x1",))
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "treat": [0, 1, 0, 1],
            "x1": [0.1, 0.2, 0.3, 0.4],
            "unrelated_sparse_col": [np.nan, np.nan, np.nan, "a"],
        }
    )
    cleaned, meta = MissingDataStep(strategy="reject", scope="schema").apply(df, schema)
    assert len(cleaned) == 4
    assert meta["rows_dropped"] == 0

    with pytest.raises(DataValidationError, match="unrelated_sparse_col"):
        MissingDataStep(strategy="reject", scope="all").apply(df, schema)


def test_missing_data_drop_threshold_reject_and_fill():
    schema = DatasetSchema(outcome="y", treatment="treat")
    df = pd.DataFrame({"y": [1.0, np.nan, 3.0, 4.0, 5.0], "treat": [0, 1, 0, 1, 0]})

    # 20% missing > 10% threshold raises
    with pytest.raises(DataValidationError, match="exceeding threshold"):
        MissingDataStep(strategy="drop_rows", max_missing_fraction=0.1).apply(df, schema)

    # 20% missing <= 25% threshold drops 1 row
    cleaned, meta = MissingDataStep(strategy="drop_rows", max_missing_fraction=0.25).apply(df, schema)
    assert len(cleaned) == 4
    assert meta["rows_dropped"] == 1

    # Explicit fill strategy works without silent zero defaults
    filled, meta_fill = MissingDataStep(
        strategy="fill", max_missing_fraction=0.25, fill_value=99.0
    ).apply(df, schema)
    assert filled["y"].iloc[1] == 99.0
    assert meta_fill["rows_dropped"] == 0


def test_cast_types_rejects_corrupt_or_fractional_ints():
    schema = DatasetSchema(outcome="y", treatment="treat")
    good = pd.DataFrame({"y": ["1.5", "2.5"], "treat": ["0", "1"]})
    cleaned, _ = CastTypesStep({"y": float, "treat": int}).apply(good, schema)
    assert cleaned["treat"].dtype == np.dtype("int64")
    assert cleaned["y"].dtype == np.dtype("float64")

    bad_frac = pd.DataFrame({"y": [1.0, 2.0], "treat": [0.5, 1.0]})
    with pytest.raises(DataValidationError, match="non-integer"):
        CastTypesStep({"treat": int}).apply(bad_frac, schema)

    bad_str = pd.DataFrame({"y": ["abc", "1.0"], "treat": [0, 1]})
    with pytest.raises(DataValidationError, match="safely cast"):
        CastTypesStep({"y": float}).apply(bad_str, schema)


def test_treatment_check_binary_continuous_and_multi_arm():
    bin_schema = DatasetSchema(outcome="y", treatment="treat", treatment_kind=TreatmentKind.BINARY)
    with pytest.raises(DataValidationError, match="invalid binary values"):
        TreatmentCheckStep().apply(pd.DataFrame({"y": [1, 2], "treat": [0, 2]}), bin_schema)

    cont_schema = DatasetSchema(outcome="y", treatment="dose", treatment_kind=TreatmentKind.CONTINUOUS)
    df_cont = pd.DataFrame({"y": [1.0, 2.0, 3.0], "dose": [0.0, 0.5, 1.2]})
    cleaned, meta = TreatmentCheckStep().apply(df_cont, cont_schema)
    assert len(cleaned) == 3
    assert meta["kind"] == "continuous"

    with pytest.raises(DataValidationError, match="at least two distinct"):
        TreatmentCheckStep().apply(pd.DataFrame({"y": [1.0, 2.0], "dose": [1.0, 1.0]}), cont_schema)

    multi_schema = DatasetSchema(outcome="y", treatment="arm", treatment_kind=TreatmentKind.MULTI_ARM)
    cleaned_m, meta_m = TreatmentCheckStep().apply(
        pd.DataFrame({"y": [1.0, 2.0, 3.0], "arm": ["ctrl", "a", "b"]}), multi_schema
    )
    assert len(cleaned_m) == 3
    assert meta_m["columns"]["arm"]["unique_count"] == 3


def test_standardize_time_and_panel_design_checks():
    df = _panel_df()
    schema = DatasetSchema(outcome="y", treatment="treat", unit="id_unit", time="t")
    pipeline = DataPrepPipeline.panel(schema)
    cleaned = pipeline.run(df)

    assert sorted(cleaned["t"].unique().tolist()) == [1, 2, 3, 4]
    assert "time_period_mapping" in cleaned.attrs
    assert len(cleaned.attrs["time_period_mapping"]) == 4
    assert cleaned["id_unit"].dtype == df["id_unit"].dtype  # string unit IDs preserved
    assert pipeline.last_report is not None
    assert pipeline.last_report.passed

    # Duplicate unit-time rejected
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="Duplicate unit-time"):
        DataPrepPipeline.panel(schema).run(dup)

    # Reversal rejected when require_absorbing_treatment=True
    rev = df.copy()
    rev.loc[(rev["id_unit"] == "u1") & (rev["t"] == 2022), "treat"] = 0
    with pytest.raises(DataValidationError, match="reversals"):
        DataPrepPipeline.panel(schema).run(rev)

    # Reversal allowed when require_absorbing_treatment=False
    cleaned_non_absorbing = DataPrepPipeline.panel(
        schema, require_absorbing_treatment=False
    ).run(rev)
    assert len(cleaned_non_absorbing) == len(rev)


def test_custom_data_step_extensibility():
    class TrimOutcomeStep:
        name = "trim_outcome"

        def apply(self, df: pd.DataFrame, schema: DatasetSchema):
            kept = df[df[schema.outcome] < 100.0]
            return kept, {"trimmed": len(df) - len(kept)}

    assert isinstance(TrimOutcomeStep(), DataStep)
    schema = DatasetSchema(outcome="y", treatment="treat")
    df = pd.DataFrame({"y": [1.0, 2.0, 500.0, 3.0], "treat": [0, 1, 1, 0]})
    pipeline = DataPrepPipeline.cross_sectional(schema).add_step(TrimOutcomeStep())
    cleaned = pipeline.run(df)
    assert len(cleaned) == 3
    assert cleaned.attrs["cleaning_metadata"][-1]["rows_dropped"] == 1


def test_autocleaner_facade_and_auxiliary_steps():
    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 1.0],
            "treat": [0, 1, 0, 1, 0],
            "region": ["west", "east", "west", "east", "west"],
        }
    )
    cleaner = (
        AutoCleaner()
        .check_required_columns(["y", "treat"])
        .drop_duplicates()
        .infer_and_convert_categoricals(max_cardinality_ratio=0.6)
        .check_causal_design()
    )
    cleaned = cleaner.clean(df)
    assert len(cleaned) == 4
    assert str(cleaned["region"].dtype) == "category"
    assert cleaner.metadata is not None
    assert cleaner.metadata["rows_dropped"] == 1


def test_data_prep_numeric_string_times_custom_treatment_value_and_fill_validation():
    # MissingDataStep(strategy="fill") must reject fill_value=None
    with pytest.raises(ValueError, match="fill_value"):
        MissingDataStep(strategy="fill")

    # Numeric strings like ["1", "2", "2020"] must parse uniformly as numbers, not mixed int/Timestamp
    schema_num = DatasetSchema(outcome="y", treatment="treat", unit="id_unit", time="t")
    df_num_str = pd.DataFrame(
        {
            "id_unit": [1, 1, 1, 2, 2, 2],
            "t": ["1", "2", "2020", "1", "2", "2020"],
            "treat": [0, 0, 1, 0, 0, 0],
            "y": [1.0, 2.0, 4.0, 1.0, 2.0, 3.0],
        }
    )
    cleaned_num = DataPrepPipeline.panel(schema_num).run(df_num_str)
    assert sorted(cleaned_num["t"].unique().tolist()) == [1, 2, 3]

    # Custom string treatment_value must work end-to-end through panel pipeline
    schema_str = DatasetSchema(
        outcome="y",
        treatment="arm",
        unit="id_unit",
        time="t",
        treatment_value="treated",
    )
    df_str_treat = pd.DataFrame(
        {
            "id_unit": [1, 1, 1, 2, 2, 2],
            "t": [2019, 2020, 2021, 2019, 2020, 2021],
            "arm": ["control", "control", "treated", "control", "control", "control"],
            "y": [1.0, 2.0, 5.0, 1.0, 2.0, 3.0],
        }
    )
    cleaned_str = DataPrepPipeline.panel(schema_str).run(df_str_treat)
    assert len(cleaned_str) == 6
    assert sorted(cleaned_str["t"].unique().tolist()) == [1, 2, 3]

    # Failed pipeline populates last_report with rows_before and issues
    bad_df = df_num_str.copy()
    bad_df["y"] = [1.0, float("inf"), 3.0, 1.0, 2.0, 3.0]
    pipe = DataPrepPipeline.panel(schema_num)
    with pytest.raises(DataValidationError) as exc_info:
        pipe.run(bad_df)
    assert pipe.last_report is not None
    assert pipe.last_report.rows_before == 6
    assert exc_info.value.report is pipe.last_report
