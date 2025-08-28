"""SPARCS Inpatient Discharge dataset loader & basic profiling utilities.

Assumptions:
- Raw CSV placed under data/Hospital-Inpatient-Discharges-SPARCS/
- Large file; we support optional nrows sampling for faster iteration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Any, Iterable
import pandas as pd

# Default relative path (can be overridden via settings if added there)
DEFAULT_SPARCS_CSV = Path(
    "data/Hospital-Inpatient-Discharges-SPARCS/Hospital_Inpatient_Discharges__SPARCS_De-Identified___2021_20250808.csv"
)
DEFAULT_PARQUET_CACHE = DEFAULT_SPARCS_CSV.with_suffix(".parquet")


def load_sparcs_data(
    data_source: Path | str = DEFAULT_SPARCS_CSV,
    nrows: Optional[int] = None,
    use_parquet_cache: bool = True,
    force_recache: bool = False,
    low_memory: bool = True,
) -> pd.DataFrame:
    """Load SPARCS data with optional Parquet caching.

    Following the standardized convention: load_{project}_data(data_source, nrows, **kwargs)

    Parameters
    ----------
    data_source : Path | str
        Location of the data source (CSV file).
    nrows : Optional[int]
        Limit rows for sampling / faster exploration.
    use_parquet_cache : bool
        If True and a parquet cache exists, load from it (unless force_recache).
    force_recache : bool
        If True, ignore existing parquet and rebuild it from CSV.
    low_memory : bool
        Passed to pandas.read_csv for incremental type inference.
    """
    csv_path = Path(data_source)
    parquet_path = (
        DEFAULT_PARQUET_CACHE
        if csv_path == DEFAULT_SPARCS_CSV
        else csv_path.with_suffix(".parquet")
    )

    if use_parquet_cache and not force_recache and parquet_path.exists() and nrows is None:
        return pd.read_parquet(parquet_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"SPARCS CSV not found at {csv_path}")

    # Use low_memory=False to prevent dtype warnings for SPARCS data
    df = pd.read_csv(csv_path, low_memory=False, nrows=nrows)

    # Basic downcast attempt for numeric columns to save memory
    for col in df.select_dtypes(include=["int", "float"]).columns:
        # Downcast integers
        if pd.api.types.is_integer_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")

    if use_parquet_cache and not force_recache and nrows is None:
        try:
            df.to_parquet(parquet_path, index=False)
        except Exception:
            # Silent fail for environments without pyarrow/fastparquet installed
            pass

    return df


def reduce_memory(df: pd.DataFrame, skip: Iterable[str] | None = None) -> pd.DataFrame:
    """Attempt in-place memory reduction for numeric & object columns.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe to optimize.
    skip : Iterable[str] | None
        Columns to skip optimization.
    """
    skip = set(skip or [])
    for col in df.columns:
        if col in skip:
            continue
        col_data = df[col]
        if pd.api.types.is_integer_dtype(col_data):
            df[col] = pd.to_numeric(col_data, downcast="integer")
        elif pd.api.types.is_float_dtype(col_data):
            df[col] = pd.to_numeric(col_data, downcast="float")
        elif pd.api.types.is_object_dtype(col_data):
            # Convert to categorical if high repetition
            uniq = col_data.nunique(dropna=True)
            if 0 < uniq <= 0.5 * len(col_data):
                df[col] = col_data.astype("category")
    return df


def numeric_target_candidates(df: pd.DataFrame, min_unique: int = 10) -> list[str]:
    """Heuristic list of candidate target columns (numeric, some uniqueness)."""
    out: list[str] = []
    for c in df.select_dtypes(include=["number"]).columns:
        if df[c].nunique(dropna=True) >= min_unique:
            out.append(c)
    return out


def basic_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Return high-level profile information for a DataFrame."""
    info: Dict[str, Any] = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "null_counts": df.isna().sum().to_dict(),
    }
    # Basic numeric stats (count, mean, std, min, 25%, 50%, 75%, max)
    try:
        info["describe_numeric"] = df.select_dtypes(include=["number"]).describe().to_dict()
    except Exception:
        info["describe_numeric"] = {}
    return info


def top_counts(df: pd.DataFrame, column: str, limit: int = 20) -> pd.DataFrame:
    """Return top value counts for a column."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not in DataFrame")
    return (
        df[column]
        .astype(str)
        .value_counts(dropna=False)
        .head(limit)
        .rename_axis(column)
        .reset_index(name="count")
    )


RAW_COLUMN_DESCRIPTIONS: Dict[str, str] = {
    # Official spaced names
    "Hospital Service Area": "Geographic service area grouping used in SPARCS reporting.",
    "Hospital County": "County where the hospital facility is located.",
    "Operating Certificate Number": "State-issued operating certificate number for the facility.",
    "Permanent Facility Id": "Permanent facility identifier (numeric).",
    "Facility Id": "Facility identifier (alias).",
    "Facility Name": "Name of the hospital facility.",
    "Age Group": "Patient age group category (e.g., 0-17, 18-29, etc.).",
    "Zip Code - 3 digits": "First three digits of patient's ZIP code (geographic approximation).",
    "Gender": "Reported patient gender.",
    "Race": "Reported race category.",
    "Ethnicity": "Reported ethnicity category.",
    "Length of Stay": "Number of inpatient days (discharge minus admit + 1).",
    "Type of Admission": "Admission type (e.g., Emergency, Elective).",
    "Patient Disposition": "Status/location of patient at discharge (e.g., Home, SNF).",
    "Discharge Year": "Calendar year of discharge.",
    "CCSR Diagnosis Code": "CCSR principal diagnosis code grouping.",
    "CCSR Diagnosis Description": "Text description of CCSR principal diagnosis grouping.",
    "CCSR Procedure Code": "CCSR principal procedure code grouping.",
    "CCSR Procedure Description": "Text description of CCSR principal procedure grouping.",
    "APR DRG Code": "All Patient Refined Diagnosis Related Group code.",
    "APR DRG Description": "Description of APR DRG grouping.",
    "APR MDC Code": "APR Major Diagnostic Category code.",
    "APR MDC Description": "APR Major Diagnostic Category description.",
    "APR Severity of Illness Code": "APR severity of illness level code (1-4).",
    "APR Severity of Illness Description": "Text label for severity of illness level.",
    "APR Risk of Mortality": "APR risk of mortality level (1-4).",
    "APR Medical Surgical Description": "Classification of case as Medical or Surgical.",
    "Payment Typology 1": "Primary payment typology / expected payer.",
    "Payment Typology 2": "Secondary payment typology / expected payer.",
    "Payment Typology 3": "Tertiary payment typology / expected payer.",
    "Birth Weight": "Birth weight in grams (for newborn cases).",
    "Emergency Department Indicator": "Indicates if care originated in the ED (Y/N).",
    "Total Charges": "Total facility charges for the stay (not costs).",
    "Total Costs": "Estimated facility costs (cost-to-charge adjusted).",
    # Underscore/alternative aliases
    "Health_Service_Area": "Geographic service area grouping used in SPARCS reporting.",
    "Hospital_County": "County where the hospital facility is located.",
    "Operating_Certificate_Number": "State-issued operating certificate number for the facility.",
    "Permanent_Facility_Id": "Permanent facility identifier (numeric).",
    "Facility_Id": "Facility identifier (alias).",
    "Facility_Name": "Name of the hospital facility.",
    "Age_Group": "Patient age group category.",
    "Zip_Code_3_digits": "First three digits of patient's ZIP code.",
    "Length_of_Stay": "Number of inpatient days.",
    "Type_of_Admission": "Admission type.",
    "Patient_Disposition": "Status/location of patient at discharge.",
    "APR_DRG_Description": "APR DRG description.",
    "APR_MDC_Description": "APR Major Diagnostic Category description.",
    "APR_Risk_of_Mortality": "APR risk of mortality level (1-4).",
    "APR_Severity_of_Illness_Description": "Severity of illness description.",
    "APR_Medical_Surgical_Description": "Medical vs Surgical classification.",
    "Payment_Typology_1": "Primary payment typology / expected payer.",
    "Payment_Typology_2": "Secondary payment typology / expected payer.",
    "Payment_Typology_3": "Tertiary payment typology / expected payer.",
    "Total_Charges": "Total facility charges for the stay.",
    "Facility_Total_Costs": "Estimated facility costs.",
}


def _normalize_col_name(name: str) -> str:
    return "".join(ch.lower() for ch in name if ch.isalnum())


_NORMALIZED_DESC = {_normalize_col_name(k): v for k, v in RAW_COLUMN_DESCRIPTIONS.items()}


def get_column_descriptions(columns: list[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for c in columns:
        out[c] = _NORMALIZED_DESC.get(_normalize_col_name(c), "")
    return out


__all__ = [
    "load_sparcs_csv",
    "basic_profile",
    "top_counts",
    "get_column_descriptions",
    "RAW_COLUMN_DESCRIPTIONS",
    "reduce_memory",
    "numeric_target_candidates",
]
