import pandas as pd
import numpy as np
from typing import Dict, Any

class DataProfiler:
    """Automatically profiles tabular datasets: schema, dtypes, cardinality, missingness, and anomalies."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.cat_max_card = self.config.get("thresholds", {}).get("categorical_max_cardinality", 50)
        self.zscore_thresh = self.config.get("thresholds", {}).get("outlier_zscore", 3.0)

    def profile(self, df: pd.DataFrame) -> Dict[str, Any]:
        schema_cfg = self.config.get("schema", {})
        id_cols = set(schema_cfg.get("id_columns", []))
        profile = {
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "duplicate_rows": int(df.duplicated().sum()),
            "columns": {},
            "inferred_types": {"id": [], "numerical": [], "categorical": [], "text": []},
        }

        for col in df.columns:
            series = df[col]
            missing_count = int(series.isna().sum())
            non_null = series.dropna()
            nunique = int(non_null.nunique())

            col_info = {
                "dtype": str(series.dtype),
                "missing_count": missing_count,
                "missing_pct": round((missing_count / len(df)) * 100, 2) if len(df) > 0 else 0.0,
                "unique_count": nunique,
                "top_values": non_null.value_counts().head(5).to_dict() if len(non_null) > 0 else {},
            }

            if col in id_cols or (col.lower() in ("id", "name") and nunique > 0.8 * len(df)):
                col_info["inferred_role"] = "id"
                profile["inferred_types"]["id"].append(col)
            elif pd.api.types.is_numeric_dtype(series):
                col_info["inferred_role"] = "numerical"
                profile["inferred_types"]["numerical"].append(col)
                if len(non_null) > 1 and non_null.std() > 0:
                    z = np.abs((non_null - non_null.mean()) / non_null.std())
                    col_info["mean"] = round(float(non_null.mean()), 2)
                    col_info["median"] = round(float(non_null.median()), 2)
                    col_info["std"] = round(float(non_null.std()), 2)
                    col_info["min"] = float(non_null.min())
                    col_info["max"] = float(non_null.max())
                    col_info["zscore_outliers"] = int((z > self.zscore_thresh).sum())
            elif nunique <= self.cat_max_card:
                col_info["inferred_role"] = "categorical"
                profile["inferred_types"]["categorical"].append(col)
            else:
                col_info["inferred_role"] = "text"
                profile["inferred_types"]["text"].append(col)

            profile["columns"][col] = col_info

        return profile
