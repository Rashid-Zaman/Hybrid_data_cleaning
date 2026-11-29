import pandas as pd
from typing import Dict, Any, List

class DataPreprocessor:
    """Safe, vectorized preprocessing that preserves IDs and original data."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        id_cols = set(self.config.get("schema", {}).get("id_columns", ["ID", "Name"]))
        for col in cleaned.columns:
            if col in id_cols:
                continue
            if cleaned[col].dtype == object:
                # Vectorized strip of leading/trailing whitespace only on non-null strings
                mask = cleaned[col].notna()
                cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()
        return cleaned
