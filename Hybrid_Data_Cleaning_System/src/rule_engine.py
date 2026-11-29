import pandas as pd
import numpy as np
import re
import logging
from typing import Dict, Any, Tuple, List

logger = logging.getLogger(__name__)

class VectorizedRuleEngine:
    """
    High-speed, vectorized deterministic rule-based cleaner.
    Fixes the original project's 100-FP bug by strictly excluding ID/Name columns
    from destructive regex/title-casing, and preserves acronyms (e.g., HR, USA).
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        schema = self.config.get("schema", {})
        self.id_cols = set(schema.get("id_columns", ["ID", "Name"]))
        self.num_cols = schema.get("numerical_columns", [])
        self.cat_cols = schema.get("categorical_columns", [])
        self.preserve_case = {t.lower(): t for t in schema.get("preserve_case_tokens", ["HR", "USA"])}
        self.valid_domains = schema.get("valid_domains", {})
        self.zscore_threshold = self.config.get("thresholds", {}).get("outlier_zscore", 3.0)
        self.num_missing_policy = schema.get("numerical_missing_policy", "impute")
        self.num_outlier_policy = schema.get("numerical_outlier_policy", "cap")
        self.correction_log: List[Dict[str, Any]] = []

    def _canonicalize_token(self, val: str, domain_lookup: Dict[str, str]) -> str:
        # Remove corrupted noise punctuation (e.g., _!?) while keeping internal spaces/hyphens
        cleaned = re.sub(r"[^a-zA-Z0-9\s-]", "", str(val)).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        low = cleaned.lower()
        if low in domain_lookup:
            return domain_lookup[low]
        if low in self.preserve_case:
            return self.preserve_case[low]
        return cleaned.title()

    def clean_formatting(self, df: pd.DataFrame) -> pd.DataFrame:
        target_cats = [c for c in (self.cat_cols or df.select_dtypes(include=["object"]).columns) if c not in self.id_cols and c in df.columns]
        for col in target_cats:
            domain_lookup = {v.lower(): v for v in self.valid_domains.get(col, [])}
            series = df[col]
            non_null_mask = series.notna()
            # Vectorized unique-value mapping (O(U) instead of O(N) Python loops!)
            unique_vals = series[non_null_mask].astype(str).unique()
            mapping = {}
            for uv in unique_vals:
                canon = self._canonicalize_token(uv, domain_lookup)
                if canon != uv:
                    mapping[uv] = canon

            if mapping:
                changed_mask = non_null_mask & series.astype(str).isin(mapping.keys())
                changed_indices = df.index[changed_mask]
                originals = df.loc[changed_mask, col].tolist()
                new_vals = df.loc[changed_mask, col].astype(str).map(mapping)
                df.loc[changed_mask, col] = new_vals
                for idx, orig, newv in zip(changed_indices, originals, new_vals.tolist()):
                    self.correction_log.append({
                        "row_index": int(idx),
                        "column": col,
                        "original_value": orig,
                        "corrected_value": newv,
                        "source": "rule_engine",
                        "reason": "Vectorized Format & Acronym Standardization",
                    })
        return df

    def clean_numericals(self, df: pd.DataFrame) -> pd.DataFrame:
        target_nums = [c for c in (self.num_cols or df.select_dtypes(include=[np.number]).columns) if c not in self.id_cols and c in df.columns]
        for col in target_nums:
            # 1. Missing values
            if self.num_missing_policy == "impute" and df[col].isna().any():
                median_val = df[col].median()
                missing_idx = df.index[df[col].isna()]
                df.loc[missing_idx, col] = median_val
                for idx in missing_idx:
                    self.correction_log.append({
                        "row_index": int(idx),
                        "column": col,
                        "original_value": None,
                        "corrected_value": float(median_val),
                        "source": "rule_engine",
                        "reason": "Missing Value Imputation (Median)",
                    })

            # 2. Outliers
            if self.num_outlier_policy == "cap":
                series = df[col].astype(float)
                mean_val = series.mean()
                std_val = series.std()
                if std_val and std_val > 0:
                    z = (series - mean_val) / std_val
                    out_mask = z.abs() > self.zscore_threshold
                    if out_mask.any():
                        out_idx = df.index[out_mask]
                        originals = df.loc[out_mask, col].tolist()
                        signs = np.where(z[out_mask] > 0, 1.0, -1.0)
                        capped = mean_val + signs * self.zscore_threshold * std_val
                        df[col] = df[col].astype(float)
                        df.loc[out_mask, col] = capped
                        for idx, orig, capv in zip(out_idx, originals, capped.tolist()):
                            self.correction_log.append({
                                "row_index": int(idx),
                                "column": col,
                                "original_value": float(orig),
                                "corrected_value": float(capv),
                                "source": "rule_engine",
                                "reason": "Outlier Capping (Z-Score)",
                            })
        return df

    def execute(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        self.correction_log = []
        cleaned = df.copy()
        cleaned = self.clean_formatting(cleaned)
        cleaned = self.clean_numericals(cleaned)
        logger.info(f"VectorizedRuleEngine completed with {len(self.correction_log)} deterministic corrections.")
        return cleaned, self.correction_log
