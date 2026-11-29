import pandas as pd
from typing import Dict, Any, List

class ErrorDetector:
    """
    Detects residual suspicious records AFTER vectorized rule-based cleaning.
    Crucial for 30K scalability: filters out clean rows so the LLM NEVER sees valid data.
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        schema = self.config.get("schema", {})
        self.valid_domains = schema.get("valid_domains", {})
        self.known_pairs = schema.get("known_pairs", {})

    def detect_suspicious_candidates(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []

        # 1. Cross-column semantic checks (e.g., Country <-> City)
        if "Country" in df.columns and "City" in df.columns:
            country_city_map = self.known_pairs.get("Country_City", {})
            valid_pairs = set()
            for country, cities in country_city_map.items():
                for city in cities:
                    valid_pairs.add((country.lower(), city.lower()))

            valid_countries = {c.lower() for c in self.valid_domains.get("Country", [])}
            valid_cities = {c.lower() for c in self.valid_domains.get("City", [])}

            # Vectorized check: only flag rows whose (Country, City) pair is NOT in valid_pairs
            c_low = df["Country"].fillna("").astype(str).str.strip().str.lower()
            ci_low = df["City"].fillna("").astype(str).str.strip().str.lower()
            pairs = list(zip(c_low, ci_low))

            for idx, (c_val, ci_val) in zip(df.index, pairs):
                if (c_val, ci_val) not in valid_pairs:
                    # Determine error type & confidence
                    is_exact_swap = (c_val in valid_cities and ci_val in valid_countries)
                    candidates.append({
                        "record_id": str(idx),
                        "row_index": int(idx),
                        "column": "Country,City",
                        "original_value": {"Country": df.at[idx, "Country"], "City": df.at[idx, "City"]},
                        "error_type": "semantic_swap" if is_exact_swap else "semantic_mismatch",
                        "confidence_rule_fixable": False,  # Route to LLM (deduplicated & cached!)
                        "context": {"Country": df.at[idx, "Country"], "City": df.at[idx, "City"]},
                        "valid_options": {
                            "Country": self.valid_domains.get("Country", []),
                            "City": self.valid_domains.get("City", []),
                        },
                    })

        # 2. Out-of-domain categorical values (typos / unseen categories)
        for col, allowed in self.valid_domains.items():
            if col in ("Country", "City") or col not in df.columns:
                continue
            allowed_low = {v.lower() for v in allowed}
            mask = df[col].notna() & (~df[col].astype(str).str.strip().str.lower().isin(allowed_low))
            for idx in df.index[mask]:
                candidates.append({
                    "record_id": str(idx),
                    "row_index": int(idx),
                    "column": col,
                    "original_value": df.at[idx, col],
                    "error_type": "categorical_out_of_domain",
                    "confidence_rule_fixable": False,
                    "context": {col: df.at[idx, col]},
                    "valid_options": allowed,
                })

        return candidates
