import json
import os
import hashlib
from typing import Dict, Any, Optional

class CorrectionCache:
    """
    Context-aware correction cache.
    Prevents redundant LLM calls when identical corrupted patterns repeat across 30,000 rows.
    """

    def __init__(self, cache_file: str = "data/checkpoints/correction_cache.json", enabled: bool = True):
        self.cache_file = cache_file
        self.enabled = enabled
        self.cache: Dict[str, Any] = {}
        self.hits = 0
        self.misses = 0
        if self.enabled and os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}

    @staticmethod
    def make_key(column: str, error_type: str, original_value: Any, context: Dict[str, Any] = None) -> str:
        payload = {
            "column": column,
            "error_type": error_type,
            "original_value": original_value,
            "context": context or {},
        }
        raw = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            self.misses += 1
            return None
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None

    def set(self, key: str, value: Dict[str, Any]):
        if self.enabled:
            self.cache[key] = value

    def save(self):
        if not self.enabled:
            return
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total > 0 else 0.0
