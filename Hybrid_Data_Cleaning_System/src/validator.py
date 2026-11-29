import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class CorrectionValidator:
    """Config-driven guardrail validator against LLM hallucinations."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        raw_domains = self.config.get("schema", {}).get("valid_domains", {})
        self.valid_domains = {
            col: {v.lower(): v for v in vals}
            for col, vals in raw_domains.items()
        }

    def validate_and_canonicalize(self, column: str, proposed_value: Any):
        if proposed_value is None:
            return False, None
        if column in self.valid_domains:
            low = str(proposed_value).strip().lower()
            if low in self.valid_domains[column]:
                return True, self.valid_domains[column][low]
            logger.warning(f"Guardrail blocked invalid value '{proposed_value}' for column '{column}'.")
            return False, None
        return True, proposed_value
