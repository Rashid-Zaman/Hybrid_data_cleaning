from typing import List, Dict, Any, Tuple

class ConfidenceRouter:
    """Routes high-confidence deterministic errors to rules and ambiguous/semantic errors to LLM."""

    def route(self, candidates: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        rule_queue = []
        llm_queue = []
        for item in candidates:
            if item.get("confidence_rule_fixable", False):
                rule_queue.append(item)
            else:
                llm_queue.append(item)
        return rule_queue, llm_queue
