import json
import time
import logging
import difflib
import os
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

class LLMEngine:
    """
    Configurable Ollama LLM client with:
    - Structured JSON parsing & retry with backoff
    - Batch inference support
    - Offline deterministic mock_mode for reproducible CI/testing without an Ollama daemon
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        llm_cfg = config.get("llm", {})
        self.model = llm_cfg.get("model", "qwen2.5:1.5b")
        self.temperature = llm_cfg.get("temperature", 0.05)
        self.num_ctx = llm_cfg.get("num_ctx", 4096)
        self.max_retries = llm_cfg.get("max_retries", 3)
        self.retry_backoff = llm_cfg.get("retry_backoff_seconds", 1.5)
        self.mock_mode = llm_cfg.get("mock_mode", False)
        self.prompts_dir = config.get("paths", {}).get("prompts_dir", "prompts")
        self.requests_made = 0
        self.failed_requests = 0
        self.retry_count = 0
        self.total_inference_time = 0.0

    def _load_prompt_template(self, filename: str) -> str:
        path = os.path.join(self.prompts_dir, filename)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fp:
                return fp.read()
        return "Return JSON with key 'results' for batch: {batch_json}"

    def _extract_json(self, text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
        return json.loads(cleaned)

    def _mock_batch_response(self, batch_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deterministic simulator for offline testing when Ollama is unavailable."""
        schema = self.config.get("schema", {})
        valid_domains = schema.get("valid_domains", {})
        known_pairs = schema.get("known_pairs", {}).get("Country_City", {})
        city_to_country = {c.lower(): country for country, cities in known_pairs.items() for c in cities}
        country_to_city = {country.lower(): cities[0] for country, cities in known_pairs.items() if cities}

        results = []
        for item in batch_items:
            col = item["column"]
            orig = item["original_value"]
            rid = item["record_id"]
            if col == "Country,City" and isinstance(orig, dict):
                c_val = str(orig.get("Country", "")).strip()
                ci_val = str(orig.get("City", "")).strip()
                c_low, ci_low = c_val.lower(), ci_val.lower()
                if c_low in city_to_country and ci_low in country_to_city:
                    # Exact swap detected
                    results.append({
                        "record_id": rid,
                        "column": col,
                        "original_value": orig,
                        "corrected_value": {"Country": ci_val, "City": c_val},
                        "status": "corrected",
                        "uncertainty": 0.02,
                        "explanation": "Swapped Country and City restored.",
                    })
                else:
                    results.append({
                        "record_id": rid,
                        "column": col,
                        "original_value": orig,
                        "corrected_value": orig,
                        "status": "uncertain",
                        "uncertainty": 0.85,
                        "explanation": "Ambiguous geographical pair.",
                    })
            else:
                allowed = valid_domains.get(col, [])
                matches = difflib.get_close_matches(str(orig), allowed, n=1, cutoff=0.6)
                if matches:
                    results.append({
                        "record_id": rid,
                        "column": col,
                        "original_value": orig,
                        "corrected_value": matches[0],
                        "status": "corrected",
                        "uncertainty": 0.05,
                        "explanation": f"Matched to canonical category {matches[0]}.",
                    })
                else:
                    results.append({
                        "record_id": rid,
                        "column": col,
                        "original_value": orig,
                        "corrected_value": orig,
                        "status": "uncertain",
                        "uncertainty": 0.9,
                        "explanation": "No confident match found.",
                    })
        return results

    def process_batch(self, batch_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not batch_items:
            return []

        t0 = time.perf_counter()
        self.requests_made += 1

        if self.mock_mode:
            res = self._mock_batch_response(batch_items)
            self.total_inference_time += (time.perf_counter() - t0)
            return res

        import ollama  # Lazy import so offline tests don't require daemon
        template = self._load_prompt_template("batch_correction_prompt.txt")
        compact_batch = [
            {
                "record_id": item["record_id"],
                "column": item["column"],
                "original_value": item["original_value"],
                "error_type": item["error_type"],
                "valid_options": item.get("valid_options", []),
            }
            for item in batch_items
        ]
        prompt = template.format(batch_json=json.dumps(compact_batch))

        for attempt in range(1, self.max_retries + 1):
            try:
                response = ollama.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    format="json",
                    options={"temperature": self.temperature, "num_ctx": self.num_ctx},
                )
                parsed = self._extract_json(response["message"]["content"])
                results = parsed.get("results", [])
                if isinstance(results, list):
                    self.total_inference_time += (time.perf_counter() - t0)
                    return results
                raise ValueError("Missing 'results' list in JSON output.")
            except Exception as e:
                self.retry_count += 1
                logger.warning(f"Batch inference attempt {attempt}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * attempt)
                else:
                    self.failed_requests += 1
                    self.total_inference_time += (time.perf_counter() - t0)
                    return []
