import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Tuple
import pandas as pd

from src.correction_cache import CorrectionCache
from src.checkpoint_manager import CheckpointManager
from src.validator import CorrectionValidator
from src.llm_engine import LLMEngine

logger = logging.getLogger(__name__)

class BatchLLMProcessor:
    """
    Deduplicates suspicious candidates, checks CorrectionCache & CheckpointManager,
    batches ONLY unique uncached candidates for LLM inference, validates outputs,
    and broadcasts validated corrections back to all matching rows.
    """

    def __init__(self, config: Dict[str, Any], llm_engine: LLMEngine, cache: CorrectionCache,
                 checkpoint: CheckpointManager, validator: CorrectionValidator):
        self.config = config
        self.llm_engine = llm_engine
        self.cache = cache
        self.checkpoint = checkpoint
        self.validator = validator
        b_cfg = config.get("batching", {})
        self.batch_size = int(b_cfg.get("batch_size", 20))
        self.max_workers = int(b_cfg.get("max_workers", 1))
        self.stats: Dict[str, Any] = {}

    def process(self, df: pd.DataFrame, llm_candidates: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
        cleaned = df.copy()
        logs: List[Dict[str, Any]] = []
        t0 = time.perf_counter()

        # 1. Group candidates by context-aware cache key (Deduplication!)
        key_to_items: Dict[str, List[Dict[str, Any]]] = {}
        for item in llm_candidates:
            key = CorrectionCache.make_key(
                column=item["column"],
                error_type=item["error_type"],
                original_value=item["original_value"],
                context=item.get("context", {}),
            )
            key_to_items.setdefault(key, []).append(item)

        # 2. Load checkpointed results into cache
        ckpt_data = self.checkpoint.load_completed()
        for k, v in ckpt_data.items():
            self.cache.set(k, v)

        # 3. Separate cache hits from unique uncached candidates
        resolved: Dict[str, Dict[str, Any]] = {}
        uncached_representatives: List[Tuple[str, Dict[str, Any]]] = []

        for key, items in key_to_items.items():
            cached_val = self.cache.get(key)
            if cached_val is not None:
                resolved[key] = cached_val
            else:
                # Use first occurrence as representative; record_id = key[:12] for exact mapping
                rep = dict(items[0])
                rep["record_id"] = key[:12]
                uncached_representatives.append((key, rep))

        # 4. Chunk unique uncached items into batches
        batches = [
            uncached_representatives[i:i + self.batch_size]
            for i in range(0, len(uncached_representatives), self.batch_size)
        ]

        batch_times = []
        def _run_one_batch(batch_pairs):
            bt0 = time.perf_counter()
            id_to_key = {rep["record_id"]: key for key, rep in batch_pairs}
            raw_results = self.llm_engine.process_batch([rep for _, rep in batch_pairs])
            mapped = {}
            for res in raw_results:
                rid = str(res.get("record_id", ""))
                if rid in id_to_key:
                    mapped[id_to_key[rid]] = res
            return mapped, time.perf_counter() - bt0

        if self.max_workers > 1 and len(batches) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                futures = [ex.submit(_run_one_batch, b) for b in batches]
                for fut in as_completed(futures):
                    mapped, bt = fut.result()
                    batch_times.append(bt)
                    resolved.update(mapped)
                    for k, v in mapped.items():
                        self.cache.set(k, v)
                    self.checkpoint.append_batch(mapped)
        else:
            for b in batches:
                mapped, bt = _run_one_batch(b)
                batch_times.append(bt)
                resolved.update(mapped)
                for k, v in mapped.items():
                    self.cache.set(k, v)
                self.checkpoint.append_batch(mapped)

        self.cache.save()

        # 5. Apply validated corrections back to ALL matching rows
        for key, items in key_to_items.items():
            res = resolved.get(key)
            if not res or res.get("status") != "corrected":
                continue
            corr_val = res.get("corrected_value")
            reason = res.get("explanation", "LLM Semantic Correction")

            for item in items:
                idx = item["row_index"]
                col = item["column"]
                if col == "Country,City" and isinstance(corr_val, dict):
                    for sub_col in ("Country", "City"):
                        proposed = corr_val.get(sub_col)
                        ok, canon = self.validator.validate_and_canonicalize(sub_col, proposed)
                        if ok and str(cleaned.at[idx, sub_col]).strip() != str(canon).strip():
                            orig = cleaned.at[idx, sub_col]
                            cleaned.at[idx, sub_col] = canon
                            logs.append({
                                "row_index": idx,
                                "column": sub_col,
                                "original_value": orig,
                                "corrected_value": canon,
                                "source": "llm_engine",
                                "reason": reason,
                            })
                else:
                    ok, canon = self.validator.validate_and_canonicalize(col, corr_val)
                    if ok and str(cleaned.at[idx, col]).strip() != str(canon).strip():
                        orig = cleaned.at[idx, col]
                        cleaned.at[idx, col] = canon
                        logs.append({
                            "row_index": idx,
                            "column": col,
                            "original_value": orig,
                            "corrected_value": canon,
                            "source": "llm_engine",
                            "reason": reason,
                        })

        total_time = time.perf_counter() - t0
        self.stats = {
            "total_suspicious_candidates": len(llm_candidates),
            "unique_llm_candidates": len(key_to_items),
            "uncached_candidates_sent": len(uncached_representatives),
            "llm_requests_made": self.llm_engine.requests_made,
            "cache_hit_rate": self.cache.hit_rate,
            "avg_batch_time_sec": round(sum(batch_times) / len(batch_times), 4) if batch_times else 0.0,
            "avg_inference_time_sec": round(self.llm_engine.total_inference_time / max(1, self.llm_engine.requests_made), 4),
            "failed_requests": self.llm_engine.failed_requests,
            "retry_count": self.llm_engine.retry_count,
            "llm_stage_total_time_sec": round(total_time, 4),
        }
        return cleaned, logs, self.stats
