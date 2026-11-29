import argparse
import json
import os
import time
try:
    import yaml
except ImportError:
    yaml = None
import logging
import pandas as pd

from src.profiling import DataProfiler
from src.preprocessing import DataPreprocessor
from src.rule_engine import VectorizedRuleEngine
from src.error_detection import ErrorDetector
from src.confidence_router import ConfidenceRouter
from src.correction_cache import CorrectionCache
from src.checkpoint_manager import CheckpointManager
from src.validator import CorrectionValidator
from src.llm_engine import LLMEngine
from src.batch_processor import BatchLLMProcessor
from src.evaluator import PipelineEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    if yaml is not None and path.endswith((".yaml", ".yml")):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    json_path = path.rsplit(".", 1)[0] + ".json"
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_hybrid_pipeline(
    input_path: str,
    output_path: str,
    config_path: str = "config/config.yaml",
    truth_path: str = None,
    mode: str = "hybrid",
    batch_size: int = None,
    mock_llm: bool = None,
    run_id: str = "default",
    clear_checkpoint: bool = False,
):
    cfg = load_config(config_path)
    if batch_size is not None:
        cfg["batching"]["batch_size"] = batch_size
    if mock_llm is not None:
        cfg["llm"]["mock_mode"] = mock_llm

    t_start = time.perf_counter()
    dirty_df = pd.read_csv(input_path)
    n_rows = len(dirty_df)

    # 1. Profiling
    profiler = DataProfiler(cfg)
    profile = profiler.profile(dirty_df)

    # 2. Preprocessing
    preprocessor = DataPreprocessor(cfg)
    working_df = preprocessor.preprocess(dirty_df)

    rule_logs = []
    llm_logs = []
    llm_stats = {
        "total_suspicious_candidates": 0,
        "unique_llm_candidates": 0,
        "uncached_candidates_sent": 0,
        "llm_requests_made": 0,
        "cache_hit_rate": 0.0,
        "avg_batch_time_sec": 0.0,
        "avg_inference_time_sec": 0.0,
        "failed_requests": 0,
        "retry_count": 0,
        "llm_stage_total_time_sec": 0.0,
    }

    # 3. Vectorized Rule-Based Cleaning
    if mode in ("rule_only", "hybrid"):
        rule_engine = VectorizedRuleEngine(cfg)
        working_df, rule_logs = rule_engine.execute(working_df)

    # 4. Error Detection + Confidence Routing + Batched/Cached LLM Cleaning
    if mode in ("llm_only", "hybrid"):
        detector = ErrorDetector(cfg)
        candidates = detector.detect_suspicious_candidates(working_df)
        router = ConfidenceRouter()
        _, llm_queue = router.route(candidates)

        cache = CorrectionCache(
            cache_file=cfg["caching"]["cache_file"],
            enabled=cfg["caching"]["enabled"],
        )
        ckpt = CheckpointManager(
            checkpoint_dir=cfg["checkpointing"]["checkpoint_dir"],
            run_id=run_id,
            enabled=cfg["checkpointing"]["enabled"],
        )
        if clear_checkpoint:
            ckpt.clear()
        validator = CorrectionValidator(cfg)
        llm_engine = LLMEngine(cfg)
        processor = BatchLLMProcessor(cfg, llm_engine, cache, ckpt, validator)
        working_df, llm_logs, llm_stats = processor.process(working_df, llm_queue)

    total_time = time.perf_counter() - t_start

    # Save cleaned dataset & correction log
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    working_df.to_csv(output_path, index=False)
    log_path = output_path.replace(".csv", "_correction_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({"rule_corrections": rule_logs, "llm_corrections": llm_logs}, f, indent=2, default=str)

    perf = {
        "mode": mode,
        "rows": n_rows,
        "total_time_sec": round(total_time, 4),
        "records_per_min": round((n_rows / total_time) * 60, 2) if total_time > 0 else 0.0,
        "records_per_hour": round((n_rows / total_time) * 3600, 2) if total_time > 0 else 0.0,
        "rule_corrections": len(rule_logs),
        "llm_corrections": len(llm_logs),
        **llm_stats,
    }

    metrics = {}
    if truth_path and os.path.exists(truth_path):
        truth_df = pd.read_csv(truth_path)
        evaluator = PipelineEvaluator(truth_df, dirty_df, working_df)
        metrics = evaluator.evaluate()

    return {"profile": profile, "performance": perf, "metrics": metrics, "output_path": output_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Data Cleaning System (30K-Optimized)")
    parser.add_argument("--input", required=True, help="Path to corrupted CSV")
    parser.add_argument("--output", default="data/output/dataset_cleaned.csv", help="Path to save cleaned CSV")
    parser.add_argument("--truth", default=None, help="Optional ground-truth CSV for evaluation")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    parser.add_argument("--mode", choices=["rule_only", "llm_only", "hybrid"], default="hybrid")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--mock-llm", action="store_true", help="Use offline mock LLM for testing")
    parser.add_argument("--run-id", default="default")
    parser.add_argument("--clear-checkpoint", action="store_true")
    args = parser.parse_args()

    res = run_hybrid_pipeline(
        input_path=args.input,
        output_path=args.output,
        config_path=args.config,
        truth_path=args.truth,
        mode=args.mode,
        batch_size=args.batch_size,
        mock_llm=True if args.mock_llm else None,
        run_id=args.run_id,
        clear_checkpoint=args.clear_checkpoint,
    )
    print(json.dumps({"performance": res["performance"], "metrics": res["metrics"]}, indent=2))
