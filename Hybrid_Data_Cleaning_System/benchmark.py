import os
import json
import pandas as pd
from src.data_generator import generate_benchmark_dataset
from src.evaluator import PipelineEvaluator
from main import run_hybrid_pipeline

def run_all_benchmarks():
    os.makedirs("reports", exist_ok=True)
    os.makedirs("data/output", exist_ok=True)

    # Generate 30,000-record dataset if not present
    clean_30k, corr_30k = generate_benchmark_dataset(30000, seed=42, output_dir="data/input")
    clean_100 = "data/input/dataset_clean_100.csv"
    corr_100 = "data/input/dataset_corrupted_100.csv"

    results = {"100_records": {}, "30000_records": {}, "batch_size_scaling_30k": []}

    # --- 100-RECORD EXPERIMENTS ---
    truth_100 = pd.read_csv(clean_100)
    dirty_100 = pd.read_csv(corr_100)
    results["100_records"]["exp1_corrupted_baseline"] = PipelineEvaluator(truth_100, dirty_100, dirty_100).evaluate()

    for exp_name, mode in [("exp2_rule_only", "rule_only"), ("exp3_llm_only", "llm_only"), ("exp5_improved_hybrid", "hybrid")]:
        # Clear cache & checkpoint for fair cold-start measurement
        if os.path.exists("data/checkpoints/correction_cache.json"):
            os.remove("data/checkpoints/correction_cache.json")
        res = run_hybrid_pipeline(
            input_path=corr_100,
            output_path=f"data/output/cleaned_100_{exp_name}.csv",
            truth_path=clean_100,
            mode=mode,
            batch_size=20,
            mock_llm=True,
            run_id=f"bench100_{exp_name}",
            clear_checkpoint=True,
        )
        results["100_records"][exp_name] = {"performance": res["performance"], "metrics": res["metrics"]}

    # --- 30,000-RECORD EXPERIMENTS ---
    for exp_name, mode in [("exp2_rule_only", "rule_only"), ("exp5_improved_hybrid_cold", "hybrid")]:
        if os.path.exists("data/checkpoints/correction_cache.json"):
            os.remove("data/checkpoints/correction_cache.json")
        res = run_hybrid_pipeline(
            input_path=corr_30k,
            output_path=f"data/output/cleaned_30k_{exp_name}.csv",
            truth_path=clean_30k,
            mode=mode,
            batch_size=20,
            mock_llm=True,
            run_id=f"bench30k_{exp_name}",
            clear_checkpoint=True,
        )
        results["30000_records"][exp_name] = {"performance": res["performance"], "metrics": res["metrics"]}

    # Warm-cache 30K run
    res_warm = run_hybrid_pipeline(
        input_path=corr_30k,
        output_path="data/output/cleaned_30k_warm.csv",
        truth_path=clean_30k,
        mode="hybrid",
        batch_size=20,
        mock_llm=True,
        run_id="bench30k_warm",
        clear_checkpoint=True,
    )
    results["30000_records"]["exp5_improved_hybrid_warm_cache"] = {
        "performance": res_warm["performance"],
        "metrics": res_warm["metrics"],
    }

    # --- BATCH SIZE BENCHMARK (1, 5, 10, 20, 50) ---
    for bs in [1, 5, 10, 20, 50]:
        if os.path.exists("data/checkpoints/correction_cache.json"):
            os.remove("data/checkpoints/correction_cache.json")
        r = run_hybrid_pipeline(
            input_path=corr_30k,
            output_path=f"data/output/cleaned_30k_bs{bs}.csv",
            truth_path=clean_30k,
            mode="hybrid",
            batch_size=bs,
            mock_llm=True,
            run_id=f"bench30k_bs{bs}",
            clear_checkpoint=True,
        )
        results["batch_size_scaling_30k"].append({
            "batch_size": bs,
            "llm_requests_made": r["performance"]["llm_requests_made"],
            "unique_llm_candidates": r["performance"]["unique_llm_candidates"],
            "total_suspicious_candidates": r["performance"]["total_suspicious_candidates"],
            "total_time_sec": r["performance"]["total_time_sec"],
            "correction_f1": r["metrics"]["Correction_F1"],
        })

    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    run_all_benchmarks()
