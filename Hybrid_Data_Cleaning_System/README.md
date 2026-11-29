# Hybrid Data Cleaning System (30K-Optimized)

A modular, scalable hybrid tabular data cleaning system combining **vectorized rule-based cleaning** with **deduplicated, cached, and batched local LLM reasoning (Ollama)**.

## Architecture
```
INPUT DATASET (30,000+ RECORDS)
  │
  ▼
DATA PROFILING & SCHEMA DETECTION (src/profiling.py)
  │
  ▼
VECTORIZED PREPROCESSING & RULE-BASED CLEANING (src/rule_engine.py)
  │  • Preserves ID/Name columns & acronyms (HR, USA)
  │  • O(U) unique-value format mapping instead of O(N) Python loops
  ▼
RESIDUAL ERROR DETECTION & CONFIDENCE ROUTING (src/error_detection.py, src/confidence_router.py)
  │  • Filters out ~92% already-valid rows BEFORE LLM stage
  ▼
DEDUPLICATION + CORRECTION CACHE + CHECKPOINTING (src/correction_cache.py, src/checkpoint_manager.py)
  │  • Collapses 2,400+ repeated errors into ~5-50 unique candidates
  ▼
BATCHED LOCAL LLM ENGINE (src/batch_processor.py, src/llm_engine.py)
  │  • Configurable Ollama model (qwen2.5:1.5b, qwen3:4b, gemma3:4b, qwen2.5:7b-instruct)
  ▼
GUARDRAIL VALIDATION & EVALUATION (src/validator.py, src/evaluator.py)
```

## Installation
```bash
pip install -r requirements.txt
ollama pull qwen2.5:1.5b   # or qwen3:4b / qwen2.5:7b-instruct
```

## Usage
```bash
# Run on 100-record dataset with local Ollama
python main.py --input data/input/dataset_corrupted_100.csv --truth data/input/dataset_clean_100.csv --output data/output/cleaned_100.csv

# Generate 30,000-record dataset & run full benchmark suite
python benchmark.py

# Run unit tests
python -m unittest discover tests

# Launch Streamlit UI
streamlit run app/app.py
```
