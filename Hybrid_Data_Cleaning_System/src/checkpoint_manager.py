import json
import os
from typing import Dict, Any, Set

class CheckpointManager:
    """Saves completed LLM batches incrementally so 30K runs can safely resume after interruption."""

    def __init__(self, checkpoint_dir: str = "data/checkpoints", run_id: str = "default", enabled: bool = True):
        self.enabled = enabled
        self.checkpoint_dir = checkpoint_dir
        self.filepath = os.path.join(checkpoint_dir, f"checkpoint_{run_id}.jsonl")
        os.makedirs(checkpoint_dir, exist_ok=True)

    def load_completed(self) -> Dict[str, Dict[str, Any]]:
        completed = {}
        if not self.enabled or not os.path.exists(self.filepath):
            return completed
        with open(self.filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    completed[item["cache_key"]] = item["result"]
                except Exception:
                    continue
        return completed

    def append_batch(self, batch_results: Dict[str, Dict[str, Any]]):
        if not self.enabled or not batch_results:
            return
        with open(self.filepath, "a", encoding="utf-8") as f:
            for cache_key, result in batch_results.items():
                f.write(json.dumps({"cache_key": cache_key, "result": result}) + "\n")

    def clear(self):
        if os.path.exists(self.filepath):
            os.remove(self.filepath)
