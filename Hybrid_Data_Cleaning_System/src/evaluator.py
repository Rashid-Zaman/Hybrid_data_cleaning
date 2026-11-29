import pandas as pd
import numpy as np
from typing import Dict, Any

class PipelineEvaluator:
    """
    Comprehensive cell-level evaluator computing:
    - Error Detection Precision, Recall, F1
    - Correction Precision, Recall, F1
    - Exact Match Accuracy
    - Unnecessary Modification Rate (UMR)
    """

    def __init__(self, truth_df: pd.DataFrame, corrupted_df: pd.DataFrame, cleaned_df: pd.DataFrame):
        self.truth = truth_df
        self.corrupted = corrupted_df
        self.cleaned = cleaned_df

    @staticmethod
    def _vals_equal(v1, v2) -> bool:
        if pd.isna(v1) and pd.isna(v2):
            return True
        if pd.isna(v1) or pd.isna(v2):
            return False
        try:
            return np.isclose(float(v1), float(v2), rtol=1e-6, atol=1e-6)
        except (ValueError, TypeError):
            return str(v1).strip().lower() == str(v2).strip().lower()

    def evaluate(self) -> Dict[str, Any]:
        # Detection metrics (did the system touch dirty cells vs clean cells?)
        det_tp = det_fp = det_fn = 0
        # Correction metrics (did the system repair dirty cells to exact ground truth?)
        corr_tp = corr_fp = corr_fn = 0
        total_cells = 0
        exact_matches = 0
        clean_cells = 0
        unnecessary_mods = 0

        for col in self.truth.columns:
            t_col = self.truth[col].tolist()
            c_col = self.corrupted[col].tolist()
            o_col = self.cleaned[col].tolist()

            for vt, vc, vo in zip(t_col, c_col, o_col):
                total_cells += 1
                is_dirty = not self._vals_equal(vt, vc)
                is_changed = not self._vals_equal(vc, vo)
                is_correct = self._vals_equal(vt, vo)

                if is_correct:
                    exact_matches += 1

                if is_dirty:
                    if is_changed:
                        det_tp += 1
                        if is_correct:
                            corr_tp += 1
                        else:
                            corr_fp += 1
                    else:
                        det_fn += 1
                        corr_fn += 1
                else:
                    clean_cells += 1
                    if is_changed:
                        det_fp += 1
                        corr_fp += 1
                        unnecessary_mods += 1

        det_p = det_tp / (det_tp + det_fp) if (det_tp + det_fp) > 0 else 0.0
        det_r = det_tp / (det_tp + det_fn) if (det_tp + det_fn) > 0 else 0.0
        det_f1 = (2 * det_p * det_r / (det_p + det_r)) if (det_p + det_r) > 0 else 0.0

        corr_p = corr_tp / (corr_tp + corr_fp) if (corr_tp + corr_fp) > 0 else 0.0
        corr_r = corr_tp / (corr_tp + corr_fn) if (corr_tp + corr_fn) > 0 else 0.0
        corr_f1 = (2 * corr_p * corr_r / (corr_p + corr_r)) if (corr_p + corr_r) > 0 else 0.0

        return {
            "Detection_Precision": round(det_p, 4),
            "Detection_Recall": round(det_r, 4),
            "Detection_F1": round(det_f1, 4),
            "Correction_TP": corr_tp,
            "Correction_FP": corr_fp,
            "Correction_FN": corr_fn,
            "Correction_Precision": round(corr_p, 4),
            "Correction_Recall": round(corr_r, 4),
            "Correction_F1": round(corr_f1, 4),
            "Exact_Match_Accuracy": round(exact_matches / total_cells, 4) if total_cells else 0.0,
            "Unnecessary_Modification_Rate": round(unnecessary_mods / clean_cells, 4) if clean_cells else 0.0,
        }
