from __future__ import annotations

import numpy as np
import pandas as pd

from hpmf_mda.data.features import hard_case_masks


def gate_analysis(A_train: np.ndarray, pairs: np.ndarray, alpha_graph: np.ndarray) -> pd.DataFrame:
    masks = hard_case_masks(A_train, pairs)
    rows = [{"segment": "all", "count": len(pairs), "mean_alpha_graph": float(np.mean(alpha_graph))}]
    for name, mask in masks.items():
        rows.append({"segment": name, "count": int(mask.sum()), "mean_alpha_graph": float(np.mean(alpha_graph[mask])) if mask.any() else float("nan")})
    return pd.DataFrame(rows)
