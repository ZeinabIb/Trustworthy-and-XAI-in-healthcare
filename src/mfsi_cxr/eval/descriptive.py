"""Descriptive tables for the thesis (scripts/63_descriptive_tables.py; DECISIONS 2026-11-30). DESCRIPTIVE
ONLY, computed after the pre-registered analyses from frozen artifacts: no rule, threshold or model is fitted.

- classifier AUROC per finding and macro (patient-bootstrap CI), scored as in Phase 2: positive = 1,
  negative = explicit 0 or blank, uncertain excluded (label_mask);
- cohort counts and label counts (positive / negative / uncertain / blank) per split;
- escalation shares on a split with the frozen per-finding theta_R at each val operating fraction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mfsi_cxr.constants import FINDINGS
from mfsi_cxr.eval.stats import bootstrap, percentile_ci


def _aurocs(probs: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(probs.shape[1], np.nan)
    for j in range(probs.shape[1]):
        used = mask[:, j] > 0
        t = y[used, j] == 1
        if 0 < t.sum() < len(t):
            out[j] = roc_auc_score(t, probs[used, j])
    return out


def classifier_auroc(probs: np.ndarray, y: np.ndarray, mask: np.ndarray, patient_id: np.ndarray,
                     cfg: dict[str, Any], split: str) -> pd.DataFrame:
    """AUROC per finding and macro (mean over findings with both classes) with patient-bootstrap CIs."""
    e = cfg["eval"]
    point = _aurocs(probs, y, mask)
    draws = bootstrap(patient_id, lambda rows: _aurocs(probs[rows], y[rows], mask[rows]), e["bootstrap_B"],
                      e["bootstrap_seed"])
    rows = []
    for j, f in enumerate(FINDINGS):
        used = mask[:, j] > 0
        lo, hi = percentile_ci(draws[:, j], e["alpha"])
        rows.append({"split": split, "finding": f, "n_pos": int((y[used, j] == 1).sum()),
                     "n_neg": int((y[used, j] != 1).sum()), "n_uncertain_excluded": int((~used).sum()),
                     "auroc": point[j], "auroc_lo": lo, "auroc_hi": hi})
    with np.errstate(all="ignore"):
        macro_draws = np.nanmean(draws, axis=1)
    lo, hi = percentile_ci(macro_draws, e["alpha"])
    rows.append({"split": split, "finding": "macro", "n_findings": int(np.isfinite(point).sum()),
                 "n_uncertain_excluded": None, "auroc": float(np.nanmean(point)), "auroc_lo": lo,
                 "auroc_hi": hi})
    return pd.DataFrame(rows)


def cohort_counts(index: pd.DataFrame, splits: pd.DataFrame, samples: dict[str, int]) -> pd.DataFrame:
    """Patients, studies and image records per split (all studies of the split's patients) and samples."""
    df = index.merge(splits[["patient_id", "split"]], on="patient_id", how="left")
    rows = [{"split": s, "patients": int(g["patient_id"].nunique()), "studies": int(g["study_id"].nunique()),
             "image_records": len(g), "samples": samples.get(s)} for s, g in df.groupby("split")]
    rows.append({"split": "all", "patients": int(df["patient_id"].nunique()),
                 "studies": int(df["study_id"].nunique()), "image_records": len(df),
                 "samples": sum(v for v in samples.values() if v is not None)})
    return pd.DataFrame(rows)


def label_counts(y: np.ndarray, split: str) -> pd.DataFrame:
    """Positive / negative (explicit 0) / uncertain (-1) / blank (NaN) counts per finding over samples."""
    return pd.DataFrame([{"split": split, "finding": f, "n_samples": len(y),
                          "positive": int((y[:, j] == 1).sum()), "negative": int((y[:, j] == 0).sum()),
                          "uncertain": int((y[:, j] == -1).sum()), "blank": int(np.isnan(y[:, j]).sum())}
                         for j, f in enumerate(FINDINGS)])


def escalation_shares(mfsi: pd.DataFrame, thetas: dict[float, np.ndarray], operating: float,
                      split: str) -> pd.DataFrame:
    """Per finding: share with R < frozen theta_R at each operating fraction (R part only), and the stored
    escalate / flag columns (frozen operating point, incl. the coherence flag)."""
    rows = []
    for j, f in enumerate(FINDINGS):
        g = mfsi[mfsi["finding"] == f]
        row = {"split": split, "finding": f, "stratum": g["stratum"].iloc[0], "n": len(g)}
        for frac, theta in thetas.items():
            row[f"share_R_below_theta@{frac}"] = float((g["R"] < theta[j]).mean())
        row[f"share_flag@{operating}"] = float(g["flag"].mean())
        row[f"share_escalate@{operating}"] = float(g["escalate"].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    mean = {c: out[c].mean() for c in out.columns if c.startswith("share_")}
    return pd.concat([out, pd.DataFrame([{"split": split, "finding": "mean over findings", "stratum": None,
                                          "n": int(out["n"].sum()), **mean}])], ignore_index=True)
