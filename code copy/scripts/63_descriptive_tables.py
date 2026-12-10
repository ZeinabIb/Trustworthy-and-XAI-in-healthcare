"""DESCRIPTIVE tables, computed after the pre-registered analyses (DECISIONS 2026-11-30): classifier AUROC per
finding on val and test, cohort and label counts per split, escalation shares on test at the frozen operating
fractions. Read-only on frozen artifacts (emb_*, mfsi_test, mfsi_params, index, splits); no LLM, no fitting,
no test opening. Writes outputs/<profile>/tables/descriptive_*.csv. Not in run_all.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from mfsi_cxr.eval import descriptive
from mfsi_cxr.eval.runs import write_tables
from mfsi_cxr.mfsi.fit import theta_vector
from mfsi_cxr.utils.cli import base_parser, config_from_args
from mfsi_cxr.utils.io import artifact_dir, check_artifact, read_table

SPLITS = ("train", "val", "test")


def main(argv: list[str] | None = None) -> int:
    cfg = config_from_args(base_parser(__doc__.splitlines()[0]).parse_args(argv))
    seed = cfg["train"]["seeds"][0]
    adir = artifact_dir(cfg)
    emb = {}
    for s in SPLITS:
        path = adir / f"emb_{s}_seed{seed}.npz"
        check_artifact(path, cfg)
        emb[s] = np.load(path, allow_pickle=True)
    auroc = [descriptive.classifier_auroc(emb[s]["probs"], emb[s]["y"], emb[s]["label_mask"],
                                          emb[s]["patient_id"], cfg, s) for s in ("val", "test")]
    samples = {s: int(emb[s]["y"].shape[0]) for s in SPLITS}
    cohort = descriptive.cohort_counts(read_table(adir / "index.parquet", cfg),
                                       read_table(adir / "splits.parquet", cfg), samples)
    labels = [descriptive.label_counts(emb[s]["y"], s) for s in SPLITS]
    ppath = adir / f"mfsi_params_seed{seed}.json"
    check_artifact(ppath, cfg)
    params = json.loads(ppath.read_text(encoding="utf-8"))
    thetas = {f: theta_vector(params, f) for f in cfg["mfsi"]["escalate_fractions"]}
    esc = descriptive.escalation_shares(read_table(adir / f"mfsi_test_seed{seed}.parquet", cfg), thetas,
                                        cfg["mfsi"]["operating_fraction"], "test")
    tables = {"descriptive_classifier_auroc": pd.concat(auroc, ignore_index=True),
              "descriptive_cohort": cohort, "descriptive_label_counts": pd.concat(labels, ignore_index=True),
              "descriptive_escalation_test": esc}
    paths = write_tables(cfg, tables, "", "descriptive")
    print(f"63_descriptive_tables ({cfg['profile']}): wrote {', '.join(p.name for p in paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
