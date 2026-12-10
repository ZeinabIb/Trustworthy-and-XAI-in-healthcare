"""POST-HOC EXPLORATORY (not pre-registered; DECISIONS 2026-11-30): arbiter accuracy, classifier call hidden.

Accuracy with the classifier's call hidden (blinded) vs shown (main), from the EXISTING RQ2 test records.
No LLM call, no rerun, no new test opening: reads artifacts/<profile>/arbiter/exp_test_seed{k}.jsonl and
the frozen mfsi_test parquet only.
Writes outputs/<profile>/tables/posthoc_blinded_accuracy.csv. Not in run_all; not part of any pre-stated rule.
"""

from __future__ import annotations

import json
import sys

from mfsi_cxr.arbiter.build import arbiter_dir, builder
from mfsi_cxr.eval.arbiter_eval import _label_frame, posthoc_blinded_accuracy
from mfsi_cxr.eval.runs import write_tables
from mfsi_cxr.utils.cli import base_parser, config_from_args

SPLIT = "test"


def main(argv: list[str] | None = None) -> int:
    cfg = config_from_args(base_parser(__doc__.splitlines()[0]).parse_args(argv))
    seed = cfg["train"]["seeds"][0]
    path = arbiter_dir(cfg) / f"exp_{SPLIT}_seed{seed}.jsonl"
    if not path.exists():
        print(f"62_posthoc_blinded_accuracy: {path.name} missing (run 61 first)")
        return 1
    by_case = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        by_case[r["case_id"]] = r          # a duplicated case keeps its last line (as the resume does)
    _, table = builder(cfg, SPLIT, seed)
    keys = list(zip(table["study_id"], table["finding"], strict=True))
    labels = dict(zip(keys, table["y"].astype(float), strict=True))
    y_hat = dict(zip(keys, table["y_hat"].astype(bool), strict=True))
    msp = dict.fromkeys(keys, 0.0)          # not used by this analysis
    df = _label_frame(list(by_case.values()), labels, y_hat, msp, cfg["eval"]["blank_policy"])
    out = posthoc_blinded_accuracy(df, cfg)
    paths = write_tables(cfg, {"posthoc_blinded_accuracy": out}, "", SPLIT)
    print(f"62_posthoc_blinded_accuracy ({cfg['profile']}): wrote {paths[0].name}")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
