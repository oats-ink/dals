#!/usr/bin/env python3
"""Verify that every row in results/runs.csv matches the raw per-run logs in experiment_logs/.

Usage:
  python scripts/eval/verify_logs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    runs_df = pd.read_csv(REPO / "results" / "runs.csv")
    logs_root = REPO / "experiment_logs"

    checked_runs = 0
    checked_cells = 0
    max_test_err = 0.0
    max_dev_err = 0.0
    max_loc_err = 0.0
    missing = []

    for _, row in runs_df.iterrows():
        stage = str(row["stage"])
        method = str(row["method"])
        seed = int(row["seed"])
        dir_method = "fedit_base" if (stage == "fed_p2eft_20261122" and method == "p2_fedit_base") else method
        rdir = logs_root / stage / f"{dir_method}_seed{seed}"
        rs_path = rdir / "result_summary.json"
        st_path = rdir / "status.json"
        if not (rs_path.exists() and st_path.exists()):
            missing.append(str(rdir.relative_to(REPO)))
            continue

        rs = json.loads(rs_path.read_text())
        st = json.loads(st_path.read_text())
        assert st.get("status") == "COMPLETE", f"Incomplete status in {rdir}"
        assert abs(float(st["test"]) - float(rs["test"]["accuracy"])) < 1e-12, f"status vs result mismatch in {rdir}"

        is_aya = str(row["task"]).startswith("aya")
        scale = -1.0 if is_aya else 100.0

        max_test_err = max(max_test_err, abs(float(rs["test"]["accuracy"]) * 100.0 - float(row["test"])))
        if not pd.isna(row["dev"]):
            max_dev_err = max(max_dev_err, abs(float(rs["dev"]["accuracy"]) * 100.0 - float(row["dev"])))
        if rs.get("local_steps_total") is not None and not pd.isna(row["local_steps_total"]):
            assert int(rs["local_steps_total"]) == int(row["local_steps_total"]), f"step count mismatch in {rdir}"

        for loc, info in rs["test"]["by_locale"].items():
            if loc in row and not pd.isna(row[loc]):
                checked_cells += 1
                max_loc_err = max(max_loc_err, abs(float(info["exact"]) * scale - float(row[loc])))

        checked_runs += 1

    assert not missing, f"Missing log directories: {missing[:10]}"
    assert checked_runs == len(runs_df) == 474
    assert max_test_err < 1e-12 and max_dev_err < 1e-12 and max_loc_err < 1e-12
    print(
        f"VERIFIED {checked_runs}/{len(runs_df)} runs and {checked_cells} per-locale cells "
        f"(max error: test={max_test_err:.2e}, dev={max_dev_err:.2e}, locale={max_loc_err:.2e})."
    )


if __name__ == "__main__":
    main()
