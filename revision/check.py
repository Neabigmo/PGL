"""Check reported RMSE differences, without estimating uncertainty anew."""
import csv
import math
from pathlib import Path


def rows(name):
    with Path(__file__).with_name(name).open(encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


scores = {row["arm"]: float(row["rmse"]) for row in rows("arm_metrics.csv")
          if row["record_type"] == "seed_averaged_prediction"}
for pair in rows("paired_three_arm_statistics.csv"):
    a, b = pair["first_arm"], pair["second_arm"]
    delta = scores[a] - scores[b]
    if not math.isclose(delta, float(pair["delta_rmse_first_minus_second"]), abs_tol=1e-10):
        raise ValueError((a, b))
    print(f"{a} minus {b}: {delta:.4f} pK")
