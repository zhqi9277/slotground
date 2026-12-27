"""Reproduce all published paired F1 contrasts using just the included CSVs and NumPy."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DRAWS = 10_000
SEED = 20261224


def check():
    groups = defaultdict(list)
    for name in ("sgd", "transfer", "mechanism"):
        with (HERE / f"groups_{name}.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["cohort"], row["comparator"])
                assert int(row["group_index"]) == len(groups[key])
                groups[key].append((int(row["n"]), float(row["sum_f1_delta"])))
    with (HERE / "paired_f1.csv").open(newline="") as handle:
        entries = list(csv.DictReader(handle))
    reported = {(r["cohort"], r["comparator"]): r for r in entries}
    assert groups.keys() == reported.keys() and len(groups) == len(entries) == 73
    raw_p = {}
    for key, records in groups.items():
        rng = np.random.default_rng(SEED)
        sizes, sums = np.asarray(records).T
        n = len(records)
        assert np.all(sizes > 0) and np.all(np.abs(sums) <= sizes)
        mean = sums.sum() / sizes.sum()
        bootstrap = []
        for _ in range(DRAWS // 250):
            ix = rng.integers(0, n, size=(250, n))
            bootstrap.append(sums[ix].sum(1) / sizes[ix].sum(1))
        lo, hi = np.quantile(np.concatenate(bootstrap), [0.025, 0.975])
        count = 0
        for _ in range(DRAWS // 250):
            signs = rng.choice([-1, 1], size=(250, n))
            null = (sums * signs).sum(1) / sizes.sum()
            count += int((abs(null) >= abs(mean) - 1e-12).sum())
        raw_p[key] = (count + 1) / (DRAWS + 1)
        target = reported[key]
        np.testing.assert_allclose(
            [100 * mean, 100 * lo, 100 * hi, raw_p[key]],
            [float(target[k]) for k in ("delta_pp", "lo", "hi", "p")],
            rtol=0,
            atol=1e-10,
            err_msg=str(key),
        )
    ordered = sorted(raw_p, key=raw_p.get)
    factors = np.arange(len(ordered), 0, -1)
    adjusted = np.minimum(1, np.maximum.accumulate(factors * [raw_p[k] for k in ordered]))
    np.testing.assert_allclose(
        adjusted, [float(reported[k]["holm_73"]) for k in ordered], rtol=0, atol=1e-12
    )
    print(
        f"Verified {len(reported)} estimates, pointwise intervals, raw and Holm-adjusted p values."
    )


if __name__ == "__main__":
    check()
