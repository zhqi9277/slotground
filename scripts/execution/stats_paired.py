"""Source-level paired inference, with bounded memory."""

from collections import defaultdict

import numpy as np

SEED = 20261224
DRAWS = 10000


def paired(diff, sources):
    grouped = defaultdict(list)
    for x, g in zip(diff, sources, strict=True):
        grouped[g].append(x)
    delta = float(np.mean(diff))
    sums = np.array([sum(grouped[g]) for g in sorted(grouped)])
    sizes = np.array([len(grouped[g]) for g in sorted(grouped)])
    rng = np.random.default_rng(SEED)
    means = []
    extreme = 0
    for start in range(0, DRAWS, 250):
        picks = rng.integers(0, len(sizes), size=(min(250, DRAWS - start), len(sizes)))
        means.extend(sums[picks].sum(1) / sizes[picks].sum(1))
    for start in range(0, DRAWS, 250):
        signs = rng.choice([-1, 1], size=(min(250, DRAWS - start), len(sizes)))
        extreme += int((abs((signs * sums).sum(1) / len(diff)) >= abs(delta) - 1e-12).sum())
    return {
        "delta_pp": 100 * delta,
        "ci95_pp": (100 * np.quantile(means, [0.025, 0.975])).tolist(),
        "p": (1 + extreme) / (1 + DRAWS),
        "n": len(diff),
        "sources": len(sizes),
        "wins": int(np.sum(np.asarray(diff) > 1e-12)),
        "losses": int(np.sum(np.asarray(diff) < -1e-12)),
    }


def adjust(tests):
    prev = 0.0
    for i, t in enumerate(sorted(tests, key=lambda x: x["p"])):
        prev = max(prev, min(1.0, (len(tests) - i) * t["p"]))
        t["holm"] = prev
