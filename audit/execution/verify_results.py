"""Check the read-only search study from compact, dialogue-grouped observations."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from stats_paired import DRAWS, SEED, adjust, paired

HERE = Path(__file__).resolve().parent
CSV = HERE / "paired_queries.csv"


def read(path, digest=None):
    data = path.read_bytes()
    if digest is not None:
        assert hashlib.sha256(data).hexdigest() == digest, path
    return json.loads(data)


report = read(HERE / "RESULTS.json")
seal = read(HERE / "SEALED.json", report["sealed"])
cohort = read(HERE / "COHORT.json", seal["cohort"])
frozen = read(HERE / "FROZEN.json", cohort["frozen"])
assert read(HERE / "AMENDMENT.json", cohort["amendment"])["original_freeze"] == cohort["frozen"]
assert (
    hashlib.sha256((HERE / "stats_paired.py").read_bytes()).hexdigest()
    == frozen["sha256"]["stats_paired.py"]
)
assert (frozen["seed"], frozen["draws"]) == (SEED, DRAWS)
specs = [frozen["primary"], *frozen["secondary_holm"]]
assert len(specs) == 9


def export(folder):
    """Produce numerical records only. Group indices preserve the original resampling order."""
    predictions = read(folder / "PREDICTIONS.json", seal["predictions"])
    scores = read(folder / "SCORES.json", report["scores"])
    source_id = {g: i for i, g in enumerate(sorted({s["source"] for s in scores}))}
    records = []
    for p, s in zip(predictions, scores, strict=True):
        assert (p["id"], p["source"]) == (s["id"], s["source"])
        outputs, gold = p["result_rows"], s["gold_rows"]
        votes = Counter(tuple(r) for r in outputs if r)
        top = sum(n == max(votes.values()) for n in votes.values())
        category = "no_nonempty" if not top else "unique" if top == 1 else "tied"
        row = {
            "group": source_id[s["source"]],
            "domain": s["domain"],
            "probes": len(outputs),
            "nonempty": int(bool(gold)),
            "plurality": category,
        }
        for name, model in [("ranker", "rank_vote"), ("vote", "pool_plurality")]:
            row[name] = int(outputs[p["indices"][model]] == gold)
            assert row[name] == s["scores"][model]["result_equal"]
        for i, (a, b, metric) in enumerate(specs):
            key = "correct_nonempty" if metric == "nonempty_equal" else metric
            row[f"d{i}"] = s["scores"][a][key] - s["scores"][b][key]
        records.append(row)
    assert len(records) == seal["n"] == cohort["info"]["n"]
    with CSV.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def check():
    with CSV.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == seal["n"] == 1370
    assert sum(int(r["probes"]) for r in rows) == seal["probes"] == 8561
    nonempty = [r for r in rows if int(r["nonempty"])]
    tests = []
    for i, spec in enumerate(specs):
        subset = nonempty if spec[2] == "nonempty_equal" else rows
        delta = [float(r[f"d{i}"]) for r in subset]
        tests.append(dict(test=spec, **paired(delta, [int(r["group"]) for r in subset])))
    adjust(tests[1:])
    for got, expected in zip(tests, [report["primary"], *report["secondary"]], strict=True):
        assert got.keys() == expected.keys() and got["test"] == expected["test"]
        for key in got.keys() - {"test"}:
            np.testing.assert_allclose(got[key], expected[key], rtol=0, atol=1e-10)
    diag = read(HERE / "diagnostics.json")
    assert diag["seal"] == seal["predictions"]
    groups = defaultdict(Counter)
    domains = defaultdict(Counter)
    for r in nonempty:
        ranker, vote = int(r["ranker"]), int(r["vote"])
        assert ranker - vote == float(r["d0"])
        groups[r["plurality"]].update(n=1, full=ranker, vote=vote)
        domains[r["domain"]][ranker - vote] += 1
    assert set(groups) == {"tied", "unique", "no_nonempty"}
    for name, counts in groups.items():
        assert all(value == diag["counts"][name][k] for k, value in counts.items())
        print(name, counts["n"], "ranker", counts["full"], "plurality", counts["vote"])
    assert {k: [v[1], v[0], v[-1]] for k, v in domains.items()} == read(HERE / "verification.json")[
        "by_domain"
    ]
    print("Verified the primary contrast, eight secondary contrasts, and Figure 9 outcomes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-from",
        type=Path,
        help="Regenerate paired_queries.csv from the sealed run directory.",
    )
    args = parser.parse_args()
    if args.export_from:
        export(args.export_from)
    check()
