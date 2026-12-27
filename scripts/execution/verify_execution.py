"""Verify hashes, row sets, vote baseline and paired outcomes without importing the model code."""

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
VENDOR = ROOT / "outputs/vendor/multiwoz-fe0c8e65"
RUN = ROOT / "outputs/analysis/sg-new-v1/mw/deduplicated"


def load(name):
    return json.loads((RUN / name).read_text())


def check(name, h):
    assert hashlib.sha256((RUN / name).read_bytes()).hexdigest() == h


@lru_cache(None)
def table(domain):
    db = sqlite3.connect((VENDOR / "db" / f"{domain}-dbase.db").as_uri() + "?mode=ro", uri=True)
    cur = db.execute(f"SELECT rowid,* FROM {domain}")
    fields = [col[0].lower() for col in cur.description[1:]]
    result = [(r[0], {k: str(v).lower() for k, v in zip(fields, r[1:], strict=True)}) for r in cur]
    db.close()
    return result


@lru_cache(None)
def column(domain, k, v):
    def satisfies(value):
        if k == "arriveby":
            return value < v
        if k == "leaveat":
            return value > v
        return value == v

    return {i for i, row in table(domain) if satisfies(row[k])}


@lru_cache(None)
def all_ids(domain):
    return {i for i, row in table(domain)}


def select(domain, args):
    valid = all_ids(domain).copy()
    for k, v in args.items():
        if v == "dontcare":
            continue
        valid.intersection_update(column(domain, k, v.lower()))
    return valid


def verify():
    c = load("COHORT.json")
    s = load("SEALED.json")
    result = load("RESULTS.json")
    for name, h in [
        ("FROZEN.json", c["frozen"]),
        ("AMENDMENT.json", c["amendment"]),
        ("COHORT.json", s["cohort"]),
        ("test.inputs.json", c["inputs"]),
        ("test.labels.json", c["labels"]),
        ("PREDICTIONS.json", s["predictions"]),
        ("SEALED.json", result["sealed"]),
        ("SCORES.json", result["scores"]),
    ]:
        check(name, h)
    labels = {item["id"]: item["arguments"] for item in load("test.labels.json")}
    calls = load("PREDICTIONS.json")
    scores = load("SCORES.json")
    deltas = defaultdict(int)
    gains = Counter()
    domains = defaultdict(Counter)
    counts = Counter()
    audit = []
    assert len(calls) == len(labels) == len(scores) == s["n"]
    for r, v in zip(calls, scores, strict=True):
        assert r["id"] == v["id"] and r["p"] == v["p"]
        d = r["domain"]
        ref = select(d, labels[r["id"]])
        assert sorted(ref) == v["gold_rows"]
        obs = [select(d, p) for p in r["candidates"]]
        assert list(map(sorted, obs)) == r["result_rows"]
        votes = Counter(tuple(sorted(i)) for i in obs if i)
        best = votes.most_common(1)[0][0] if votes else ()
        assert tuple(sorted(select(d, r["p"]["pool_plurality"]))) == best
        counts["probes"] += len(obs)
        for name, p in r["p"].items():
            got = select(d, p)
            m = v["scores"][name]
            counts["evaluated"] += 1
            assert m["result_equal"] == (got == ref) and m["executed"] == 1
            assert m["correct_nonempty"] == int(bool(ref) and got == ref)
            assert m["empty"] == (not got)
        a = v["scores"]["rank_vote"]
        b = v["scores"]["pool_plurality"]
        diff = a["result_equal"] - b["result_equal"]
        if ref:
            deltas[r["source"]] += diff
            gains[diff] += 1
            domains[d][diff] += 1
            if diff:
                audit.append(
                    {
                        "task_id": r["id"],
                        "domain": d,
                        "win": diff == 1,
                        "gold": labels[r["id"]],
                        "vote": r["p"]["pool_plurality"],
                        "learned": r["p"]["rank_vote"],
                        "rows_gold": len(ref),
                        "rows_vote": len(best),
                        "rows_learned": len(select(d, r["p"]["rank_vote"])),
                    }
                )
    t = result["primary"]
    assert (
        len(deltas) == t["sources"]
        and gains[1] == t["wins"]
        and gains[-1] == t["losses"]
        and sum(gains.values()) == t["n"]
    )
    assert abs(sum(deltas.values()) / t["n"] * 100 - t["delta_pp"]) < 1e-9
    # Exact two-sided null via integer convolution, ignoring all zero-contribution dialogues.
    hist = Counter({0: 1})
    for z in deltas.values():
        if z:
            updated = Counter()
            for k, n in hist.items():
                updated[k + z] += n
                updated[k - z] += n
            hist = updated
    p = sum(n for k, n in hist.items() if abs(k) >= abs(sum(deltas.values()))) / sum(hist.values())
    out = {
        "checks": dict(counts),
        "wins_ties_losses": [gains[1], gains[0], gains[-1]],
        "by_domain": {k: [v[1], v[0], v[-1]] for k, v in domains.items()},
        "exact_signflip_p": p,
        "changed_outcomes": audit,
    }
    print({k: v for k, v in out.items() if k != "changed_outcomes"})
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    verify()
