"""Post hoc sensitivity only. Choose a plurality tie breaker on dev before replaying it on test."""

from collections import Counter

from multiwoz import execute, make_row
from mw_models import MW
from rank import candidates, rules
from selection import HERE, read, write
from stats_paired import paired


def decide(args, outputs, policies):
    out = [tuple(sorted(r)) for r in outputs]
    votes = Counter(row for row in out if row)
    most = max(votes.values(), default=0)
    top = [i for i, row in enumerate(out) if votes[row] == most]
    distinct = len({out[i] for i in top})
    assert distinct > 0
    preferred = {"first": top[0]}
    for name, a in policies.items():
        j = args.index(a)
        preferred[name] = j if j in top else top[0]
        preferred["nearest_" + name] = min(
            top, key=lambda i: len(set(a.items()) ^ set(args[i].items()))
        )
    return distinct, {k: out[i] for k, i in preferred.items()}


def run():
    labels = {r["id"]: r["arguments"] for r in read(MW / "dev.labels.json")}
    totals = Counter()
    n = 0
    for q in read(MW / "dev.inputs.json"):
        gold = execute(q["domain"], labels[q["id"]])[1]
        if not gold:
            continue
        n += 1
        r = make_row(q)
        a = candidates(r)
        obs = [execute(q["domain"], b)[1] for b in a]
        _, pred = decide(a, obs, rules(r))
        totals.update({k: int(v == tuple(sorted(gold))) for k, v in pred.items()})
    choice = max(totals, key=totals.get)
    print("dev:", choice, n, totals[choice], flush=True)
    root = MW / "deduplicated"
    scores = read(root / "SCORES.json")
    preds = read(root / "PREDICTIONS.json")
    inputs = read(root / "test.inputs.json")
    groups = []
    d = []
    blocks = {True: Counter(), False: Counter()}
    for q, s, p in zip(inputs, scores, preds, strict=True):
        assert s["id"] == p["id"] == q["id"]
        if not s["gold_rows"]:
            continue
        distinct, pred = decide(p["candidates"], p["result_rows"], rules(make_row(q)))
        learned = s["scores"]["rank_vote"]["correct_nonempty"]
        baseline = s["scores"]["pool_plurality"]["correct_nonempty"]
        target = tuple(s["gold_rows"])
        assert baseline == int(pred["first"] == target)
        alt = int(pred[choice] == target)
        blocks[distinct > 1].update(n=1, learned=learned, original=baseline, alternative=alt)
        d.append(learned - alt)
        groups.append(p["source"])
    out = {
        "status": "post hoc sensitivity only",
        "dev_n": n,
        "dev_correct": dict(totals),
        "choice": choice,
        "unique": dict(blocks[False]),
        "tie": dict(blocks[True]),
        "test_contrast": paired(d, groups),
    }
    write(HERE / "ties.json", out)
    print(out)


if __name__ == "__main__":
    run()
