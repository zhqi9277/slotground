"""Learn a pairwise ranking of grounded calls using row-set equality on dev dialogues."""

import re
from collections import Counter

import numpy as np
from multiwoz import execute, make_row
from mw_models import MW
from selection import HERE, agrees, metric, read, write
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

LINKS = ("departure", "destination")


def rules(r):
    c = r["controls"]
    d = r["domain"]
    fill = c["selective"]
    rules = {"reader": c["reader"], "scoped_user": c["scoped_user"], "selective": fill}
    for tag, base in [("user", c["reader"]), ("scoped", c["scoped_user"])]:
        for k, fields in [
            ("name", ("name",)),
            ("link", ("name", *LINKS)),
            ("train", LINKS),
            ("attr", ("name",) if d == "attraction" else ()),
            ("attr_train", ("name",) if d == "attraction" else LINKS),
        ]:
            rules[tag + "_" + k] = {**{key: v for key, v in fill.items() if key in fields}, **base}
    return rules


def key(a):
    return tuple(sorted(a.items()))


def candidates(r):
    """Fixed pool of rule calls and single-slot changes. No access to gold."""
    base = rules(r)
    proposals = list(base.values())
    for start in ("reader", "scoped_user", "user_attr_train"):
        for field, choices in r["opts"].items():
            for o in choices:
                a = base[start].copy()
                if o.omit:
                    a.pop(field, None)
                elif o.value != "dontcare":
                    a[field] = o.value
                else:
                    continue
                proposals.append(a)
    return [dict(items) for items in dict.fromkeys(map(key, proposals))]


def featurize(q, r, probe=True):
    base = rules(r)
    args = candidates(r)
    domain = r["domain"]
    turns = q["turns"]
    outputs = []
    if probe:
        for a in args:
            status, res = execute(domain, a)
            assert status == "ok"
            outputs.append(res)
    indicators = []
    for text in (turns[-1][1], " ".join(t[1] for t in turns[-3:] if t[0] == "user")):
        indicators.extend(
            bool(re.search(rx, text, re.I))
            for rx in (
                r"\b(address|postcode|post code|phone|number|fee|contact)\b",
                r"\b(it|there|their|that|this|sounds|great|perfect|thanks|yes|book)\b",
                r"\b(other|another|instead|else|different|rather|both|any|don.t care)\b",
            )
        )
    features = []
    probe_features = []
    for j, a in enumerate(args):
        row = [len(a), not a, *[a == v for v in base.values()]]
        blocks = []
        for field, opts in r["opts"].items():
            match = [i for i, o in enumerate(opts) if agrees(o, a)]
            support = [i for i, o in enumerate(opts) if o.evidence_ids]
            on = field in a
            # The state is scored by pooled evidence, not its entity or dialogue identity.
            selected = r["x"][field][match].max(0) if match else np.zeros(64)
            hist = r["x"][field][support].max(0) if support else np.zeros(64)
            vals = [
                on,
                on and a.get(field) == base["reader"].get(field),
                on and a.get(field) == base["scoped_user"].get(field),
                on and a.get(field) == base["selective"].get(field),
                not on and field in base["reader"],
                not on and field in base["selective"],
                on and field not in base["reader"],
                on and field not in base["scoped_user"],
            ]
            vals.extend(
                selected[[5, 20, 22, 23, 24, 25, 26, 27, 28, 29, 38, 39, 40, 41, 42, 43, 44, 47]]
            )
            vals.extend([not on and bool(hist[k]) for k in (22, 23, 28, 29, 38, 41)])
            blocks.append(np.asarray(vals, dtype=float))
        blocks = np.array(blocks)
        row.extend(blocks.sum(0))
        fields = list(r["opts"])
        active = np.asarray([a.get(f) is not None for f in fields])
        for keys in [
            ("name",),
            ("area", "pricerange"),
            ("type",),
            LINKS,
            ("arriveby", "leaveat"),
            ("internet", "parking", "stars"),
            ("food", "day"),
        ]:
            ids = [i for i, f in enumerate(fields) if f in keys]
            row.extend(blocks[ids, :12].sum(0))
        name = "name" in a
        added = name and "name" not in base["reader"]
        row.extend([added * z for z in indicators])
        row.extend([name and domain == d for d in ("restaurant", "attraction", "hotel")])
        row.extend([len(a) == 1, bool(active.any()) and not name])
        features.append(row)
        if probe:
            res = outputs[j]
            count = len(res)
            b = [not count, count == 1, np.log1p(count), name and count == 1, name and not count]
            for other in ("reader", "scoped_user", "selective", "user_attr_train"):
                ref = outputs[args.index(base[other])]
                b.extend(
                    [
                        res == ref,
                        res < ref,
                        res > ref,
                        bool(res) and not ref,
                        len(res & ref) / max(1, len(res | ref)),
                    ]
                )
            probe_features.append(b)
    x = np.asarray(features, dtype=float)
    if probe:
        # Count equivalent nonempty outcomes among distinct argument mappings.
        votes = Counter(frozenset(v) for v in outputs if v)
        high = max(votes.values(), default=0)
        for res, features in zip(outputs, probe_features, strict=True):
            n = votes[frozenset(res)]
            features.extend(
                [
                    n > 0 and n == high,
                    n > 1,
                    np.log1p(n),
                    n / len(outputs),
                    sum(res < other for other in outputs) / len(outputs),
                    sum(res > other for other in outputs) / len(outputs),
                ]
            )
        x = np.column_stack((x, np.asarray(probe_features)))
    return args, x, outputs


def fit(records, mode):
    design = []
    weights = []
    for rec in records:
        _, x, _, y = rec
        if mode == "rank_text":
            x = x[:, :-31]
        if mode == "rank_probe":
            x = x[:, :-6]
        correct = x[y]
        wrong = x[~y]
        if not len(correct) or not len(wrong):
            continue
        diff = (correct[:, None, :] - wrong[None, :, :]).reshape(-1, x.shape[1])
        design.append(diff)
        weights.extend([1 / len(diff)] * len(diff))
    mat = np.vstack(design)
    lab = np.ones(len(mat))
    w = np.array(weights) * 0.5
    lr = LogisticRegression(C=0.1, fit_intercept=False, max_iter=1000).fit(
        np.vstack([mat, -mat]), np.r_[lab, 1 - lab], sample_weight=np.r_[w, w]
    )
    return {"coef": lr.coef_[0].tolist(), "informative_queries": len(design), "pairs": len(mat)}


def rank(model, x):
    weights = np.asarray(model["coef"])
    return int(np.argmax(x[:, : len(weights)] @ weights))


def policy_indices(r, args, outputs):
    by_rule = {k: args.index(v) for k, v in rules(r).items()}
    # If empty, fall back to the first nonempty call in a fixed rule-first order.
    best = next((i for i, res in enumerate(outputs) if res), 0)
    fallback = {"fallback_" + k: i if outputs[i] else best for k, i in by_rule.items()}
    nonempty = [i for i, v in enumerate(outputs) if v] or [0]
    votes = Counter(frozenset(outputs[i]) for i in by_rule.values() if outputs[i])
    all_votes = Counter(frozenset(outputs[i]) for i in nonempty)
    ordered = {
        "plurality": max(nonempty, key=lambda i: votes[frozenset(outputs[i])]),
        "pool_plurality": max(nonempty, key=lambda i: all_votes[frozenset(outputs[i])]),
        "most_constraints": max(nonempty, key=lambda i: len(args[i])),
        "smallest_set": min(nonempty, key=lambda i: len(outputs[i])),
    }
    return {**by_rule, **fallback, **ordered}


def run():
    x = read(MW / "dev.inputs.json")
    gold = {i["id"]: i["arguments"] for i in read(MW / "dev.labels.json")}
    records = []
    target = []
    groups = []
    indices = []
    for q in x:
        r = make_row(q)
        args, feats, outputs = featurize(q, r)
        status, g = execute(r["domain"], gold[q["id"]])
        assert status == "ok"
        y = np.array([res == g for res in outputs])
        records.append((args, feats, outputs, y))
        target.append(bool(g))
        groups.append(q["dialogue"])
        indices.append(policy_indices(r, args, outputs))
    folds = []
    for fold, (tr, va) in enumerate(GroupKFold(5).split(records, groups=groups)):
        assert {groups[i] for i in tr}.isdisjoint(groups[i] for i in va)
        for probe in ("rank_text", "rank_probe", "rank_vote"):
            model = fit([records[i] for i in tr], probe)
            for i in va:
                indices[i][probe] = rank(model, records[i][1])
        folds.append([x[i]["id"] for i in va])
        print("fold", fold, flush=True)
    results = {}
    n = sum(target)
    for tag in indices[0]:
        hits = sum(
            int(rec[3][ids[tag]])
            for rec, ids, ok in zip(records, indices, target, strict=True)
            if ok
        )
        f1 = np.mean(
            [
                metric(gold[q["id"]], rec[0][ids[tag]])[0]
                for q, rec, ids in zip(x, records, indices, strict=True)
            ]
        )
        results[tag] = {"hits": hits, "nonempty_equal_pct": 100 * hits / n, "arg_f1_pct": 100 * f1}
    for tag, v in sorted(results.items(), key=lambda kv: -kv[1]["hits"]):
        print(tag, round(v["nonempty_equal_pct"], 3), round(v["arg_f1_pct"], 3))
    write(MW / "rank-folds.json", folds)
    write(
        HERE / "rank-dev.json",
        {
            "n": len(x),
            "nonempty": n,
            "results": results,
            "queries": sum(len(r[0]) for r in records),
        },
    )
    write(
        HERE / "rank-models.json",
        {mode: fit(records, mode) for mode in ("rank_text", "rank_probe", "rank_vote")},
    )


if __name__ == "__main__":
    run()
