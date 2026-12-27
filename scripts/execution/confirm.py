"""Separate protocol, annotated construction, label-free inference and evaluation processes."""

import argparse
import platform
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sklearn
from multiwoz import PIN, derive, execute, make_row, verify_sources
from mw_models import MW, fixed, measure, summary
from rank import featurize, policy_indices, rank
from selection import HERE, MODEL, ROOT, predict, read, sha, write
from stats_paired import DRAWS, SEED, adjust, paired

MAIN = ("rank_vote", "pool_plurality", "nonempty_equal")
OTHER = [
    ("rank_vote", "pool_plurality", "arg_f1"),
    ("rank_vote", "pool_plurality", "result_equal"),
    ("rank_vote", "rank_text", "nonempty_equal"),
    ("rank_vote", "rank_probe", "nonempty_equal"),
    ("rank_vote", "fallback_user_link", "nonempty_equal"),
    ("rank_text", "user_attr_train", "nonempty_equal"),
    ("context", "user_attr_train", "nonempty_equal"),
    ("v56_transfer", "selective", "nonempty_equal"),
]
FILES = [
    "selection.py",
    "rank.py",
    "mw_models.py",
    "multiwoz.py",
    "stats_paired.py",
    "confirm.py",
    "mw-models.json",
    "mw-dev.json",
    "rank-models.json",
    "rank-dev.json",
]
LIBS = [
    "scripts/learn_evidence_state_dev.py",
    "scripts/recency_update_runtime.py",
    "scripts/evaluate_state_mechanism_dev.py",
    "src/slotground/grounding/evidence_state.py",
    "src/slotground/grounding/candidate_augmentation.py",
    "src/slotground/baselines/priority_state.py",
    "src/slotground/eval/metrics.py",
]


def now():
    return datetime.now(UTC).isoformat()


def once(path, data):
    if path.exists():
        raise FileExistsError(path)
    write(path, data)


def artifacts():
    return {
        **{f: sha(HERE / f) for f in FILES},
        **{f: sha(ROOT / f) for f in LIBS},
        "original": sha(MODEL),
        "dev_sources": sha(MW / "dev.sources.json"),
        "dev_inputs": sha(MW / "dev.inputs.json"),
        "dev_labels": sha(MW / "dev.labels.json"),
    }


def check(root):
    p = read(root / "FROZEN.json")
    assert p["sha256"] == artifacts()
    return p


def freeze(root):
    if (root / "test.inputs.json").exists():
        raise FileExistsError("inputs already present")
    dev = read(HERE / "rank-dev.json")["results"]
    assert max(dev, key=lambda k: dev[k]["hits"]) == "rank_vote"
    assert (
        max((k for k in dev if not k.startswith("rank_")), key=lambda k: dev[k]["hits"])
        == "pool_plurality"
    )
    once(
        root / "FROZEN.json",
        {
            "utc": now(),
            "pin": PIN,
            "git_blobs": verify_sources(),
            "sha256": artifacts(),
            "primary": MAIN,
            "secondary_holm": OTHER,
            "estimand": (
                "Query macro average of exact row-set equality among queries with "
                "nonempty reference. Score failures as zero. Two-sided alpha 0.05. One "
                "primary. Eight secondary p-values Holm adjusted together. Pointwise "
                "percentile intervals. Other summaries descriptive."
            ),
            "cohort": (
                "Official MultiWOZ 2.2 test. Last qualifying find frame per dialogue and "
                "domain, with a nonwildcard constraint unchanged from the prior user "
                "state. Exclude malformed times and unresolved multivalues. No "
                "outcome-based task selection."
            ),
            "protocol": (
                "Local pre-evaluation freeze. No public preregistration. dev-only "
                "fivefold dialogue grouping. A frozen deterministic lexical front end "
                "and given domains. Test labels only for automatic construction and "
                "scoring after prediction sealing."
            ),
            "cost": (
                "Count distinct candidate calls per task, one read-only query per call. "
                "Reuse results in both rank_vote and pool_plurality. Exclude benchmark "
                "scoring and one-time schema/lexicon access. No LLM requests."
            ),
            "draws": DRAWS,
            "seed": SEED,
            "unit": "whole dialogue for bootstrap and sign flip",
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
    )


def construct(root):
    p = check(root)
    assert p["git_blobs"] == verify_sources()
    if (root / "test.inputs.json").exists():
        raise FileExistsError("cohort exists")
    info = derive("test", root)
    dev = read(MW / "dev.sources.json")
    test = read(root / "test.sources.json")
    overlaps = {k: len(set(dev[k]) & set(test[k])) for k in dev}

    def visible(path):
        return {
            (q["domain"], tuple((role, " ".join(t.lower().split())) for role, t in q["turns"]))
            for q in read(path)
        }

    overlaps["normalized_model_inputs"] = len(
        visible(MW / "dev.inputs.json") & visible(root / "test.inputs.json")
    )
    assert not any(overlaps.values()), overlaps
    once(
        root / "COHORT.json",
        {
            "utc": now(),
            "info": info,
            "dev_test_overlap": overlaps,
            "frozen": sha(root / "FROZEN.json"),
            "inputs": sha(root / "test.inputs.json"),
            "labels": sha(root / "test.labels.json"),
        },
    )
    print(info, overlaps, flush=True)


def infer(q, models, rankers):
    assert set(q) == {"id", "dialogue", "domain", "turns"}
    r = make_row(q)
    p = fixed(r)
    p["v56_refit"] = predict(r, models["models"]["base"], "defaults", 0.30)
    for tag, m in models["selected"].items():
        p[tag] = predict(r, models["models"][tag], "selective", m)
    # Compute no-probe predictions separately before looking at any candidate result.
    args0, x0, _ = featurize(q, r, False)
    text_i = rank(rankers["rank_text"], x0)
    args, x, outputs = featurize(q, r, True)
    assert args0 == args and np.array_equal(x0, x[:, :-31])
    ids = policy_indices(r, args, outputs)
    ids.update({k: rank(model, x) for k, model in rankers.items()})
    assert ids["rank_text"] == text_i
    for name, i in ids.items():
        if name in p:
            assert p[name] == args[i]
        p[name] = args[i]
    assert len({tuple(sorted(a.items())) for a in args}) == len(args)
    return {
        "id": q["id"],
        "source": q["dialogue"],
        "domain": q["domain"],
        "p": p,
        "probes": len(args),
        "candidates": args,
        "result_rows": [sorted(s) for s in outputs],
        "indices": ids,
    }


def seal(root):
    check(root)
    cohort = read(root / "COHORT.json")
    assert cohort["frozen"] == sha(root / "FROZEN.json") and cohort["inputs"] == sha(
        root / "test.inputs.json"
    )
    models = read(HERE / "mw-models.json")
    rankers = read(HERE / "rank-models.json")
    tasks = read(root / "test.inputs.json")
    rows = [infer(q, models, rankers) for q in tasks]
    assert len(rows) == cohort["info"]["n"] == len({r["id"] for r in rows})
    once(root / "PREDICTIONS.json", rows)
    once(
        root / "SEALED.json",
        {
            "utc": now(),
            "n": len(rows),
            "probes": sum(r["probes"] for r in rows),
            "cohort": sha(root / "COHORT.json"),
            "predictions": sha(root / "PREDICTIONS.json"),
        },
    )
    print("sealed", read(root / "SEALED.json"))


def evaluate(root):
    p = check(root)
    c = read(root / "COHORT.json")
    s = read(root / "SEALED.json")
    assert sha(root / "FROZEN.json") == c["frozen"] and sha(root / "COHORT.json") == s["cohort"]
    assert (
        sha(root / "PREDICTIONS.json") == s["predictions"]
        and sha(root / "test.labels.json") == c["labels"]
    )
    rows = read(root / "PREDICTIONS.json")
    gold = {q["id"]: q["arguments"] for q in read(root / "test.labels.json")}
    assert {r["id"] for r in rows} == gold.keys() and len(rows) == len(gold)
    for r in rows:
        g = gold[r["id"]]
        status, ref = execute(r["domain"], g)
        assert status == "ok"
        r["gold"] = g
        r["gold_rows"] = sorted(ref)
        r["scores"] = {}
        for name, a in r["p"].items():
            m, result = measure(r["domain"], a, g, ref)
            r["scores"][name] = m
            if name in r["indices"]:
                assert sorted(result) == r["result_rows"][r["indices"][name]]

    def tables(subset):
        return {name: summary([r["scores"][name] for r in subset]) for name in rows[0]["p"]}

    def contrast(spec):
        a, b, metric = spec
        subset = rows
        if metric == "nonempty_equal":
            subset = [r for r in rows if r["gold_rows"]]
            metric = "correct_nonempty"
        d = [r["scores"][a][metric] - r["scores"][b][metric] for r in subset]
        return {"test": spec, **paired(d, [r["source"] for r in subset])}

    primary = contrast(p["primary"])
    secondary = list(map(contrast, p["secondary_holm"]))
    adjust(secondary)
    scorefile = root / "SCORES.json"
    once(
        scorefile,
        [
            {k: v for k, v in r.items() if k not in ("result_rows", "candidates", "indices")}
            for r in rows
        ],
    )
    costs = [r["probes"] for r in rows]
    report = {
        "utc": now(),
        "summary": tables(rows),
        "domains": {
            d: tables([r for r in rows if r["domain"] == d])
            for d in sorted({r["domain"] for r in rows})
        },
        "primary": primary,
        "secondary": secondary,
        "probes": {
            "total": sum(costs),
            "mean": np.mean(costs),
            "median": float(np.median(costs)),
            "p95": np.quantile(costs, 0.95),
            "max": max(costs),
        },
        "scores": sha(scorefile),
        "sealed": sha(root / "SEALED.json"),
    }
    once(root / "RESULTS.json", report)
    for k, v in sorted(report["summary"].items(), key=lambda t: -t[1]["nonempty_equal_pct"]):
        print(k, round(v["nonempty_equal_pct"], 2), round(v["all_pct"]["arg_f1"], 2))
    print(primary, secondary, report["probes"])


if __name__ == "__main__":
    steps = {"freeze": freeze, "construct": construct, "seal": seal, "evaluate": evaluate}
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=steps)
    parser.add_argument("--dir", type=Path, default=MW / "confirmation")
    a = parser.parse_args()
    steps[a.step](a.dir)
