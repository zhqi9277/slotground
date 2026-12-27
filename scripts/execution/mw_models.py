"""Fit on MultiWOZ dev only. Out-of-fold selection on paired nonempty query outcomes."""

from multiwoz import derive, effective, execute, make_row, verify_sources
from selection import HERE, ORIGINAL, OUT, controls, metric, predict, read, train, write
from sklearn.model_selection import GroupKFold

MW = OUT / "mw"
VARIANTS = ["base", "speaker", "context"]
MARGINS = [0.0, 0.15, 0.30, 0.50]


def candidate_models(train_rows, labels):
    return {name: train(train_rows, labels, name) for name in VARIANTS}


def fixed(r):
    p = controls(r)
    p["v56_transfer"] = predict(r, ORIGINAL, "defaults", 0.30)
    p["new_transfer"] = predict(r, ORIGINAL, "selective", 0.15)
    return p


def measure(domain, args, gold, reference):
    status, result = execute(domain, args)
    ok = status == "ok"
    success = ok and result == reference
    f1, em = metric(gold, effective(domain, args)) if ok else (0.0, 0.0)
    den = len(result) + len(reference)
    return {
        "arg_f1": f1,
        "arg_em": em,
        "executed": int(ok),
        "empty": int(ok and not result),
        "both_empty": int(success and not result),
        "result_equal": int(success),
        "result_f1": 2 * len(reference & result) / den if den else float(ok),
        "correct_nonempty": int(success and bool(reference)),
        "gold_nonempty": int(bool(reference)),
        "incorrect_valid": int(ok and not success),
        "invalid": int(status == "invalid"),
        "exception": int(status == "sql_error"),
    }, result


def summary(metrics):
    n = len(metrics)
    ref_n = sum(v["gold_nonempty"] for v in metrics)
    totals = {k: sum(v[k] for v in metrics) for k in metrics[0]}
    return {
        "n": n,
        "gold_nonempty": ref_n,
        "nonempty_equal_pct": 100 * totals["correct_nonempty"] / ref_n if ref_n else None,
        "all_pct": {k: 100 * v / n for k, v in totals.items()},
        "counts": {k: v for k, v in totals.items() if k not in ("arg_f1", "result_f1")},
    }


def run():
    verify_sources()
    info = derive("dev", MW)
    rows = [make_row(q) for q in read(MW / "dev.inputs.json")]
    labels = {q["id"]: q["arguments"] for q in read(MW / "dev.labels.json")}
    groups = [r["source"] for r in rows]
    oof = []
    for fold, (tr, va) in enumerate(GroupKFold(5).split(rows, groups=groups)):
        assert {groups[i] for i in tr}.isdisjoint(groups[i] for i in va)
        models = candidate_models([rows[i] for i in tr], labels)
        for i in va:
            r = rows[i]
            domain = r["domain"]
            gold = labels[r["tid"]]
            status, ref = execute(domain, gold)
            assert status == "ok"
            p = fixed(r)
            p["v56_refit"] = predict(r, models["base"], "defaults", 0.30)
            for tag, model in models.items():
                for m in MARGINS:
                    p[f"{tag}_{m}"] = predict(r, model, "selective", m)
            scores = {name: measure(domain, args, gold, ref)[0] for name, args in p.items()}
            oof.append({"id": r["tid"], "fold": fold, "source": r["source"], "scores": scores})
        print("completed fold", fold, flush=True)
    table = {name: summary([o["scores"][name] for o in oof]) for name in oof[0]["scores"]}
    selected = {
        k: max(MARGINS, key=lambda m: table[f"{k}_{m}"]["nonempty_equal_pct"]) for k in VARIANTS
    }
    winner = max(VARIANTS, key=lambda k: table[f"{k}_{selected[k]}"]["nonempty_equal_pct"])
    for name, v in sorted(table.items(), key=lambda p: -p[1]["nonempty_equal_pct"]):
        print(
            name,
            *[
                round(x, 3)
                for x in (
                    v["nonempty_equal_pct"],
                    v["all_pct"]["arg_f1"],
                    v["all_pct"]["result_equal"],
                )
            ],
        )
    write(MW / "dev-oof.json", oof)
    write(
        HERE / "mw-dev.json",
        {"info": info, "results": table, "selected": selected, "winner": winner},
    )
    write(
        HERE / "mw-models.json",
        {"selected": selected, "winner": winner, "models": candidate_models(rows, labels)},
    )


if __name__ == "__main__":
    run()
