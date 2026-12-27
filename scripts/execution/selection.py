"""Shared options and normalization for the controls and rule-anchored scorers."""

# ruff: noqa: E402
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT / "outputs/analysis/sg-new-v1"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from evaluate_state_mechanism_dev import fill_defaults
from learn_evidence_state_dev import add_omission_options, choose_state, fit_model, probabilities
from recency_update_runtime import option_features_recency_update
from slotground.baselines.priority_state import priority_arguments
from slotground.eval.metrics import compare_task, normalize_value
from slotground.grounding.candidate_augmentation import (
    apply_safe_output_normalization,
    augment_safe_normalizations,
)
from slotground.grounding.evidence_state import build_options, value_key

MODEL = HERE.parent / "matched-audit/protocol/RECENCY_MODEL.json"
ORIGINAL = json.loads(MODEL.read_text())["model"]
MASK = (8, 10, 11)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(p):
    return json.loads(p.read_text())


def metric(target, args):
    obj = compare_task(target, args, ())
    return [2 * obj.hits / max(1, obj.gold + obj.predicted), int(obj.exact)]


def state(o):
    return (o.omit, "" if o.omit else value_key(o.value))


def agrees(o, args):
    return state(o) == (o.slot not in args, value_key(args[o.slot]) if o.slot in args else "")


def prepare(task, ev, roles, reader, pool, ext):
    ref = fill_defaults(task, reader)
    opts = add_omission_options(task, build_options(task, pool, ref), ref)
    normal = augment_safe_normalizations(task, ev, ext, pool)

    def norm(args):
        return apply_safe_output_normalization(args, pool, normal, ext)

    def rule(fallback):
        return priority_arguments(
            task, pool, opts, reader, ref, fallback=fallback, fill_history_only_when_missing=True
        )

    selective = rule("selective_defaults")
    controls = {"reader": reader, "defaults": ref, "plain": rule("reader"), "selective": selective}
    evid = {e.evidence_id: e for e in ev}
    n = len(roles)

    def who(eid):
        if eid == "__current__":
            return "user"
        return (
            roles[evid[eid].turn - 1].lower()
            if eid in evid and 0 < evid[eid].turn <= n
            else "unknown"
        )

    xs = {}
    for field, choices in opts.items():
        supports = defaultdict(set)
        for o in choices:
            supports[state(o)].update(o.evidence_ids)

        def position(eid):
            return n + 1 if eid == "__current__" else evid[eid].turn if eid in evid else -1

        all_ids = set().union(*supports.values())
        last = max(map(position, all_ids), default=-1)
        users = {i for i in all_ids if who(i) == "user"}
        latest_user = max(map(position, users), default=-1)
        conflict = sum(bool(s) for s in supports.values()) > 1
        xx = []
        for o in choices:
            ids = supports[state(o)]
            u = ids & users
            recent = max(map(position, ids), default=-1)
            base = option_features_recency_update(task, o, choices, reader, ref, evid, n)
            extra = [
                agrees(o, selective),
                bool(u),
                bool(ids - u),
                bool(u) and bool(ids - u),
                np.log1p(len(ids)),
                bool(ids) and recent == last,
                bool(u) and max(map(position, u)) == latest_user,
                bool(ids) and recent == n,
                conflict,
                conflict and agrees(o, selective),
                o.omit and bool(users),
                o.omit and bool(all_ids) and not users,
                o.omit and conflict,
                bool(ids) and recent < latest_user,
                o.omit and not all_ids,
                bool(ids) and not u and bool(users),
            ]
            xx.append(np.r_[base, extra])
        xs[field] = np.asarray(xx)
    return {"tid": task.task_id, "opts": opts, "x": xs, "controls": controls, "norm": norm}


def train(rows, labels, enhanced):
    xs = []
    ys = []
    weights = []
    dims = {True: 37, False: 21, "speaker": 37, "base": 21, "context": None}[enhanced]
    for r in rows:
        gold = labels[r["tid"]]
        for field, choices in r["opts"].items():
            for o, x in zip(choices, r["x"][field], strict=True):
                correct = (
                    field not in gold
                    if o.omit
                    else field in gold and normalize_value(o.value) == normalize_value(gold[field])
                )
                xs.append(x[:dims])
                ys.append(int(correct))
                weights.append(1 / len(choices))
    return fit_model(xs, ys, weights, MASK)


def predict(r, model, anchor="selective", margin=0.3):
    size = len(model["coef"])
    ps = {k: probabilities(model, x[:, :size]) for k, x in r["x"].items()}
    args = choose_state(r["opts"], ps, r["controls"][anchor], joint=False, min_gain=margin)
    return r["norm"](args)


def controls(r):
    return {k: r["norm"](v) for k, v in r["controls"].items()}
