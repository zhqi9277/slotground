"""Pre-inference amendment after the source overlap guard fired. Does not change a model or test."""

import argparse
from collections import Counter
from pathlib import Path

from confirm import check, now, once
from multiwoz import DATA, verify_sources
from mw_models import MW
from selection import read, sha


def normalized(turns):
    return tuple((role.lower(), " ".join(text.casefold().split())) for role, text in turns)


def dialogue_texts(split):
    return {
        d["dialogue_id"]: normalized((t["speaker"], t["utterance"]) for t in d["turns"])
        for file in sorted((DATA / split).glob("dialogues_*.json"))
        for d in read(file)
    }


def amend(original, dest):
    assert not any(
        (original / f).exists() for f in ["PREDICTIONS.json", "SEALED.json", "RESULTS.json"]
    )
    frozen = check(original)
    assert verify_sources() == frozen["git_blobs"]
    once(dest / "FROZEN.json", frozen)
    assert sha(original / "FROZEN.json") == sha(dest / "FROZEN.json")
    once(
        dest / "AMENDMENT.json",
        {
            "utc": now(),
            "reason": (
                "Construction stopped on 2 shared full texts and 3 matching visible "
                "inputs across dev/test despite disjoint IDs. No test predictions made. "
                "No test scores read."
            ),
            "rule": (
                "Remove entire test dialogues matching dev IDs, normalized full dialogue "
                "text, or normalized visible given-tool inputs. For internal collisions "
                "keep lexicographically first eligible dialogue. Preserve the frozen "
                "scorer, hypotheses, thresholds, candidate construction and metrics."
            ),
            "sha256": sha(Path(__file__)),
            "original_freeze": sha(original / "FROZEN.json"),
            "raw_inputs": sha(original / "test.inputs.json"),
            "raw_labels": sha(original / "test.labels.json"),
        },
    )
    old = dialogue_texts("dev")
    new = dialogue_texts("test")
    known = set(old.values())
    old_ids = set(old)
    rows = read(original / "test.inputs.json")
    dev = read(MW / "dev.inputs.json")

    def inputs(q):
        return (q["domain"], normalized(q["turns"]))

    previous = {inputs(q) for q in dev}
    seen = set()
    seen_inputs = set()
    dropped = {}
    kept = set()
    for did in sorted({q["dialogue"] for q in rows}):
        visible = {inputs(q) for q in rows if q["dialogue"] == did}
        if did in old_ids or new[did] in known or visible & previous:
            dropped[did] = "dev overlap"
        elif new[did] in seen or visible & seen_inputs:
            dropped[did] = "within test"
        else:
            kept.add(did)
            seen.add(new[did])
            seen_inputs.update(visible)
    cleaned = [q for q in rows if q["dialogue"] in kept]
    ids = {q["id"] for q in cleaned}
    assert len(ids) == len(cleaned) == len(seen_inputs) and len(kept) == len(seen)
    assert not (known & seen or old_ids & kept or previous & seen_inputs)
    assert {q["dialogue"] for q in cleaned} == kept
    labels = [q for q in read(original / "test.labels.json") if q["id"] in ids]
    assert len(labels) == len(ids)
    once(dest / "test.inputs.json", cleaned)
    once(dest / "test.labels.json", labels)
    once(
        dest / "COHORT.json",
        {
            "utc": now(),
            "info": {
                "raw_n": len(rows),
                "n": len(cleaned),
                "raw_selected_dialogues": len(kept) + len(dropped),
                "selected_dialogues": len(kept),
                "dropped": dropped,
                "domains": Counter(q["domain"] for q in cleaned),
            },
            "dev_test_overlap": {"ids": 0, "normalized_text": 0, "normalized_model_inputs": 0},
            "amendment": sha(dest / "AMENDMENT.json"),
            "frozen": sha(dest / "FROZEN.json"),
            "inputs": sha(dest / "test.inputs.json"),
            "labels": sha(dest / "test.labels.json"),
        },
    )
    print(read(dest / "COHORT.json")["info"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=MW / "confirmation")
    parser.add_argument("--dest", type=Path, default=MW / "deduplicated")
    a = parser.parse_args()
    amend(a.original, a.dest)
