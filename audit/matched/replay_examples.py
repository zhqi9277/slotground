"""Recompute Figure 3 from the released feature records with standard Python only."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"


def verify_files():
    frozen = json.loads((PROTOCOL / "FROZEN.json").read_text())
    expected = frozen["artifacts"] | frozen["cache_reuse"]["prompt_sha256"]
    for key, name in {
        "reader": "memory_fill.v1.jinja",
        "extractor": "record_candidates.v2.jinja",
        "self_refinement": "memory_self_refine.v1.jinja",
        "recency_model_sha256": "RECENCY_MODEL.json",
        "normalization_source_sha256": "candidate_augmentation.py",
        "replay_source_sha256": "replay_final_method_from_cached_generations.py",
    }.items():
        assert hashlib.sha256((PROTOCOL / name).read_bytes()).hexdigest() == expected[key]
    return frozen["method"]["revision_margin"]


def score(model, vector):
    z = model["intercept"]
    for i, (x, mean, scale, w) in enumerate(
        zip(vector, model["mean"], model["scale"], model["coef"], strict=True)
    ):
        z += w * ((0.0 if i in model["mask"] else x) - mean) / scale
    return 1 / (1 + math.exp(-max(-40, min(z, 40))))


def run():
    margin = verify_files()
    model = json.loads((PROTOCOL / "RECENCY_MODEL.json").read_text())["model"]
    data = json.loads((HERE / "diagnostics.json").read_text())
    assert margin == data["margin"] == 0.3
    for field, item in data["examples"].items():
        scores = {}
        for rec in item["feature_records"]:
            state = rec["state"]
            scores[state] = max(scores.get(state, 0.0), score(model, rec["vector"]))
        assert scores.keys() == item["scores"].keys()
        assert all(abs(v - item["scores"][k]) < 1e-12 for k, v in scores.items())
        ref, best = item["reference"], max(scores, key=scores.get)
        gain = scores[best] - scores[ref]
        decision = best if gain >= margin else ref
        assert abs(gain - item["gain"]) < 1e-12 and decision == item["decision"].casefold()
        print(f"{field}  gain {gain:.4f}  output {decision}  label {item['label']}")


if __name__ == "__main__":
    run()
