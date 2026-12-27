#!/usr/bin/env python
"""Rebuild final SlotGround predictions from identity-checked saved generations."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "outputs/reruns/v54-siliconflow-20261223"
DATA_DIR = RUN_ROOT / "outputs/data/ieee-access-20261202-sgd-test-all-eligible"
PREDICTION_DIR = (
    RUN_ROOT
    / "outputs/analysis/ieee-access-20261202-sgd-test-all-eligible-20261223"
)
MODEL_PATH = (
    RUN_ROOT
    / "outputs/analysis/ieee-access-20261202-sgd-recency-transfer-20261223"
    / "RECENCY_MODEL.json"
)
OUTPUT = ROOT / "outputs/analysis/ieee-access-20261202-final-method-sgd-cache-replay-20261224"

sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(RUN_ROOT / "scripts"),
]

from learn_evidence_state_dev import choose_state, probabilities  # noqa: E402
from paper_runtime import atomic_json, digest  # noqa: E402
from recency_update_runtime import option_features_recency_update  # noqa: E402
from slotground.eval.metrics import compare_task  # noqa: E402
from slotground.grounding.candidate_augmentation import (  # noqa: E402
    apply_safe_output_normalization,
    augment_safe_normalizations,
)
from slotground.grounding.evidence_state import (  # noqa: E402
    ObservationOutput,
    StateOption,
    augment_literal_fields,
    ground_observations,
)
from slotground.types import EvidenceItem, TaskInput  # noqa: E402

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261224


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_options(values: dict) -> dict:
    return {
        slot: tuple(
            StateOption(**{**option, "evidence_ids": tuple(option["evidence_ids"])})
            for option in options
        )
        for slot, options in values.items()
    }


def task_scores(gold: dict, prediction: dict) -> tuple[float, float]:
    result = compare_task(gold, prediction, ())
    denominator = result.predicted + result.gold
    f1 = 2 * result.hits / denominator if denominator else 0.0
    return f1, float(result.exact)


def paired_cluster_summary(
    differences: list[float], dialogue_ids: list[str]
) -> dict[str, float | int | list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for dialogue_id, difference in zip(dialogue_ids, differences, strict=True):
        grouped[dialogue_id].append(difference)

    names = sorted(grouped)
    sums = np.asarray([sum(grouped[name]) for name in names], dtype=float)
    sizes = np.asarray([len(grouped[name]) for name in names], dtype=float)
    mean = float(np.mean(differences))
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    indices = rng.integers(0, len(names), size=(BOOTSTRAP_N, len(names)))
    estimates = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    signs = rng.choice([-1, 1], size=(BOOTSTRAP_N, len(names)))
    null = (signs * sums).sum(axis=1) / sizes.sum()

    return {
        "mean_delta_pp": 100 * mean,
        "ci95_pp": [
            100 * float(np.quantile(estimates, 0.025)),
            100 * float(np.quantile(estimates, 0.975)),
        ],
        "cluster_signflip_p_unadjusted": float(
            (1 + np.sum(np.abs(null) >= abs(mean) - 1e-12)) / (BOOTSTRAP_N + 1)
        ),
        "n_tasks": len(differences),
        "n_dialogues": len(names),
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    input_path = DATA_DIR / "all-eligible.inputs.jsonl"
    labels_path = DATA_DIR / "all-eligible.evaluation.jsonl"
    frozen_source_path = PREDICTION_DIR / "FROZEN.json"
    completed_source_path = PREDICTION_DIR / "PREDICTIONS_COMPLETE.json"
    frozen_source = json.loads(frozen_source_path.read_text())
    completed_source = json.loads(completed_source_path.read_text())
    input_rows = read_jsonl(input_path)

    if len(input_rows) != 1824:
        raise ValueError(f"Expected 1,824 frozen calls, found {len(input_rows)}")
    if sha(input_path) != frozen_source["files"]["task_inputs"]:
        raise ValueError("Saved inputs do not match the original frozen request identity")
    if completed_source["n"] != len(input_rows):
        raise ValueError("Saved generation cache is incomplete")

    model_payload = json.loads(MODEL_PATH.read_text())
    model = model_payload["model"]
    if model_payload["protocol"]["fixed_threshold"] != 0.3:
        raise ValueError("The frozen decision margin changed")

    method_manifest = {
        "status": "frozen_before_prediction_replay",
        "method": {
            "candidate_selection": "development-fitted logistic scorer with support recency",
            "support_recency": "latest supporting turn normalized by full history length",
            "normalization": "schema-directed, evidence-preserving surface conversion",
            "revision_margin": 0.3,
            "fitted_development_tasks": model_payload["protocol"]["fitting_tasks"],
        },
        "queue": {
            "dataset": "official SGD Test",
            "tasks": len(input_rows),
            "input_sha256": sha(input_path),
            "source_generation_freeze_sha256": sha(frozen_source_path),
            "source_generation_completion_sha256": sha(completed_source_path),
        },
        "cache_reuse": {
            "reader_and_extractor_task_records": len(input_rows),
            "new_llm_calls": 0,
            "request_identity": frozen_source["request_identities"],
            "prompt_sha256": frozen_source["prompt_sha256"],
            "provider_route": frozen_source["model_version"]["request_route"],
            "immutable_weights_snapshot_verified": False,
        },
        "artifacts": {
            "recency_model_sha256": sha(MODEL_PATH),
            "normalization_source_sha256": sha(
                ROOT / "src/slotground/grounding/candidate_augmentation.py"
            ),
            "replay_source_sha256": sha(Path(__file__)),
        },
        "label_blind_prediction_replay": True,
    }

    output_dir = OUTPUT
    output_dir.mkdir(parents=True)
    atomic_json(output_dir / "FROZEN.json", method_manifest)

    predictions: list[dict] = []
    baseline_predictions: dict[str, dict[str, dict]] = defaultdict(dict)

    for row in input_rows:
        task = TaskInput.model_validate(row["task"])
        key = digest(task.task_id)
        case_path = PREDICTION_DIR / "cases" / f"{key}.json"
        extraction_path = PREDICTION_DIR / "extractions" / f"{key}.json"
        if not case_path.is_file() or not extraction_path.is_file():
            raise ValueError(f"Missing cached generation for {task.task_id}")

        case = json.loads(case_path.read_text())
        if case["identity"] != completed_source["identity"]:
            raise ValueError(f"Cached generation identity mismatch for {task.task_id}")
        if case["task_hash"] != digest(row["task"]):
            raise ValueError(f"Cached task input mismatch for {task.task_id}")
        extraction_data = json.loads(extraction_path.read_text())

        evidence = tuple(
            EvidenceItem.model_validate(item) for item in case["selected_evidence"]
        )
        extraction = ObservationOutput.model_validate(extraction_data["output"])
        options = read_options(case["candidate_pool"])
        reader = case["predictions"]["retrieved_reader"]["tool_call"]["arguments"]
        reference = case["predictions"]["reader_plus_defaults"]["tool_call"]["arguments"]
        evidence_by_id = {item.evidence_id: item for item in evidence}
        history_turns = int(case["full_history_turns"])

        scorer_probabilities = {
            slot: probabilities(
                model,
                np.asarray(
                    [
                        option_features_recency_update(
                            task,
                            option,
                            choices,
                            reader,
                            reference,
                            evidence_by_id,
                            history_turns,
                        )
                        for option in choices
                    ]
                ),
            )
            for slot, choices in options.items()
        }
        selected = choose_state(
            options, scorer_probabilities, reference, joint=False, min_gain=0.3
        )

        base_pool = augment_literal_fields(
            task, evidence, ground_observations(task, evidence, extraction)
        )
        normalized_pool = augment_safe_normalizations(
            task, evidence, extraction, base_pool
        )
        final_arguments = apply_safe_output_normalization(
            selected, base_pool, normalized_pool, extraction
        )

        predictions.append(
            {
                "task_id": task.task_id,
                "arguments": final_arguments,
                "pre_normalization_arguments": selected,
            }
        )
        for name, result in case["predictions"].items():
            baseline_predictions[name][task.task_id] = result["tool_call"]["arguments"]

    sealed_path = output_dir / "PREDICTIONS_SEALED.jsonl"
    sealed_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions)
    )
    prediction_hash = sha(sealed_path)
    atomic_json(
        output_dir / "PREDICTIONS_COMPLETE.json",
        {
            "status": "predictions_sealed_before_label_read",
            "n": len(predictions),
            "predictions_sha256": prediction_hash,
            "labels_loaded": False,
        },
    )

    labels = {row["task_id"]: row for row in read_jsonl(labels_path)}
    if set(labels) != {row["task_id"] for row in predictions}:
        raise ValueError("Prediction and evaluation task IDs differ")

    method_scores: dict[str, dict[str, tuple[float, float]]] = {
        "slotground": {},
        **{name: {} for name in baseline_predictions},
    }
    for row in predictions:
        task_id = row["task_id"]
        gold = labels[task_id]["arguments"]
        method_scores["slotground"][task_id] = task_scores(gold, row["arguments"])
        for name, rows in baseline_predictions.items():
            method_scores[name][task_id] = task_scores(gold, rows[task_id])

    task_ids = [row["task_id"] for row in predictions]
    metrics = {}
    for name, scores in method_scores.items():
        metrics[name] = {
            "f1_percent": 100 * float(np.mean([scores[task_id][0] for task_id in task_ids])),
            "em_percent": 100 * float(np.mean([scores[task_id][1] for task_id in task_ids])),
            "n_tasks": len(task_ids),
        }

    dialogue_ids = [labels[task_id]["dialogue_id"] for task_id in task_ids]
    paired = {}
    for name in method_scores:
        if name == "slotground":
            continue
        paired[name] = paired_cluster_summary(
            [
                method_scores["slotground"][task_id][0] - method_scores[name][task_id][0]
                for task_id in task_ids
            ],
            dialogue_ids,
        )

    changed = sum(
        row["arguments"] != row["pre_normalization_arguments"] for row in predictions
    )
    report = {
        "status": "complete",
        "protocol": {
            "method": "standalone final SlotGround algorithm",
            "input_generations_reused": len(input_rows),
            "new_llm_calls": 0,
            "predictions_sealed_before_label_read": True,
            "independent_confirmation": False,
            "evaluation_scope": (
                "Full official SGD Test queue. Earlier analyses of this queue informed "
                "algorithm development, so this replay is a reproducibility and "
                "exploratory-result audit."
            ),
        },
        "n_tasks": len(task_ids),
        "metrics": metrics,
        "paired_f1_slotground_minus_baseline": paired,
        "normalization_changed_tasks": changed,
        "normalization_source_sha256": sha(
            ROOT / "src/slotground/grounding/candidate_augmentation.py"
        ),
        "input_sha256": sha(input_path),
        "label_sha256": sha(labels_path),
        "sealed_prediction_sha256": prediction_hash,
    }
    atomic_json(output_dir / "REPORT.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
