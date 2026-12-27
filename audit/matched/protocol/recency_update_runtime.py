"""Runtime helpers for the recency/update-aware SlotGround scorer."""

from __future__ import annotations

from typing import Any

import numpy as np

from learn_evidence_state_dev import option_features
from slotground.grounding.evidence_state import StateOption


def recency_value(
    option: StateOption, evidence_by_id: dict[str, Any], history_turns: int
) -> float:
    """Normalize the latest supporting turn to the available history."""
    if "__current__" in option.evidence_ids:
        return 1.0
    turns = [
        int(
            evidence_by_id[item_id]["turn"]
            if isinstance(evidence_by_id[item_id], dict)
            else evidence_by_id[item_id].turn
        )
        for item_id in option.evidence_ids
        if item_id in evidence_by_id
    ]
    if not turns or history_turns <= 1:
        return 0.0
    return min(1.0, (max(turns) - 1) / (history_turns - 1))


def option_features_recency_update(
    task,
    option: StateOption,
    choices,
    reader,
    reference,
    evidence_by_id: dict[str, Any],
    history_turns: int,
) -> np.ndarray:
    """20 frozen features plus recency, with update_relation left active."""
    base = option_features(task, option, choices, reader, reference)
    return np.append(base, recency_value(option, evidence_by_id, history_turns))
