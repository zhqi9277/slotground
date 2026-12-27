"""Untrained current-first/latest-history controls over an existing candidate pool."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from slotground.grounding.evidence_state import CandidatePool, StateOption, value_key
from slotground.types import TaskInput

Fallback = Literal["reader", "reference", "selective_defaults"]
_WILDCARDS = {"", "dontcare", "dont care", "none", "null", "any"}


def priority_arguments(
    task: TaskInput,
    pool: CandidatePool,
    options: Mapping[str, Sequence[StateOption]],
    reader: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    fallback: Fallback = "reader",
    fill_history_only_when_missing: bool = False,
) -> dict[str, Any]:
    """Use current observations, then latest valid history, then fixed fallback.

    Latest is the supplied history's global turn order and then text position.
    Selection is restricted to the same states admitted by candidate construction.
    """
    arguments = dict(reference if fallback == "reference" else reader)
    schema = task.tool_schema.get("parameters") or task.tool_schema.get("input_schema") or {}
    properties = schema.get("properties", {})
    if fallback == "selective_defaults":
        for field, spec in properties.items():
            if field in arguments or "default" not in spec:
                continue
            default = spec["default"]
            if str(default).casefold().strip() not in _WILDCARDS:
                arguments[field] = default
    for field, choices in options.items():
        allowed = {(o.omit, value_key(o.value)) for o in choices if o.evidence_ids}
        observed = [
            o
            for o in pool.observations
            if o.slot == field and (o.operation == "remove", value_key(o.value)) in allowed
        ]
        current = [o for o in observed if o.evidence_id == "__current__"]
        if not current and fill_history_only_when_missing and field in reader:
            continue
        candidates = current or observed
        if not candidates:
            continue
        chosen = max(candidates, key=lambda o: (o.turn, o.span_end, o.span_start))
        if chosen.operation == "remove":
            arguments.pop(field, None)
        else:
            arguments[field] = chosen.value
    return arguments
