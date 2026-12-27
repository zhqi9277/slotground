"""Deterministic, provenance-preserving candidate augmentation.

This module is deliberately separate from the frozen decoder.  It adds only
values that can be obtained from an already extracted surface span by a
schema-directed, reversible conversion.  The original evidence id and quote
are retained on every augmented observation.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any
from urllib.parse import quote as url_quote

from slotground.grounding.compile_state import validate_parameter_value
from slotground.grounding.evidence_state import (
    CandidatePool,
    Observation,
    ObservationOutput,
    ground_observations,
    value_key,
)
from slotground.types import EvidenceItem, TaskInput


_LANGUAGE_CODES = {
    "arabic": "ar",
    "chinese": "zh",
    "dutch": "nl",
    "english": "en",
    "french": "fr",
    "german": "de",
    "hindi": "hi",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
    "turkish": "tr",
}

_COUNTRY_CODES = {
    "argentina": "AR",
    "australia": "AU",
    "austria": "AT",
    "belgium": "BE",
    "brazil": "BR",
    "canada": "CA",
    "china": "CN",
    "denmark": "DK",
    "finland": "FI",
    "france": "FR",
    "germany": "DE",
    "greece": "GR",
    "india": "IN",
    "ireland": "IE",
    "italy": "IT",
    "japan": "JP",
    "mexico": "MX",
    "netherlands": "NL",
    "new zealand": "NZ",
    "norway": "NO",
    "portugal": "PT",
    "singapore": "SG",
    "south africa": "ZA",
    "south korea": "KR",
    "spain": "ES",
    "sweden": "SE",
    "switzerland": "CH",
    "taiwan": "TW",
    "united kingdom": "GB",
    "united states": "US",
}

_STATE_CODES = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
}

_ORDINAL = re.compile(r"(?i)\b(\d{1,2})(st|nd|rd|th)\b")
_DURATION = re.compile(
    r"(?i)\b(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>day|days|week|weeks|month|months)\b"
)


def _norm(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def _kind(spec: dict[str, Any]) -> str:
    kind = spec.get("type")
    if isinstance(kind, list):
        return str(kind[0]) if kind else ""
    return str(kind or "")


def _description_markers(slot: str, spec: dict[str, Any]) -> str:
    return f"{slot} {spec.get('description', '')}".casefold()


def _parse_date(surface: str) -> str | None:
    cleaned = _ORDINAL.sub(r"\1", surface).replace(" of ", " ")
    for fmt in (
        "%B %d %Y",
        "%b %d %Y",
        "%m/%d/%Y",
        "%Y-%m-%d",
        "%d %B %Y",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(cleaned.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_time(surface: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", surface.strip()).upper()
    for fmt in ("%I:%M %p", "%I %p", "%I:%M%p", "%I%p", "%H:%M"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%H:%M")
        except ValueError:
            continue
    return None


def _parse_duration(surface: str) -> int | float | None:
    lowered = surface.casefold().strip()
    if lowered in {"a week", "one week", "an entire week", "the entire week", "full week"}:
        return 7
    if lowered in {"a day", "one day", "the entire day", "full day"}:
        return 1
    match = _DURATION.search(lowered)
    if not match:
        return None
    number = float(match.group("number"))
    unit = match.group("unit")
    multiplier = 7 if unit.startswith("week") else 30 if unit.startswith("month") else 1
    result = number * multiplier
    return int(result) if result.is_integer() else result


def _enum_synonym(surface: str, spec: dict[str, Any]) -> Any | None:
    values = spec.get("enum") or spec.get("choices") or ()
    if not isinstance(values, list | tuple) or isinstance(values, (str, bytes)):
        return None
    lowered = surface.casefold()
    for value in values:
        text = str(value)
        if text.casefold() not in {"none", "null", "dontcare", "dont care"}:
            continue
        if text.casefold() in {"none", "null"} and re.search(
            r"\b(?:no|without|none|not any)\b", lowered
        ):
            return value
        if text.casefold() in {"dontcare", "dont care"} and re.search(
            r"\b(?:any|either|doesn't matter|does not matter)\b", lowered
        ):
            return value
    return None


def safe_value_variants(
    value: Any, surface: str, slot: str, spec: dict[str, Any]
) -> tuple[tuple[Any, str], ...]:
    """Return schema-directed variants with a short rule name."""
    result: list[tuple[Any, str]] = []
    kind = _kind(spec)
    markers = _description_markers(slot, spec)
    text = str(surface).strip().strip("\"'")
    lowered = text.casefold()

    if kind in {"string", "str"}:
        enum_value = _enum_synonym(text, spec)
        if enum_value is not None:
            result.append((enum_value, "enum_synonym"))

        if re.search(r"\b(?:language\s+code|locale|iso-639)\b", markers):
            code = _LANGUAGE_CODES.get(lowered)
            if code:
                result.append((code, "language_code"))

        if re.search(r"\bdate\b", markers) and (
            "yyyy-mm-dd" in markers or "format: yyyy-mm-dd" in markers or "iso" in markers
        ):
            parsed = _parse_date(text)
            if parsed:
                result.append((parsed, "date_iso"))

        if re.search(r"\btime\b", markers):
            parsed = _parse_time(text)
            if parsed:
                result.append((parsed, "time_24h"))

        if re.search(r"\bstate\b", markers) and (
            "abbreviation" in markers or "state code" in markers
        ):
            code = _STATE_CODES.get(lowered)
            if code:
                result.append((code, "us_state_code"))

        if re.search(r"\bcountry\b", markers) and ("code" in markers or "iso" in markers):
            code = _COUNTRY_CODES.get(lowered)
            if code:
                result.append((code, "country_code"))

        if re.search(r"\b(?:city|town)(?:\s+or\s+town)?\s+where\b", markers) and "," in text:
            city = text.split(",", 1)[0].strip()
            if city:
                result.append((city, "city_projection"))

        if "url-encoded" in markers or "url encoded" in markers:
            encoded = url_quote(text, safe="")
            if encoded != text:
                result.append((encoded, "url_encode"))

    if kind in {"integer", "int", "number", "float"}:
        if any(marker in markers for marker in ("day", "days", "duration", "week")):
            duration = _parse_duration(text)
            if duration is not None:
                result.append((duration, "duration_unit"))

    unique: list[tuple[Any, str]] = []
    seen: set[str] = set()
    for candidate, rule in result:
        key = value_key(candidate)
        if key == value_key(value) or key in seen:
            continue
        seen.add(key)
        unique.append((candidate, rule))
    return tuple(unique)


def _description_default(slot: str, spec: dict[str, Any]) -> Any | None:
    if "default" in spec:
        return None
    description = str(spec.get("description", ""))
    match = re.search(
        r"(?i)(?:the\s+)?default(?:\s+value)?\s*(?:is|of|:)\s*"
        r"(?P<value>'[^']*'|\"[^\"]*\"|true|false|null|-?\d+(?:\.\d+)?)",
        description,
    )
    if match is None:
        return None
    raw = match.group("value").strip("\"'")
    kind = _kind(spec)
    if raw.casefold() == "null":
        value: Any = None
    elif kind in {"boolean", "bool"} and raw.casefold() in {"true", "false"}:
        value = raw.casefold() == "true"
    elif kind in {"integer", "int"}:
        try:
            value = int(raw)
        except ValueError:
            return None
    elif kind in {"number", "float"}:
        try:
            value = float(raw)
        except ValueError:
            return None
    else:
        value = raw
    try:
        return validate_parameter_value(value, spec, slot, partial=True)
    except (TypeError, ValueError):
        return None


def description_defaults(task: TaskInput) -> dict[str, Any]:
    schema = task.tool_schema.get("parameters") or task.tool_schema.get("input_schema") or {}
    result: dict[str, Any] = {}
    for slot, spec in (schema.get("properties") or {}).items():
        value = _description_default(slot, spec)
        if value is not None:
            result[slot] = value
    return result


def _raw_surface(raw: Any, value: Any, quote: str) -> str | None:
    surface = str(raw.raw_value or "").strip()
    if surface and surface in quote:
        return surface
    literal = json.dumps(value, ensure_ascii=False) if isinstance(value, bool) else str(value)
    if literal in quote:
        return literal
    return None


def _make_observation(raw: Any, value: Any, item: EvidenceItem, source: str) -> Observation:
    entity = (
        raw.entity
        if raw.entity
        and raw.entity_quote
        and raw.entity in raw.entity_quote
        and raw.entity_quote in item.text
        else ""
    )
    start = item.text.index(raw.quote)
    return Observation(
        raw.slot,
        value,
        raw.evidence_id,
        raw.quote,
        start,
        start + len(raw.quote),
        entity,
        raw.group.casefold().strip() if entity else "",
        raw.entity_evidence_id if entity else "",
        item.block_id,
        item.session_id,
        item.turn,
        raw.operation,
        raw.operation_quote if raw.operation_quote in item.text else "",
        source,
    )


def augment_safe_normalizations(
    task: TaskInput,
    evidence: tuple[EvidenceItem, ...],
    extraction: ObservationOutput,
    pool: CandidatePool | None = None,
) -> CandidatePool:
    """Add only typed conversions whose source quote is already verified."""
    base = pool or ground_observations(task, evidence, extraction)
    by_id = {item.evidence_id: item for item in evidence}
    schema = task.tool_schema.get("parameters") or task.tool_schema.get("input_schema") or {}
    observations = list(base.observations)
    seen = {(o.slot, value_key(o.value), o.evidence_id, o.quote) for o in observations}

    def add_observation(observation: Observation) -> None:
        key = (
            observation.slot,
            value_key(observation.value),
            observation.evidence_id,
            observation.quote,
        )
        if key not in seen:
            observations.append(observation)
            seen.add(key)

    for raw in extraction.observations:
        spec = schema.get("properties", {}).get(raw.slot)
        item = by_id.get(raw.evidence_id)
        if not isinstance(spec, dict) or item is None or not raw.quote or raw.quote not in item.text:
            continue
        try:
            value = validate_parameter_value(
                json.loads(raw.value_json), spec, raw.slot, partial=True
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        surface = _raw_surface(raw, value, raw.quote)
        if surface is None:
            continue
        for variant, rule in safe_value_variants(value, surface, raw.slot, spec):
            try:
                converted = validate_parameter_value(variant, spec, raw.slot, partial=True)
            except (TypeError, ValueError):
                continue
            add_observation(
                _make_observation(raw, converted, item, f"safe_normalization:{rule}")
            )

    for observation in tuple(base.observations):
        spec = schema.get("properties", {}).get(observation.slot)
        if not isinstance(spec, dict):
            continue
        raw_surfaces = [
            raw.raw_value
            for raw in extraction.observations
            if raw.slot == observation.slot
            and raw.evidence_id == observation.evidence_id
            and raw.quote == observation.quote
        ]
        surface = raw_surfaces[0] if raw_surfaces else observation.quote
        for variant, rule in safe_value_variants(
            observation.value, surface, observation.slot, spec
        ):
            try:
                converted = validate_parameter_value(
                    variant, spec, observation.slot, partial=True
                )
            except (TypeError, ValueError):
                continue
            add_observation(
                Observation(
                    observation.slot,
                    converted,
                    observation.evidence_id,
                    observation.quote,
                    observation.span_start,
                    observation.span_end,
                    observation.entity,
                    observation.group,
                    observation.entity_evidence_id,
                    observation.block_id,
                    observation.session_id,
                    observation.turn,
                    observation.operation,
                    observation.operation_quote,
                    f"safe_normalization:{rule}",
                )
            )
    return CandidatePool(tuple(observations), base.rejected, base.references)


def apply_safe_output_normalization(
    prediction: dict[str, Any],
    base_pool: CandidatePool,
    normalized_pool: CandidatePool,
    extraction: ObservationOutput,
) -> dict[str, Any]:
    """Canonicalize selected values only through a matching evidence quote."""
    result = dict(prediction)
    for slot, selected in prediction.items():
        raw_matches = [
            observation
            for observation in base_pool.observations
            if observation.slot == slot
            and value_key(observation.value) == value_key(selected)
        ]
        raw_surfaces = {
            (raw.raw_value, raw.evidence_id, raw.quote)
            for raw in extraction.observations
            if raw.slot == slot and raw.raw_value
        }
        replacements = []
        for observation in normalized_pool.observations:
            if (
                observation.slot != slot
                or not observation.source.startswith("safe_normalization:")
                or value_key(observation.value) == value_key(selected)
            ):
                continue
            same_base = any(
                base.evidence_id == observation.evidence_id
                and base.quote == observation.quote
                for base in raw_matches
            )
            same_surface = any(
                value_key(surface) == value_key(selected)
                and evidence_id == observation.evidence_id
                and quote == observation.quote
                for surface, evidence_id, quote in raw_surfaces
            )
            if same_base or same_surface:
                replacements.append(observation)
        if replacements:
            replacements.sort(
                key=lambda observation: (
                    -observation.turn,
                    observation.source,
                    value_key(observation.value),
                )
            )
            result[slot] = replacements[0].value
    return result


__all__ = [
    "apply_safe_output_normalization",
    "augment_safe_normalizations",
    "description_defaults",
    "safe_value_variants",
]
