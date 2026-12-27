"""MultiWOZ-derived read-only search. Inference uses text, the given schema and DB lexicons."""

import hashlib
import json
import re
import sqlite3
from collections import Counter
from functools import lru_cache

import numpy as np
from selection import ROOT, agrees, prepare, read, state, write

from slotground.grounding.evidence_state import CandidatePool, Observation, ObservationOutput
from slotground.types import EvidenceItem, TaskInput

PIN = "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b"
VENDOR = ROOT / "outputs/vendor/multiwoz-fe0c8e65"
DATA = VENDOR / "data/MultiWOZ_2.2"
FIELDS = {
    "restaurant": "area food name pricerange".split(),
    "attraction": "area name type".split(),
    "hotel": "area name pricerange type stars parking internet".split(),
    "train": "departure destination day leaveat arriveby".split(),
}
TIME = {"leaveat", "arriveby"}
WILDS = {"", "dontcare", "don't care", "dont care", "do n't care", "not mentioned"}
CUES = {
    "hotel": r"hotels?|guest ?houses?|lodging|accommodations?|place to stay|bed and breakfast",
    "restaurant": r"restaurants?|food|eat|dine|dining|cuisine|dinner|lunch",
    "attraction": r"attractions?|museums?|sightseeing|visit|things to do|places? to (?:see|go)",
    "train": r"trains?|railway|depart(?:ing|ure)?|arriv(?:e|ing|al)",
    "taxi": r"taxis?|cabs?",
}


def verify_sources():
    items = read(VENDOR / "origin.json")
    for item in items:
        b = (VENDOR / item["path"]).read_bytes()
        assert hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest() == item["sha"]
    return {item["path"]: item["sha"] for item in items}


@lru_cache(None)
def database(domain):
    if domain not in FIELDS:
        raise ValueError("invalid domain")
    path = VENDOR / "db" / f"{domain}-dbase.db"
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def canon(key, value):
    text = " ".join(value.strip().casefold().split())
    if text in WILDS:
        return ""
    if key in TIME:
        match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", text)
        if not match:
            raise ValueError("invalid time")
        return f"{int(match[1]):02d}:{match[2]}"
    if key == "area" and text == "center":
        return "centre"
    if key in ("parking", "internet") and text == "free":
        return "yes"
    if key == "type":
        return {
            "guest house": "guesthouse",
            "swimming pool": "swimmingpool",
            "concert hall": "concerthall",
            "night club": "nightclub",
        }.get(text, text)
    return text


def effective(domain, args):
    if domain not in FIELDS or not isinstance(args, dict) or set(args) - set(FIELDS[domain]):
        raise ValueError("invalid query")
    if not all(type(v) is str for v in args.values()):
        raise ValueError("non-string argument")
    return {k: val for k, v in args.items() if (val := canon(k, v))}


def execute(domain, args):
    """Return table row IDs. trainID alone is not unique across the 2,828 rows."""
    try:
        params = effective(domain, args)
    except ValueError:
        return "invalid", set()
    predicates = []
    values = []
    for k, v in sorted(params.items()):
        op = {"leaveat": ">", "arriveby": "<"}.get(k, "=")
        predicates.append(f'"{k}" {op} ? COLLATE NOCASE')
        values.append(v)
    sql = f'SELECT rowid FROM "{domain}"' + (
        " WHERE " + " AND ".join(predicates) if predicates else ""
    )
    try:
        return "ok", {row[0] for row in database(domain).execute(sql, values)}
    except sqlite3.Error:
        return "sql_error", set()


def derive(split, destination):
    """Use annotations for construction. Expose just text, given tool and identifiers."""
    assert split in ("dev", "test")
    x = []
    y = []
    counts = Counter()
    sources = set()
    fingerprints = set()
    for file in sorted((DATA / split).glob("dialogues_*.json")):
        for d in read(file):
            did = d["dialogue_id"]
            assert did not in sources
            sources.add(did)
            text = [(t["speaker"].lower(), t["utterance"]) for t in d["turns"]]
            fp = hashlib.sha256(json.dumps(text, ensure_ascii=False).encode()).hexdigest()
            fingerprints.add(fp)
            prev = {}
            chosen = {}
            for i, turn in enumerate(d["turns"]):
                if turn["speaker"] != "USER":
                    continue
                for fr in turn["frames"]:
                    dom = fr["service"]
                    if dom not in FIELDS:
                        continue
                    st = fr["state"]
                    past = prev.get(dom, {})
                    now = {}
                    reason = ""
                    for name, vs in st["slot_values"].items():
                        k = name.removeprefix(dom + "-")
                        if k not in FIELDS[dom]:
                            continue
                        try:
                            values = {canon(k, v) for v in vs}
                        except ValueError:
                            reason = "malformed_time"
                            continue
                        if len(values) != 1:
                            reason = "ambiguous"
                            continue
                        value = values.pop()
                        if value:
                            now[k] = value
                    prev[dom] = now
                    if st["active_intent"] != "find_" + dom:
                        continue
                    counts["find_frames"] += 1
                    if reason:
                        counts[reason] += 1
                        continue
                    if not any(past.get(k) == v for k, v in now.items()):
                        counts["no_carried_constraint"] += 1
                        continue
                    counts["eligible_frames"] += 1
                    chosen[dom] = (i, now)
            for dom, (idx, gold) in sorted(chosen.items()):
                tid = f"{did}:{dom}:{idx}"
                x.append({"id": tid, "dialogue": did, "domain": dom, "turns": text[: idx + 1]})
                y.append({"id": tid, "arguments": gold})
    assert len(x) == len({q["id"] for q in x})
    assert x
    write(destination / f"{split}.inputs.json", x)
    write(destination / f"{split}.labels.json", y)
    write(
        destination / f"{split}.sources.json",
        {"ids": sorted(sources), "text_hashes": sorted(fingerprints)},
    )
    return {
        "counts": counts,
        "dialogues": len(sources),
        "n": len(x),
        "selected_dialogues": len({q["dialogue"] for q in x}),
        "domains": Counter(q["domain"] for q in x),
    }


@lru_cache(None)
def schema(domain):
    source = next(s for s in read(DATA / "schema.json") if s["service_name"] == domain)
    slots = {s["name"].split("-", 1)[1]: s for s in source["slots"]}
    return {
        "name": "find_" + domain,
        "description": source["description"],
        "parameters": {
            "type": "object",
            "properties": {
                k: {"type": "string", "description": slots[k]["description"], "default": "dontcare"}
                for k in FIELDS[domain]
            },
            "required": [],
            "additionalProperties": False,
        },
    }


@lru_cache(None)
def lexicon(domain, key):
    assert key in FIELDS[domain]
    vals = {
        v.casefold(): v.casefold()
        for (v,) in database(domain).execute(f'SELECT DISTINCT "{key}" FROM "{domain}"')
        if v and v != "?"
    }
    if key == "area":
        vals.update(center="centre")
    if key == "pricerange":
        vals["moderately"] = "moderate"
    if key == "type":
        for surface in ("guest house", "concert hall", "swimming pool", "night club"):
            if canon(key, surface) in vals:
                vals[surface] = canon(key, surface)
    pattern = (
        r"(?<!\w)(?:"
        + "|".join(re.escape(v) for v in sorted(vals, key=lambda x: (-len(x), x)))
        + r")(?!\w)"
    )
    return re.compile(pattern, re.I), vals


def mentions(domain, text):
    low = text.casefold()
    values = []
    for k in FIELDS[domain]:
        if k in TIME or k == "destination":
            continue
        if k in ("internet", "parking"):
            pattern = r"\b(?:internet|wi-?fi)\b" if k == "internet" else r"\b(?:parking|car park)\b"
            for m in re.finditer(pattern, low):
                neg = re.search(
                    r"\b(?:no|without|doesn.t have|not have)\s+(?:free )?$", low[: m.start()]
                )
                values.append((m.start(), m.end(), k, "no" if neg else "yes"))
        elif k == "stars":
            for m in re.finditer(r"\b([0-5]|zero|one|two|three|four|five)[ -]*stars?\b", low):
                v = (
                    m[1]
                    if m[1].isdigit()
                    else str("zero one two three four five".split().index(m[1]))
                )
                values.append((m.start(), m.end(), k, v))
        else:
            pattern, dictionary = lexicon(domain, k)
            for m in pattern.finditer(low):
                key = k
                v = dictionary[m[0]]
                if k == "departure":
                    cue = list(
                        re.finditer(
                            r"\b(to|from|into|towards|leaving|departing|"
                            r"arriving (?:in|at)|going to|destination is)\b",
                            low[: m.start()],
                        )
                    )
                    if cue:
                        key = (
                            "departure"
                            if cue[-1][0] in ("from", "leaving", "departing")
                            else "destination"
                        )
                    elif re.match(r"\s+to\b", low[m.end() :]):
                        key = "departure"
                    else:
                        continue
                values.append((m.start(), m.end(), key, v))
    if domain == "train":
        for m in re.finditer(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", low):
            cues = list(
                re.finditer(
                    r"\b(arriv\w*|by|before|reach\w*|get there|leav\w*|depart\w*|after|from)\b",
                    low[: m.start()],
                )
            )
            if not cues:
                continue
            k = (
                "leaveat"
                if cues[-1][0].startswith(("leav", "depart", "after", "from"))
                else "arriveby"
            )
            values.append((m.start(), m.end(), k, canon(k, m[0])))
    return sorted(values)


def make_row(q):
    domain = q["domain"]
    turns = q["turns"]
    assert turns[-1][0] == "user"
    spec = schema(domain)
    task = TaskInput(
        task_id=q["id"],
        query=turns[-1][1],
        tool_schema=spec,
        candidate_tools=(spec,),
        history_id=q["dialogue"],
        no_history=False,
    )
    reader = {}
    scoped = {}
    ev = []
    obs = []
    focus = set()
    contexts = {}
    for i, (role, text) in enumerate(turns):
        current = i == len(turns) - 1
        eid = "__current__" if current else f"t{i}"
        block = f"t{i}"
        t = 1000000 if current else i + 1
        if not current:
            ev.append(
                EvidenceItem(
                    evidence_id=eid, session_id=q["dialogue"], turn=i + 1, text=text, block_id=block
                )
            )
        cues = {d for d, regex in CUES.items() if re.search(r"\b(?:" + regex + r")\b", text, re.I)}
        if cues and role == "user":
            focus = cues
        scope = not focus or domain in focus
        contexts[eid] = (
            role == "user",
            scope,
            domain in cues,
            "?" in text,
            bool(re.search(r"\b(?:instead|rather|actually|change|prefer|want|need)\b", text, re.I)),
            i,
        )
        for a, b, k, v in mentions(domain, text):
            obs.append(
                Observation(
                    k,
                    v,
                    eid,
                    text[a:b],
                    a,
                    b,
                    "",
                    "",
                    "",
                    block,
                    q["dialogue"],
                    t,
                    "mention",
                    "",
                    "db_lexicon",
                )
            )
            if role == "user":
                reader[k] = v
                if scope:
                    scoped[k] = v
    pool = CandidatePool(tuple(obs), ())
    r = prepare(task, ev, [role for role, _ in turns[:-1]], reader, pool, ObservationOutput())
    r["controls"]["scoped_user"] = scoped
    # Pool-level features are computed from the same mentions available to the scoped rule.
    for field, choices in r["opts"].items():
        supports = {
            state(o): {eid for c in choices if state(c) == state(o) for eid in c.evidence_ids}
            for o in choices
        }
        all_ids = set().union(*supports.values())
        valid_user = {i for i in all_ids if contexts[i][0] and contexts[i][1]}
        scoped_ids = {i for i in all_ids if contexts[i][1]}
        latest = max((contexts[i][-1] for i in valid_user), default=-1)
        extra = []
        for o in choices:
            ids = supports[state(o)]
            local = ids & valid_user
            xx = [
                agrees(o, scoped),
                bool(local),
                bool(ids & scoped_ids),
                bool(ids - scoped_ids),
                any(contexts[i][2] for i in ids),
                any(contexts[i][3] for i in ids),
                any(contexts[i][4] for i in local),
                any(contexts[i][-1] == latest for i in local),
                o.omit and bool(valid_user),
                o.omit and bool(all_ids) and not valid_user,
                np.log1p(len(local)),
                o.omit and not scoped_ids,
            ]
            # The identity of a named venue often has a different role from a search attribute.
            for test in (
                field == "name",
                field == "type",
                field in ("area", "pricerange"),
                field in TIME,
                field in ("internet", "parking"),
            ):
                xx.extend([test and o.omit, test and bool(local), test and bool(ids) and not local])
            extra.append(xx)
        r["x"][field] = np.column_stack((r["x"][field], np.array(extra, dtype=float)))
    r["domain"] = domain
    r["source"] = q["dialogue"]
    return r
