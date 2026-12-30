"""Frozen deterministic scorer and 4-bucket error classifier.

Preserves the exact 111-case frozen scoring logic from the formatting study
(Qwen-formatting-dev40) and adds the 4 mutually exclusive outcome buckets:
  1. exact_pass       : valid structure AND exact values
  2. format_only_fail : invalid structure, but all expected literal values appear in raw reply
  3. content_fail     : valid structure, wrong or missing values/flags
  4. both_fail        : invalid structure AND missing/wrong literal values
"""
from __future__ import annotations

import json
import re
from typing import Any

TASKS = ("navigation", "direct", "reverse", "evidence", "missing", "ambiguous", "decision")

SCHEMA: dict[str, list[str]] = {
    "navigation": ["page"],
    "direct": ["value"],
    "reverse": ["face"],
    "evidence": ["page", "face", "value", "signer"],
    "missing": ["status"],
    "ambiguous": ["status"],
    "decision": ["governing_revision", "clause", "flags"],
}


def js(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def blank_template(task: str) -> str:
    obj = {key: ([] if key == "flags" else "") for key in SCHEMA[task]}
    text = js(obj)
    return f"<answer>{text}</answer>" if task == "decision" else text


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Repeated field")
    return out


def _reject_constant(_: str) -> None:
    raise ValueError("Invalid number")


def score_reply(raw: str, stop: str, task: str, expected: dict[str, Any]) -> dict[str, Any]:
    """Score a single model reply against the frozen deterministic specification.

    `stop` accepts either ('stop', 'length', 'invalid_token') from the formatting/inference
    engine or ('completed', 'limit') from the v3 retrieval harness (normalized cleanly).
    """
    if stop == "completed":
        stop = "stop"
    elif stop == "limit":
        stop = "length"
    if stop not in ("stop", "length", "invalid_token"):
        raise ValueError(f"Unexpected stop reason: {stop!r}. Check infrastructure before scoring.")
    assert isinstance(raw, str)

    # Support both the 7-task dev schema and the 740-prompt v3 test schema where
    # missing/ambiguous reverse lookups carry task='reverse' with expected={'status': ...}.
    expected_keys = sorted(expected.keys())
    if task == "reverse" and expected_keys == ["status"]:
        effective_task = "missing" if expected["status"] == "not_found" else "ambiguous"
    else:
        effective_task = task
    assert expected_keys == sorted(SCHEMA[effective_task]), (
        f"Expected keys {expected_keys} do not match schema for {effective_task}"
    )

    text = raw.strip()
    ok = stop == "stop"
    wrapper = True
    if effective_task == "decision":
        m = re.fullmatch(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S)
        wrapper = bool(m and re.findall(r"</?answer\b[^>]*>", text, re.I) == ["<answer>", "</answer>"])
        if wrapper:
            text = m.group(1)

    try:
        obj = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        obj = None

    plain = isinstance(obj, dict)
    fields = plain and set(obj) == set(expected)
    types = fields and all(
        (isinstance(v, list) and all(isinstance(a, str) for a in v))
        if k == "flags"
        else isinstance(v, str)
        for k, v in obj.items()
    )
    fmt = ok and wrapper and types
    blank = bool(
        fmt
        and any(
            any(not a.strip() for a in v) if k == "flags" else not v.strip()
            for k, v in obj.items()
        )
    )

    comp: dict[str, bool] = {}
    found: dict[str, bool] = {}
    for k, v in expected.items():
        item = obj.get(k) if plain else None
        if k == "flags":
            comp[k] = (
                isinstance(item, list)
                and all(isinstance(a, str) for a in item)
                and sorted(item) == sorted(v)
            )
            found[k] = all(a in raw for a in v) if v else bool(re.search(r"\[\s*\]", raw))
        else:
            comp[k] = isinstance(item, str) and item == v
            found[k] = bool(re.search(r"(?<![A-Za-z0-9_])" + re.escape(v) + r"(?![A-Za-z0-9_])", raw))

    exact = bool(fmt and all(comp.values()))
    all_literals = bool(all(found.values()))

    if exact:
        bucket = "exact_pass"
    elif fmt:
        bucket = "content_fail"
    elif all_literals:
        bucket = "format_only_fail"
    else:
        bucket = "both_fail"

    issue = (
        "length"
        if stop == "length"
        else "invalid_token"
        if not ok
        else "empty"
        if not text
        else "wrapper"
        if not wrapper
        else "json"
        if not plain
        else "names"
        if not fields
        else "types"
        if not types
        else "blank"
        if blank
        else "value"
        if not exact
        else "exact"
    )
    return {
        "structure": fmt,
        "blank": blank,
        "exact": exact,
        "all_literals": all_literals,
        "bucket": bucket,
        "components": comp,
        "issue": issue,
    }
