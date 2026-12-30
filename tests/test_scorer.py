"""Unit tests for the frozen deterministic scorer (111+ synthetic cases)."""
from __future__ import annotations

import pytest

from src.scorer import SCHEMA, TASKS, blank_template, js, score_reply


def test_frozen_111_synthetic_cases():
    n = 0
    e: dict = {}

    def wrap(task: str, s: str) -> str:
        return f"<answer>{s}</answer>" if task == "decision" else s

    for task in TASKS:
        e = {k: (["A", "B"] if k == "flags" else "F008") for k in SCHEMA[task]}
        good = wrap(task, js(e))
        field = SCHEMA[task][0]
        cases = [
            (good, "stop", True, True),
            (" " + good + "\n", "stop", True, True),
            (wrap(task, js(dict(reversed(list(e.items()))))), "stop", True, True),
            (good, "length", False, False),
            (good, "invalid_token", False, False),
            ("", "stop", False, False),
            ("extra " + good, "stop", False, False),
            (good + good, "stop", False, False),
            ("~~~\n" + good + "\n~~~", "stop", False, False),
            (wrap(task, js({**e, field: 5})), "stop", False, False),
            (wrap(task, js({**e, "extra": "x"})), "stop", False, False),
            (wrap(task, js({k: v for k, v in e.items() if k != field})), "stop", False, False),
            (wrap(task, js({**e, field: "F8"})), "stop", True, False),
            (blank_template(task), "stop", True, False),
            (wrap(task, js(e)[:-1] + ',"' + field + '":"F008"}'), "stop", False, False),
        ]
        for raw, reason, ok, hit in cases:
            res = score_reply(raw, reason, task, e)
            assert res["structure"] == ok and res["exact"] == hit
            n += 1

    for flags, ok, hit in [
        (["A", "A"], True, False),
        (["B", "A"], True, True),
        ("A", False, False),
        ([], True, False),
        ([None], False, False),
    ]:
        res = score_reply(wrap("decision", js({**e, "flags": flags})), "stop", "decision", e)
        assert res["structure"] == ok and res["exact"] == hit
        n += 1

    with pytest.raises(ValueError):
        score_reply("", "timeout", "decision", e)
    n += 1
    assert n == 111


def test_four_buckets_mutually_exclusive():
    exp = {"page": "RP-1234"}
    assert score_reply('{"page":"RP-1234"}', "stop", "navigation", exp)["bucket"] == "exact_pass"
    assert score_reply('The page is RP-1234.', "stop", "navigation", exp)["bucket"] == "format_only_fail"
    assert score_reply('{"page":"RP-9999"}', "stop", "navigation", exp)["bucket"] == "content_fail"
    assert score_reply('No idea', "stop", "navigation", exp)["bucket"] == "both_fail"
