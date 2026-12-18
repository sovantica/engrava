"""A revert alone does not release, and a breaking revert still does.

``.releaserc.json`` had no commit-analyzer rule for a revert, so for a commit the
parser recognises as a revert (the original header reproduced after ``revert: ``
and ``This reverts commit <hash>.`` in the body) the analyzer fell back to its
default rules and computed a patch release. Two rules keyed on the revert, both
``"release": false``, make a revert release nothing on its own; they sit
immediately before the ``breaking: true`` rule, because the analyzer compares the
release types of the rules a commit matches in rule order, so a breaking revert
still reaches the breaking rule and keeps its release.

The behaviour was proved by running the commit analyzer at the versions the
release job installs, over a set of commits (a revert alone, a revert next to a
fix or a feature, a revert with a breaking footer, ``revert!:``, and the form Git
generates), not by this file. This test pins the configuration only: the two
rules, their value, and where they sit. The breaking rule's own value is owned by
``tests/test_breaking_change_rule.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.test_breaking_change_rule import _commit_analyzer_rules

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASERC_PATH = REPO_ROOT / ".releaserc.json"

REVERT_RULES: list[object] = [
    {"revert": True, "release": False},
    {"type": "revert", "release": False},
]


def _rules() -> list[object]:
    rules = _commit_analyzer_rules(json.loads(RELEASERC_PATH.read_text(encoding="utf-8")))
    assert isinstance(rules, list), rules
    return rules


class TestTheRevertRules:
    """The configuration carries the revert rules, and they sit in front of the breaking rule."""

    def test_both_revert_rules_release_nothing(self) -> None:
        rules = _rules()

        for rule in REVERT_RULES:
            assert rules.count(rule) == 1, f"expected exactly one {rule!r} in {rules!r}"
        matched = [rule for rule in rules if rule in REVERT_RULES]
        assert all(isinstance(rule, dict) and rule["release"] is False for rule in matched)
        flagged = [rule for rule in matched if isinstance(rule, dict) and "revert" in rule]
        assert len(flagged) == 1
        assert isinstance(flagged[0], dict)
        assert flagged[0]["revert"] is True

    def test_they_sit_immediately_before_the_unique_breaking_rule(self) -> None:
        rules = _rules()
        breaking = [
            index
            for index, rule in enumerate(rules)
            if isinstance(rule, dict) and rule.get("breaking") is True
        ]
        assert len(breaking) == 1, f"expected one breaking rule, found {len(breaking)}"

        assert rules[breaking[0] - len(REVERT_RULES) : breaking[0]] == REVERT_RULES

    def test_no_other_rule_keys_on_a_revert(self) -> None:
        keyed = [
            rule
            for rule in _rules()
            if isinstance(rule, dict) and ("revert" in rule or rule.get("type") == "revert")
        ]

        assert keyed == REVERT_RULES
