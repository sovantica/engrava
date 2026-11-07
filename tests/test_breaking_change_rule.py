"""A breaking change releases a minor below 1.0.0 and a major from 1.0.0.

``.releaserc.json`` maps a commit marked as breaking to one release type, with
no regard to the version: the commit analyzer's rules are static, and a rule
cannot read a version. So the rule is pinned to the declared target instead.
While ``release-target.json`` declares a version below 1.0.0 the breaking rule
must be ``minor`` (a breaking change is a minor there, as the project's rules
state); once the declared target reaches 1.0.0 it must be ``major``. The
branch that declares 1.0.0 flips the one line, and this test makes CI refuse
that branch until it does.

The rule is found by its ``breaking: true`` key in the commit analyzer's
configuration, never by its position among the other rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASERC_PATH = REPO_ROOT / ".releaserc.json"
RELEASE_TARGET_PATH = REPO_ROOT / "release-target.json"
COMMIT_ANALYZER = "@semantic-release/commit-analyzer"

_COMPONENT = r"(0|[1-9][0-9]{0,17})"
_VERSION_RE = re.compile(rf"{_COMPONENT}\.{_COMPONENT}\.{_COMPONENT}")


def required_breaking_release(target_version: str) -> str:
    """Return the release type a breaking change must map to under ``target_version``."""
    match = _VERSION_RE.fullmatch(target_version)
    if match is None:
        msg = f"{target_version!r} is not a bare MAJOR.MINOR.PATCH version"
        raise ValueError(msg)
    return "major" if int(match.group(1)) >= 1 else "minor"


def breaking_rule_problem(target_version: str, releaserc: object) -> str | None:
    """Return what is wrong with the breaking rule for ``target_version``, or ``None``."""
    rules = _commit_analyzer_rules(releaserc)
    if isinstance(rules, str):
        return rules
    breaking = [rule for rule in rules if isinstance(rule, dict) and rule.get("breaking") is True]
    if len(breaking) != 1:
        return f"expected exactly one rule keyed on 'breaking: true', found {len(breaking)}"
    actual = breaking[0].get("release")
    required = required_breaking_release(target_version)
    if actual != required:
        return (
            f"the declared target is {target_version}, so a breaking change must release "
            f"{required!r}, but the rule says {actual!r}; set the 'breaking: true' rule's "
            f"'release' in .releaserc.json to {required!r}"
        )
    return None


def _commit_analyzer_rules(releaserc: object) -> list[object] | str:
    """Return the commit analyzer's ``releaseRules``, or a message saying why there are none."""
    plugins = releaserc.get("plugins") if isinstance(releaserc, dict) else None
    if not isinstance(plugins, list):
        return "the release configuration has no 'plugins' list"
    configs = [
        entry[1]
        for entry in plugins
        if isinstance(entry, list) and len(entry) == 2 and entry[0] == COMMIT_ANALYZER
    ]
    if len(configs) != 1 or not isinstance(configs[0], dict):
        return f"expected exactly one configured {COMMIT_ANALYZER} plugin, found {len(configs)}"
    rules = configs[0].get("releaseRules")
    if not isinstance(rules, list):
        return f"{COMMIT_ANALYZER} has no 'releaseRules' list"
    return rules


_OTHER_RULES: list[dict[str, object]] = [
    {"type": "feat", "release": "minor"},
    {"type": "fix", "release": "patch"},
    {"type": "perf", "release": "patch"},
    {"type": "docs", "release": False},
    {"type": "chore", "release": False},
]


def _releaserc(breaking_release: object, *, order: str = "last") -> dict[str, object]:
    """Return a release configuration whose breaking rule is placed according to ``order``."""
    breaking: dict[str, object] = {"breaking": True, "release": breaking_release}
    rules: list[dict[str, object]]
    if order == "first":
        rules = [breaking, *_OTHER_RULES]
    elif order == "middle":
        rules = [*_OTHER_RULES[:2], breaking, *_OTHER_RULES[2:]]
    elif order == "last":
        rules = [*_OTHER_RULES, breaking]
    else:
        rules = [*reversed(_OTHER_RULES), breaking]
    return {
        "branches": ["dev"],
        "plugins": [
            [COMMIT_ANALYZER, {"preset": "conventionalcommits", "releaseRules": rules}],
            ["@semantic-release/release-notes-generator", {"preset": "conventionalcommits"}],
        ],
    }


_ORDERS = ["first", "middle", "last", "reversed"]


class TestThisTree:
    """The configuration on this tree fits the target it declares."""

    def test_the_breaking_rule_fits_the_declared_target(self) -> None:
        target = json.loads(RELEASE_TARGET_PATH.read_text(encoding="utf-8"))["version"]
        releaserc = json.loads(RELEASERC_PATH.read_text(encoding="utf-8"))

        problem = breaking_rule_problem(target, releaserc)

        assert problem is None, problem


class TestTheRuleForADeclaredTarget:
    """The outcome for a target and a rule, whatever order the rules are written in."""

    @pytest.mark.parametrize("order", _ORDERS)
    @pytest.mark.parametrize(
        ("target", "rule"),
        [
            ("0.8.0", "minor"),
            ("0.0.1", "minor"),
            ("0.99.9", "minor"),
            ("1.0.0", "major"),
            ("1.4.2", "major"),
            ("2.3.0", "major"),
            ("10.0.0", "major"),
        ],
    )
    def test_a_rule_that_fits_the_target_passes(self, target: str, rule: str, order: str) -> None:
        assert breaking_rule_problem(target, _releaserc(rule, order=order)) is None

    @pytest.mark.parametrize("order", _ORDERS)
    @pytest.mark.parametrize(
        ("target", "rule"),
        [
            ("1.0.0", "minor"),
            ("2.3.0", "minor"),
            ("0.8.0", "major"),
            ("0.99.9", "major"),
            ("1.0.0", "patch"),
            ("0.8.0", "patch"),
            ("0.8.0", False),
            ("1.0.0", False),
            ("1.0.0", None),
        ],
    )
    def test_a_rule_that_does_not_fit_the_target_fails(
        self,
        target: str,
        rule: object,
        order: str,
    ) -> None:
        problem = breaking_rule_problem(target, _releaserc(rule, order=order))

        assert problem is not None
        assert target in problem
        assert ".releaserc.json" in problem

    def test_a_failing_rule_names_the_release_it_must_have(self) -> None:
        problem = breaking_rule_problem("1.0.0", _releaserc("minor"))

        assert problem is not None
        assert "'major'" in problem
        assert "'minor'" in problem


class TestTheRuleIsFoundByItsKey:
    """A configuration that does not carry exactly one breaking rule is refused."""

    def test_no_breaking_rule(self) -> None:
        releaserc = _releaserc("minor")
        rules = _commit_analyzer_rules(releaserc)
        assert isinstance(rules, list)
        rules.pop()

        assert breaking_rule_problem("0.8.0", releaserc) == (
            "expected exactly one rule keyed on 'breaking: true', found 0"
        )

    def test_two_breaking_rules(self) -> None:
        releaserc = _releaserc("minor")
        rules = _commit_analyzer_rules(releaserc)
        assert isinstance(rules, list)
        rules.insert(0, {"breaking": True, "release": "major"})

        assert breaking_rule_problem("0.8.0", releaserc) == (
            "expected exactly one rule keyed on 'breaking: true', found 2"
        )

    def test_a_rule_that_only_mentions_breaking_in_a_type_is_not_the_breaking_rule(self) -> None:
        releaserc = _releaserc("minor")
        rules = _commit_analyzer_rules(releaserc)
        assert isinstance(rules, list)
        rules.insert(0, {"type": "breaking", "release": "major"})

        assert breaking_rule_problem("0.8.0", releaserc) is None

    @pytest.mark.parametrize(
        "releaserc",
        [
            {},
            {"plugins": "not a list"},
            {"plugins": [["@semantic-release/commit-analyzer", {"preset": "conventionalcommits"}]]},
            {"plugins": [["@semantic-release/release-notes-generator", {}]]},
            {
                "plugins": [
                    ["@semantic-release/commit-analyzer", {"releaseRules": []}],
                    ["@semantic-release/commit-analyzer", {"releaseRules": []}],
                ]
            },
        ],
    )
    def test_a_configuration_without_one_rule_list_to_read_is_refused(
        self,
        releaserc: object,
    ) -> None:
        assert breaking_rule_problem("0.8.0", releaserc) is not None


class TestTheTargetIsParsedStrictly:
    """A declared target that is not a version has no answer, rather than a wrong one."""

    @pytest.mark.parametrize("target", ["", "1.0", "v1.0.0", "01.0.0", "1.0.0\n", "1.0.0-rc.1"])
    def test_a_target_that_is_not_a_version_is_refused(self, target: str) -> None:
        with pytest.raises(ValueError, match=r"not a bare MAJOR\.MINOR\.PATCH version"):
            required_breaking_release(target)
