"""The contributor docs describe the publish gate, and the security scope list is exact."""

from __future__ import annotations

import re

from tests._publish_denylist_support import REPO_ROOT, SCRIPT_RELATIVE

SECURITY_PATH = REPO_ROOT / "SECURITY.md"
CONTRIBUTING_PATH = REPO_ROOT / "CONTRIBUTING.md"
EXPECTED_IN_SCOPE = [
    "- The `engrava` Python package on PyPI and its source in this repository.",
    "- The `engrava.ai` website, including the `/docs` subpath once live.",
]


def _section(text: str, heading: str) -> str:
    """Return the body of a level-two section, up to the next level-two heading."""
    match = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    assert match is not None, f"no '## {heading}' section"
    return match.group(1)


class TestSecurityPolicy:
    def test_the_in_scope_list_is_the_package_and_the_website_and_nothing_else(self) -> None:
        body = _section(SECURITY_PATH.read_text(encoding="utf-8"), "In scope")
        assert [line for line in body.splitlines() if line.strip()] == EXPECTED_IN_SCOPE

    def test_the_scope_list_still_has_its_out_of_scope_sibling(self) -> None:
        text = SECURITY_PATH.read_text(encoding="utf-8")
        assert _section(text, "Out of scope").strip()


class TestContributing:
    def test_the_releases_section_names_the_secret_and_the_script(self) -> None:
        body = _section(CONTRIBUTING_PATH.read_text(encoding="utf-8"), "Releases")
        assert "`PUBLISH_DENYLIST`" in body
        assert f"`{SCRIPT_RELATIVE}`" in body
        assert "denylist" in body

    def test_the_releases_section_is_one_paragraph(self) -> None:
        body = _section(CONTRIBUTING_PATH.read_text(encoding="utf-8"), "Releases")
        assert len([part for part in body.strip().split("\n\n") if part]) == 1

    def test_the_section_says_the_release_fails_without_the_secret(self) -> None:
        body = _section(CONTRIBUTING_PATH.read_text(encoding="utf-8"), "Releases")
        assert "fails when the secret is missing" in " ".join(body.split())
