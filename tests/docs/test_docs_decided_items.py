"""Keeps a few sentences the code contradicts out of the docs, and one label in.

Each check names a place, so a reintroduced claim fails where it was made:

* the keyword search is not described as needing no stopword list or stemmer "in any
  language" (the index does no stemming and does not segment text without spaces);
* forgetting is not framed as the "subtractive" half of a pair, and is labelled
  experimental where a reader meets it;
* ``essence`` is not called the prompt payload.

Only the words that carried each claim are pinned, not the prose around them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _text(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


_NO_ANY_LANGUAGE = (
    "docs/search.md",
    "src/engrava/infrastructure/sqlite/core/fts_query.py",
)

_NO_SUBTRACTIVE_FRAMING = (
    "README.md",
    "docs/memory-hygiene.md",
    "docs/glossary.md",
    "docs/concepts.md",
    "src/engrava/config.py",
    "src/engrava/infrastructure/sqlite/hygiene.py",
)

#: (file, text that opens the forgetting section, the label must follow it closely)
_EXPERIMENTAL_LABEL = (
    ("README.md", "### Forgetting / Memory Hygiene"),
    ("docs/memory-hygiene.md", "# Forgetting"),
    ("docs/configuration.md", "### `hygiene_policy`"),
    ("src/engrava/config.py", "class HygienePolicyConfig"),
)
_LABEL_REACH = 400

_NO_PROMPT_FACING_ESSENCE = (
    "docs/concepts.md",
    "docs/glossary.md",
    "docs/guides/agent-memory.md",
    "docs/recipes/index.md",
    "src/engrava/domain/models/thought.py",
)


@pytest.mark.parametrize("relative", _NO_ANY_LANGUAGE)
def test_the_keyword_search_is_not_promised_to_work_in_any_language(relative: str) -> None:
    assert "in any language" not in _text(relative)
    assert "this works in any language" not in _text(relative)


@pytest.mark.parametrize("relative", _NO_SUBTRACTIVE_FRAMING)
def test_forgetting_is_not_framed_as_the_subtractive_half(relative: str) -> None:
    text = _text(relative).lower()
    assert "subtractive" not in text
    assert "additive half" not in text
    assert "two halves" not in text


@pytest.mark.parametrize(("relative", "opening"), _EXPERIMENTAL_LABEL)
def test_forgetting_is_labelled_experimental(relative: str, opening: str) -> None:
    text = _text(relative)
    assert text.count(opening) == 1
    start = text.index(opening) + len(opening)
    assert "experimental" in text[start : start + _LABEL_REACH].lower()


@pytest.mark.parametrize("relative", _NO_PROMPT_FACING_ESSENCE)
def test_essence_is_not_called_the_prompt_payload(relative: str) -> None:
    text = _text(relative).lower()
    assert "prompt-facing" not in text
    assert "essence = prompt" not in text
    assert "used in prompts" not in text
