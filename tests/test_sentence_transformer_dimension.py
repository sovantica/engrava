"""The sentence-transformers provider reads the embedding dimension through the new method name.

Newer sentence-transformers renamed ``get_sentence_embedding_dimension`` to
``get_embedding_dimension`` and warn with a ``FutureWarning`` on the old name.
The extra still declares ``sentence-transformers>=3.0.0``, which only has the old
name, so the provider uses the new one when the model has it and the old one
otherwise. The models here are small stand-ins for each release, loaded through
the provider's own lazy loader.
"""

from __future__ import annotations

import types
import warnings
from typing import Any
from unittest.mock import patch

import pytest

from engrava.embeddings.sentence_transformer import SentenceTransformerProvider

_DIMENSION = 7


class _ModelWithOldNameOnly:
    """A release from before the rename."""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.old_name_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        self.old_name_calls += 1
        return _DIMENSION


class _ModelWithBothNames:
    """A release that has the new name and warns on the old one."""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.old_name_calls = 0
        self.new_name_calls = 0

    def get_embedding_dimension(self) -> int:
        self.new_name_calls += 1
        return _DIMENSION

    def get_sentence_embedding_dimension(self) -> int:
        self.old_name_calls += 1
        warnings.warn(
            "get_sentence_embedding_dimension is renamed to get_embedding_dimension",
            FutureWarning,
            stacklevel=2,
        )
        return _DIMENSION


class _ModelWithNewNameOnly:
    """A release that dropped the old name."""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.new_name_calls = 0

    def get_embedding_dimension(self) -> int:
        self.new_name_calls += 1
        return _DIMENSION


def _load(model_class: type) -> tuple[SentenceTransformerProvider, Any]:
    provider = SentenceTransformerProvider(model_name="stand-in")
    module = types.SimpleNamespace(SentenceTransformer=model_class)
    with patch.dict("sys.modules", {"sentence_transformers": module}):
        model = provider._load_model()
    return provider, model


def test_a_model_with_only_the_old_name_reports_its_dimension() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        provider, model = _load(_ModelWithOldNameOnly)

    assert provider.dimension == _DIMENSION
    assert model.old_name_calls == 1
    assert [w for w in caught if issubclass(w.category, FutureWarning)] == []


def test_a_model_with_both_names_is_asked_through_the_new_one_and_raises_no_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        provider, model = _load(_ModelWithBothNames)

    assert provider.dimension == _DIMENSION
    assert model.new_name_calls == 1
    assert model.old_name_calls == 0
    assert [w for w in caught if issubclass(w.category, FutureWarning)] == []


def test_the_old_name_would_have_raised_the_warning_the_new_one_avoids() -> None:
    model = _ModelWithBothNames("stand-in")

    with pytest.warns(FutureWarning, match="renamed to get_embedding_dimension"):
        assert model.get_sentence_embedding_dimension() == _DIMENSION


def test_a_model_with_only_the_new_name_reports_its_dimension() -> None:
    provider, model = _load(_ModelWithNewNameOnly)

    assert provider.dimension == _DIMENSION
    assert model.new_name_calls == 1
