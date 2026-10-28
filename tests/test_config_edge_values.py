"""Signed signal weights and names with a trailing newline are refused.

* ``DreamingConfig.signals`` and ``HygienePolicyConfig.signal_weights`` take
  relative priorities, and the scorers renormalise over the active ones; that
  only holds for non-negative weights, so a negative weight raises
  ``ConfigError`` naming the signal, on the direct and the YAML path. Zero stays
  valid.
* The service-name and manifest-path patterns end in ``$``, which also matches
  before a trailing newline when applied with ``match``. They are applied with
  ``fullmatch``, so ``"prod\\n"`` and ``"pkg.mod:ATTR\\n"`` are refused.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from engrava.config import (
    ConfigError,
    DreamingConfig,
    EngravaConfig,
    HygienePolicyConfig,
    SearchConfig,
    ServicesConfig,
    _validate_manifest_paths,
    _validate_service_name,
    load_config,
)


def _load(tmp_path: Path, extra: dict[str, object]) -> EngravaConfig:
    """Write a minimal config document plus ``extra`` and load it."""
    doc: dict[str, object] = {"database": {"path": "./t.db"}, **extra}
    cfg_file = tmp_path / "engrava.yaml"
    cfg_file.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return load_config(cfg_file)


def _refused(label: str, weight: object) -> str:
    """Return the regular expression for the exact negative-weight message."""
    return rf"^'{re.escape(label)}' must be a non-negative number, got {re.escape(repr(weight))}$"


def _refused_without_value(label: str) -> str:
    """Return the regular expression for the shared message, which names no value."""
    return rf"^'{re.escape(label)}' must be a non-negative number$"


class TestDreamingSignalWeights:
    """``DreamingConfig.signals`` weights must be ``>= 0``."""

    @pytest.mark.parametrize("weight", [-1.0, -0.001, -1])
    def test_a_negative_weight_is_refused_and_names_the_signal_and_value(
        self, weight: float
    ) -> None:
        with pytest.raises(
            ConfigError, match=_refused("DreamingConfig.signals['recency']", weight)
        ):
            DreamingConfig(signals={"recency": weight, "frequency": 1.0})

    def test_the_offending_key_and_value_are_the_ones_named(self) -> None:
        with pytest.raises(ConfigError) as excinfo:
            DreamingConfig(signals={"recency": 1.0, "frequency": -0.5})
        assert "frequency" in str(excinfo.value)
        assert "-0.5" in str(excinfo.value)
        assert "recency" not in str(excinfo.value)

    @pytest.mark.parametrize(
        "weight", [float("nan"), float("inf"), float("-inf"), True, "1"], ids=repr
    )
    def test_any_other_refusal_keeps_the_shared_message(self, weight: object) -> None:
        with pytest.raises(
            ConfigError, match=_refused_without_value("DreamingConfig.signals['recency']")
        ):
            DreamingConfig(signals={"recency": weight, "frequency": 1.0})  # type: ignore[dict-item]

    @pytest.mark.parametrize("weight", [0, 0.0, -0.0])
    def test_zero_is_accepted(self, weight: float) -> None:
        config = DreamingConfig(signals={"recency": weight, "frequency": 1.0})
        assert config.signals == {"recency": weight, "frequency": 1.0}

    def test_an_all_zero_map_is_still_accepted(self) -> None:
        """The all-zero case stays documented rather than refused."""
        config = DreamingConfig(signals={"recency": 0.0, "frequency": 0.0})
        assert config.signals == {"recency": 0.0, "frequency": 0.0}

    def test_the_shipped_defaults_are_still_valid(self) -> None:
        assert all(weight >= 0 for weight in DreamingConfig().signals.values())

    @pytest.mark.parametrize("weight", [-1.0, -2, -0.25])
    def test_a_negative_weight_in_yaml_names_the_signal_and_value(
        self, tmp_path: Path, weight: float
    ) -> None:
        with pytest.raises(
            ConfigError, match=_refused("DreamingConfig.signals['recency']", weight)
        ):
            _load(tmp_path, {"extensions": {"dreaming": {"signals": {"recency": weight}}}})

    def test_a_zero_weight_in_yaml_is_accepted(self, tmp_path: Path) -> None:
        config = _load(tmp_path, {"extensions": {"dreaming": {"signals": {"recency": 0}}}})
        assert config.dreaming is not None
        assert config.dreaming.signals["recency"] == 0


class TestHygieneSignalWeights:
    """``HygienePolicyConfig.signal_weights`` weights must be ``>= 0``."""

    @pytest.mark.parametrize("weight", [-1.0, -0.001, -1])
    def test_a_negative_weight_is_refused_and_names_the_signal_and_value(
        self, weight: float
    ) -> None:
        label = "HygienePolicyConfig.signal_weights['recency']"
        with pytest.raises(ConfigError, match=_refused(label, weight)):
            HygienePolicyConfig(signal_weights={"recency": weight, "access": 1.0})

    def test_the_offending_key_and_value_are_the_ones_named(self) -> None:
        with pytest.raises(ConfigError) as excinfo:
            HygienePolicyConfig(signal_weights={"recency": 1.0, "access": -0.5})
        assert "access" in str(excinfo.value)
        assert "-0.5" in str(excinfo.value)
        assert "recency" not in str(excinfo.value)

    @pytest.mark.parametrize(
        "weight", [float("nan"), float("inf"), float("-inf"), True, "1"], ids=repr
    )
    def test_any_other_refusal_keeps_the_shared_message(self, weight: object) -> None:
        label = "HygienePolicyConfig.signal_weights['recency']"
        with pytest.raises(ConfigError, match=_refused_without_value(label)):
            HygienePolicyConfig(signal_weights={"recency": weight, "access": 1.0})  # type: ignore[dict-item]

    @pytest.mark.parametrize("weight", [0, 0.0, -0.0])
    def test_zero_is_accepted(self, weight: float) -> None:
        policy = HygienePolicyConfig(signal_weights={"recency": weight, "access": 1.0})
        assert policy.signal_weights == {"recency": weight, "access": 1.0}

    def test_the_shipped_defaults_are_still_valid(self) -> None:
        assert all(weight >= 0 for weight in HygienePolicyConfig().signal_weights.values())

    @pytest.mark.parametrize("weight", [-1.0, -2, -0.25])
    def test_a_negative_weight_in_yaml_names_the_signal_and_value(
        self, tmp_path: Path, weight: float
    ) -> None:
        label = "HygienePolicyConfig.signal_weights['recency']"
        with pytest.raises(ConfigError, match=_refused(label, weight)):
            _load(tmp_path, {"hygiene_policy": {"signal_weights": {"recency": weight}}})

    def test_a_zero_weight_in_yaml_is_accepted(self, tmp_path: Path) -> None:
        config = _load(tmp_path, {"hygiene_policy": {"signal_weights": {"recency": 0}}})
        assert config.hygiene_policy is not None
        assert config.hygiene_policy.signal_weights["recency"] == 0


class TestOtherCallersOfTheSharedCheckAreUnchanged:
    """Only the two signal-weight call sites name the refused value."""

    def test_a_negative_search_weight_keeps_its_message(self) -> None:
        with pytest.raises(
            ConfigError, match=_refused_without_value("SearchConfig.default_fts_weight")
        ):
            SearchConfig(default_fts_weight=-1.0)


class TestNamesMatchWhole:
    """A trailing newline no longer slips past the ``$`` anchor."""

    @pytest.mark.parametrize("name", ["prod\n", "main\n", "a\n", "a" * 63 + "\n"])
    def test_a_service_name_with_a_trailing_newline_is_refused(self, name: str) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            _validate_service_name(name)

    @pytest.mark.parametrize("name", ["prod", "main", "a", "my-service_2", "a" * 63])
    def test_valid_service_names_still_pass(self, name: str) -> None:
        assert _validate_service_name(name) == name

    def test_the_services_config_refuses_a_default_with_a_newline(self) -> None:
        with pytest.raises(ConfigError, match="Invalid service name"):
            ServicesConfig(data_dir=Path("./data"), default_service="prod\n")

    @pytest.mark.parametrize("path", ["pkg.mod:ATTR\n", "a.b:C\n", "pkg:ATTR\n"])
    def test_a_manifest_path_with_a_trailing_newline_is_refused(self, path: str) -> None:
        with pytest.raises(ConfigError, match="Invalid manifest path"):
            _validate_manifest_paths([path])

    @pytest.mark.parametrize("path", ["pkg.mod:ATTR", "a.b:C", "my_plugin.manifest:MANIFEST"])
    def test_valid_manifest_paths_still_pass(self, path: str) -> None:
        assert _validate_manifest_paths([path]) == [path]

    def test_the_engrava_config_refuses_a_manifest_path_with_a_newline(self) -> None:
        with pytest.raises(ConfigError, match="Invalid manifest path"):
            EngravaConfig(
                database_path=Path("./t.db"),
                extension_manifest_paths=["pkg.mod:ATTR\n"],
            )

    def test_a_manifest_path_with_a_newline_in_yaml_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="Invalid manifest path"):
            _load(tmp_path, {"manifests": {"paths": ["pkg.mod:ATTR\n"]}})

    def test_a_default_service_with_a_newline_in_yaml_is_refused(self, tmp_path: Path) -> None:
        services = {"data_dir": "./data", "default_service": "prod\n"}
        with pytest.raises(ConfigError, match="Invalid service name"):
            _load(tmp_path, {"services": services})

    def test_a_service_key_with_a_newline_in_yaml_is_refused(self, tmp_path: Path) -> None:
        services = {"data_dir": "./data", "default_service": "prod", "configs": {"alpha\n": None}}
        with pytest.raises(ConfigError, match="Invalid service name"):
            _load(tmp_path, {"services": services})

    def test_valid_service_names_in_yaml_still_load(self, tmp_path: Path) -> None:
        services = {"data_dir": "./data", "default_service": "prod", "configs": {"alpha": None}}

        config = _load(tmp_path, {"services": services})

        assert config.services is not None
        assert config.services.default_service == "prod"
        assert list(config.services.configs) == ["alpha"]
