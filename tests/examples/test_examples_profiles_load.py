"""Every example configuration file in ``examples/`` loads.

``examples/`` holds four YAML files: three quick-start profiles and a fuller reference
configuration. A test discovers them by glob, with the directory as a parameter, and loads
each with ``engrava.config.load_config``, so a key the loader no longer accepts, or a value it
now rejects, fails the suite. A control adds a fifth file with an unknown key to a copy of the
directory and shows it is discovered and refused.

A profile the configuration page publishes as a YAML snippet is checked against it: both are
loaded, and every key the snippet sets must have the same value in the example profile
(``auto_embed`` included). The page's profile table links each profile to its snippet, so the
association is read from the page: ``profile-lexical.yaml``, ``profile-network-ollama.yaml``
and ``profile-local.yaml`` have one, ``config.yaml`` has none.

For a profile that names an embedding model and a vector dimension, the pair is asserted from a
small table (``all-MiniLM-L6-v2`` 384, ``nomic-embed-text`` 768). The table itself is checked
against the pairs our own configuration page states. Two files name no model, so no pair is
asserted for them: ``config.yaml`` (a dimension that "must match your embedding model") and
``profile-lexical.yaml`` (no provider at all).

Each file is also pinned whole: its complete loaded configuration, every field and every default
the file does not set, is compared for equality with a golden value (``_examples_golden``), so
that no setting of any example can change without the golden changing in the same commit (the
reference configuration's ``dreaming.enabled`` included).

The lexical profile is also checked for what its section promises: it loads with
``embeddings is None``, and the section still says "No ``embeddings:`` section at all" and "with
no provider configured", so a change to either side fails. A profile may set no key its
published snippet does not.

The module runs under the same in-process guard as the documentation-run tests: no network,
no inherited ``ENGRAVA_*`` variable.
"""

from __future__ import annotations

import re
import shutil
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from engrava.config import ConfigError, load_config
from tests.docs._docs_pages import REPO_ROOT, fenced_blocks
from tests.docs._docs_sandbox import docs_test_environment
from tests.docs._docs_synthetic import (
    assert_autouse_guard_is_active,
    assert_guard_refuses_all_three_calls,
)
from tests.examples._examples_census import EXAMPLES_DIR
from tests.examples._examples_golden import GOLDENS, loaded_dict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from tests.docs._network_guard import RecordingTransport

#: The four files at the tip.
EXPECTED_FILES = (
    "config.yaml",
    "profile-lexical.yaml",
    "profile-local.yaml",
    "profile-network-ollama.yaml",
)


#: The vector dimension of each embedding model an example profile names.
MODEL_DIMENSIONS = {"all-MiniLM-L6-v2": 384, "nomic-embed-text": 768}

#: The example files that name no embedding model, so no pair is asserted for them.
NO_MODEL = ("config.yaml", "profile-lexical.yaml")


def discover_example_yaml(root: Path) -> list[Path]:
    """Return the ``*.yaml`` files directly under ``root``, sorted."""
    return sorted(root.glob("*.yaml"))


EXAMPLE_FILES = discover_example_yaml(EXAMPLES_DIR)


@pytest.fixture(autouse=True)
def hermetic(tmp_path: Path) -> Iterator[RecordingTransport]:
    """Run every test of this module under the network guard, with a clean environment."""
    with docs_test_environment(tmp_path) as transport:
        yield transport


def test_the_in_process_guard_refuses_all_three_socket_calls(
    hermetic: RecordingTransport,
) -> None:
    """Control: under this module's autouse guard, no socket entry point reaches an address."""
    assert_guard_refuses_all_three_calls(hermetic)


def test_the_autouse_fixture_alone_guards_the_process() -> None:
    """Control: no fixture is requested here, so the guard comes from ``autouse`` alone."""
    assert_autouse_guard_is_active()


def test_discovery_finds_the_four_example_files() -> None:
    """The glob finds exactly the files the directory ships."""
    assert [path.name for path in EXAMPLE_FILES] == list(EXPECTED_FILES)


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=[path.name for path in EXAMPLE_FILES])
def test_each_example_yaml_loads(path: Path) -> None:
    """``load_config`` accepts the file."""
    load_config(path)


def test_a_fifth_file_with_an_unknown_key_is_discovered_and_refused(tmp_path: Path) -> None:
    """Control: a copy of the directory with one more file is discovered, and the file fails."""
    root = tmp_path / "examples"
    shutil.copytree(EXAMPLES_DIR, root)
    added = root / "profile-unknown-key.yaml"
    added.write_text(
        'database:\n  path: "./engrava.db"\nno_such_section:\n  value: 1\n', encoding="utf-8"
    )
    found = discover_example_yaml(root)
    assert added in found
    assert len(found) == len(EXPECTED_FILES) + 1
    with pytest.raises(ConfigError, match="no_such_section"):
        load_config(added)


def _pair(document: Any) -> tuple[str, int] | None:  # noqa: ANN401
    """Return ``(model, dimension)`` when a configuration document names both."""
    if not isinstance(document, dict):
        return None
    embeddings = document.get("embeddings")
    vector = (document.get("extensions") or {}).get("vector")
    if not isinstance(embeddings, dict) or not isinstance(vector, dict):
        return None
    model, dimension = embeddings.get("model"), vector.get("dimension")
    if not isinstance(model, str) or not isinstance(dimension, int):
        return None
    return re.sub(r"^sentence-transformers/", "", model), dimension


def check_model_dimension(path: Path) -> None:
    """A profile that names a model must carry the model's vector dimension.

    Raises:
        AssertionError: Naming the file, the model and both dimensions, or a model the table
            does not know.

    """
    model = _model_of(path)
    if model is None:
        assert path.name in NO_MODEL, f"{path.name}: names no model, and is not listed as such"
        return
    assert model in MODEL_DIMENSIONS, f"{path.name}: the model {model!r} is not in the table"
    pair = _pair(yaml.safe_load(path.read_text(encoding="utf-8")))
    assert pair is not None, f"{path.name}: names {model} but no vector dimension"
    assert pair[1] == MODEL_DIMENSIONS[model], (
        f"{path.name}: {model} produces {MODEL_DIMENSIONS[model]}-dimensional vectors, "
        f"the profile sets {pair[1]}"
    )


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=[path.name for path in EXAMPLE_FILES])
def test_each_profile_pairs_its_model_with_the_models_dimension(path: Path) -> None:
    """The model and the vector dimension of a profile agree."""
    check_model_dimension(path)


def _model_of(path: Path) -> str | None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    embeddings = document.get("embeddings") if isinstance(document, dict) else None
    model = embeddings.get("model") if isinstance(embeddings, dict) else None
    return model if isinstance(model, str) else None


def test_the_two_files_that_name_no_model_are_the_ones_listed() -> None:
    """Only ``config.yaml`` and ``profile-lexical.yaml`` name no model."""
    assert tuple(path.name for path in EXAMPLE_FILES if _model_of(path) is None) == NO_MODEL


def test_the_table_equals_the_pairs_our_own_docs_state() -> None:
    """Each model of the table has its dimension stated by the configuration page's profiles."""
    stated: dict[str, set[int]] = {}
    for block in fenced_blocks(REPO_ROOT, "yaml"):
        try:
            documents = list(yaml.safe_load_all(block.body))
        except yaml.YAMLError:
            continue
        for document in documents:
            pair = _pair(document)
            if pair is not None:
                stated.setdefault(pair[0], set()).add(pair[1])
    for model, dimension in MODEL_DIMENSIONS.items():
        found = sorted(stated.get(model, []))
        assert found == [dimension], (
            f"the docs state {found} for {model}, the table says {dimension}"
        )


def test_a_profile_whose_dimension_disagrees_with_its_model_fails(tmp_path: Path) -> None:
    """Control: ``profile-local.yaml`` with 768 in place of 384 fails, and a copy of 384 passes."""
    root = tmp_path / "examples"
    shutil.copytree(EXAMPLES_DIR, root)
    local = root / "profile-local.yaml"
    check_model_dimension(local)
    text = local.read_text(encoding="utf-8")
    assert "dimension: 384" in text
    local.write_text(text.replace("dimension: 384", "dimension: 768"), encoding="utf-8")
    with pytest.raises(AssertionError, match=r"all-MiniLM-L6-v2 produces 384-dimensional vectors"):
        check_model_dimension(local)
    unknown = root / "profile-unknown-model.yaml"
    unknown.write_text(
        "embeddings:\n  provider: ollama\n  model: some-new-model\nextensions:\n"
        "  vector:\n    dimension: 512\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="not in the table"):
        check_model_dimension(unknown)


# ---------------------------------------------------------------------------
# The example profiles against the snippets the configuration page publishes
# ---------------------------------------------------------------------------

_PAGE = "docs/configuration.md"
_TABLE_LINK_RE = re.compile(r"\[`(\w+)`\]\(\.\./examples/(profile-[\w-]+\.yaml)\)")


def published_snippets(root: Path) -> dict[str, str]:
    """Return, by example file name, the YAML snippet the page publishes for that profile.

    The page's profile table links each profile (``[`local`](../examples/profile-local.yaml)``),
    and the snippet is the first ``yaml`` fence after the heading ``### `local```.
    """
    text = (root / _PAGE).read_text(encoding="utf-8")
    snippets: dict[str, str] = {}
    for name, filename in _TABLE_LINK_RE.findall(text):
        heading = re.search(rf"^### `{name}`.*$", text, re.MULTILINE)
        assert heading is not None, f"{_PAGE}: no heading for the {name} profile"
        fence = re.search(r"```yaml\n(.*?)```", text[heading.end() :], re.DOTALL)
        assert fence is not None, f"{_PAGE}: no snippet under the {name} heading"
        snippets[filename] = fence.group(1)
    return snippets


def _leaves(document: Any, prefix: str = "") -> dict[str, Any]:  # noqa: ANN401
    """Flatten a loaded YAML mapping to ``{"a.b.c": value}``."""
    if not isinstance(document, dict):
        return {prefix: document}
    found: dict[str, Any] = {}
    for key, value in document.items():
        found.update(_leaves(value, f"{prefix}.{key}" if prefix else str(key)))
    return found


def check_matches_snippet(profile: Path, snippet: str, scratch: Path) -> None:
    """Load the profile and its published snippet; every key the snippet sets must agree.

    A key the snippet sets must be set in the profile, to the same value, and the profile must
    set no key the snippet does not (the page publishes each profile whole). The loaded
    configurations must be equal as well.

    Raises:
        AssertionError: Naming the profile and the key.

    """
    scratch.mkdir(parents=True, exist_ok=True)
    published = scratch / f"published-{profile.name}"
    published.write_text(snippet, encoding="utf-8")
    snippet_leaves = _leaves(yaml.safe_load(snippet))
    profile_leaves = _leaves(yaml.safe_load(profile.read_text(encoding="utf-8")))
    for key, value in snippet_leaves.items():
        assert key in profile_leaves, f"{profile.name}: the page sets {key}, the profile does not"
        actual = profile_leaves[key]
        assert actual == value, (
            f"{profile.name}: the page sets {key}: {value!r}, the profile has {actual!r}"
        )
    for key in sorted(profile_leaves.keys() - snippet_leaves.keys()):
        message = f"{profile.name}: the profile sets {key}, the page's snippet does not"
        raise AssertionError(message)
    assert load_config(published) == load_config(profile), (
        f"{profile.name}: it sets the same keys as its snippet, but loads differently"
    )


#: What the page's ``lexical`` section promises about the provider.
LEXICAL_PROMISES = ("No `embeddings:` section at all", "with no provider configured")


def _lexical_section(root: Path) -> str:
    """Return the text of the ``### `lexical``` section of the page, white space joined."""
    text = (root / _PAGE).read_text(encoding="utf-8")
    heading = re.search(r"^### `lexical`.*$", text, re.MULTILINE)
    assert heading is not None, f"{_PAGE}: no heading for the lexical profile"
    following = re.search(r"^### ", text[heading.end() :], re.MULTILINE)
    end = heading.end() + following.start() if following else len(text)
    return " ".join(text[heading.end() : end].split())


def check_lexical_has_no_provider(profile: Path, root: Path) -> None:
    """The lexical profile loads no embedding provider, and its page section says so.

    Raises:
        AssertionError: Naming the profile or the page.

    """
    config = load_config(profile)
    assert config.embeddings is None, (
        f"{profile.name}: the page promises no embedding provider, the profile loads "
        f"{config.embeddings!r}"
    )
    section = _lexical_section(root)
    for fragment in LEXICAL_PROMISES:
        assert fragment in section, (
            f"{_PAGE}: the lexical section no longer says {fragment!r}, and the profile "
            "is checked against that promise"
        )


PUBLISHED = published_snippets(REPO_ROOT)

#: The example file that has no snippet on the page.
NO_SNIPPET = ("config.yaml",)


def test_three_profiles_have_a_published_snippet_and_config_yaml_has_none() -> None:
    """The page's table links the three profiles; ``config.yaml`` is not published as a snippet."""
    assert sorted(PUBLISHED) == [
        "profile-lexical.yaml",
        "profile-local.yaml",
        "profile-network-ollama.yaml",
    ]
    assert sorted(path.name for path in EXAMPLE_FILES if path.name not in PUBLISHED) == list(
        NO_SNIPPET
    )


@pytest.mark.parametrize("filename", sorted(PUBLISHED))
def test_each_published_profile_matches_its_snippet(filename: str, tmp_path: Path) -> None:
    """Every key the configuration page sets for a profile has the same value in the example."""
    check_matches_snippet(EXAMPLES_DIR / filename, PUBLISHED[filename], tmp_path)


def test_a_profile_that_disagrees_with_its_snippet_fails(tmp_path: Path) -> None:
    """Control: ``auto_embed: false`` in the local profile, or a missing key, is named."""
    root = tmp_path / "examples"
    shutil.copytree(EXAMPLES_DIR, root)
    local = root / "profile-local.yaml"
    snippet = PUBLISHED["profile-local.yaml"]
    check_matches_snippet(local, snippet, tmp_path / "scratch")
    text = local.read_text(encoding="utf-8")
    assert "auto_embed: true" in text
    local.write_text(text.replace("auto_embed: true", "auto_embed: false"), encoding="utf-8")
    with pytest.raises(AssertionError, match=r"the page sets embeddings\.auto_embed: True"):
        check_matches_snippet(local, snippet, tmp_path / "scratch")
    local.write_text(text.replace("  auto_embed: true\n", ""), encoding="utf-8")
    with pytest.raises(AssertionError, match=r"the page sets embeddings\.auto_embed, the profile"):
        check_matches_snippet(local, snippet, tmp_path / "scratch")


def test_the_lexical_profile_loads_no_provider_and_its_page_section_says_so() -> None:
    """``profile-lexical.yaml`` loads with ``embeddings is None``; the page promises that."""
    check_lexical_has_no_provider(EXAMPLES_DIR / "profile-lexical.yaml", REPO_ROOT)


def test_a_lexical_profile_that_gains_a_provider_fails(tmp_path: Path) -> None:
    """Control: ``embeddings: {provider: ollama}`` added to the lexical profile is named."""
    root = tmp_path / "examples"
    shutil.copytree(EXAMPLES_DIR, root)
    lexical = root / "profile-lexical.yaml"
    check_lexical_has_no_provider(lexical, REPO_ROOT)
    lexical.write_text(
        lexical.read_text(encoding="utf-8") + "embeddings:\n  provider: ollama\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match=r"profile-lexical\.yaml: the page promises no embed"):
        check_lexical_has_no_provider(lexical, REPO_ROOT)
    with pytest.raises(AssertionError, match=r"the profile sets embeddings\.provider"):
        check_matches_snippet(lexical, PUBLISHED["profile-lexical.yaml"], tmp_path / "scratch")


@pytest.mark.parametrize("fragment", LEXICAL_PROMISES)
def test_a_page_that_stops_promising_no_provider_fails(tmp_path: Path, fragment: str) -> None:
    """Control: a copy of the page without one of the two sentences fails the lexical check."""
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    page = (REPO_ROOT / _PAGE).read_text(encoding="utf-8")
    assert fragment in " ".join(page.split())
    changed = page.replace(fragment, "An embedding provider is optional")
    if changed == page:  # the sentence wraps over two lines on the page
        changed = re.sub(r"\s+".join(map(re.escape, fragment.split())), "Some text", page)
    assert changed != page
    (root / _PAGE).write_text(changed, encoding="utf-8")
    with pytest.raises(AssertionError, match=r"the lexical section no longer says"):
        check_lexical_has_no_provider(EXAMPLES_DIR / "profile-lexical.yaml", root)


# ---------------------------------------------------------------------------
# The complete loaded value of each example, pinned
# ---------------------------------------------------------------------------


def check_golden(path: Path, golden: dict[str, Any]) -> None:
    """The whole loaded configuration of ``path`` equals its golden value, field by field.

    Raises:
        AssertionError: Naming the file and every field whose loaded value is not the golden
            one, or that is on one side only.

    """
    actual = loaded_dict(load_config(path))
    if actual == golden:
        return
    loaded, pinned = _leaves(actual), _leaves(golden)
    differences = [
        f"{key}: loaded {loaded.get(key, '<absent>')!r}, golden {pinned.get(key, '<absent>')!r}"
        for key in sorted(loaded.keys() | pinned.keys())
        if loaded.get(key, "<absent>") != pinned.get(key, "<absent>")
    ]
    message = f"{path.name}: the loaded configuration is not its golden value: " + "; ".join(
        differences
    )
    raise AssertionError(message)


def check_every_file_has_a_golden(files: list[Path]) -> None:
    """Every example file has a golden value and every golden value has its file.

    Raises:
        AssertionError: Naming the files that have no golden value, and the golden values that
            have no file.

    """
    names = {path.name for path in files}
    missing, stale = sorted(names - GOLDENS.keys()), sorted(GOLDENS.keys() - names)
    if missing or stale:
        message = (
            f"example files with no golden value: {missing}; golden values with no file: {stale}"
        )
        raise AssertionError(message)


def test_every_example_file_has_a_golden_value() -> None:
    """The four example files and the four golden values are the same set."""
    check_every_file_has_a_golden(EXAMPLE_FILES)


def test_a_fifth_example_file_fails_until_it_has_a_golden_value(tmp_path: Path) -> None:
    """Control: a copy of the directory with one more file, or one fewer, fails the census."""
    root = tmp_path / "examples"
    shutil.copytree(EXAMPLES_DIR, root)
    (root / "profile-extra.yaml").write_text(
        'database:\n  path: "./engrava.db"\n', encoding="utf-8"
    )
    with pytest.raises(AssertionError, match=r"no golden value: \['profile-extra\.yaml'\]"):
        check_every_file_has_a_golden(discover_example_yaml(root))
    (root / "profile-extra.yaml").unlink()
    (root / "profile-local.yaml").unlink()
    with pytest.raises(
        AssertionError, match=r"golden values with no file: \['profile-local\.yaml'\]"
    ):
        check_every_file_has_a_golden(discover_example_yaml(root))


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=[path.name for path in EXAMPLE_FILES])
def test_each_example_loads_to_its_golden_value(path: Path) -> None:
    """Every field of the loaded configuration, defaults included, equals the pinned value."""
    check_golden(path, GOLDENS[path.name])


@pytest.mark.parametrize(
    ("name", "edit", "field"),
    [
        pytest.param(
            "config.yaml",
            lambda text: text.replace(
                "    enabled: true\n    schedule_every", "    enabled: false\n    schedule_every"
            ),
            "dreaming",
            id="dreaming-off",
        ),
        pytest.param(
            "profile-local.yaml",
            lambda text: text.replace("auto_embed: true", "auto_embed: false"),
            "embeddings.auto_embed",
            id="auto-embed-off",
        ),
        pytest.param(
            "profile-network-ollama.yaml",
            lambda text: text.replace("localhost:11434", "example.invalid:11434"),
            "embeddings.base_url",
            id="base-url",
        ),
        pytest.param(
            "profile-lexical.yaml",
            lambda text: text + "embeddings:\n  provider: ollama\n",
            "embeddings.provider",
            id="lexical-gains-a-provider",
        ),
        pytest.param(
            "profile-lexical.yaml",
            lambda text: text + "search:\n  default_fts_weight: 0.4\n",
            "search.default_fts_weight",
            id="a-default-weight",
        ),
        pytest.param(
            "config.yaml",
            lambda text: text + "journal:\n  enabled: true\n",
            "journal.enabled",
            id="journal-on-reference",
        ),
        pytest.param(
            "profile-local.yaml",
            lambda text: text + "journal:\n  enabled: true\n",
            "journal.enabled",
            id="journal-on-local",
        ),
        pytest.param(
            "profile-network-ollama.yaml",
            lambda text: text + "journal:\n  enabled: true\n",
            "journal.enabled",
            id="journal-on-network",
        ),
    ],
)
def test_a_changed_example_fails_its_golden_value(
    tmp_path: Path, name: str, edit: Callable[[str], str], field: str
) -> None:
    """Control: any change to an example, a default it inherits included, is named.

    The loaded value of ``config.yaml`` with ``dreaming.enabled`` off is the reviewer's case:
    the file promises dreaming out of the box, and the loader accepted it switched off.
    """
    root = tmp_path / "examples"
    shutil.copytree(EXAMPLES_DIR, root)
    path = root / name
    check_golden(path, GOLDENS[name])
    original = path.read_text(encoding="utf-8")
    path.write_text(edit(original), encoding="utf-8")
    assert path.read_text(encoding="utf-8") != original, "the edit changed nothing"
    with pytest.raises(
        AssertionError, match=rf"{name}: the loaded configuration is not its golden"
    ) as caught:
        check_golden(path, GOLDENS[name])
    assert field in str(caught.value)
