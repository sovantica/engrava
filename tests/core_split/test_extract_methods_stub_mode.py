"""Unit tests for ``scripts/extract_methods.py``'s stub mode.

Each case runs the tool's own ``main()`` entry point against synthetic
source and target files under ``tmp_path`` -- not a reimplementation of the
split, and not the real ``engrava_core.py`` -- so a regression in the stub
logic itself is what these cases catch. Every case asserts the *exact* text
left in the source and inserted into the target (not just "it parses"),
that the generated delegating call parses and forwards every parameter, and
that ``ruff format --check`` leaves the generated text unchanged, matching
the module docstring's claim that the output is already in ``ruff format``'s
own shape.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING

import pytest

from scripts import extract_methods

if TYPE_CHECKING:
    from pathlib import Path

_TARGET_SCAFFOLD = """\
class Target:
    def __init__(self, core):
        self._core = core

    async def existing(self) -> None:
        \"\"\"Pre-existing method the tool anchors its insertion after.\"\"\"
        return None
"""


def _write(path: Path, text: str) -> None:
    path.write_text(textwrap.dedent(text), encoding="utf-8")


def _run(
    tmp_path: Path,
    source_text: str,
    *,
    methods: list[str],
    stubs: list[str],
    delegate_attr: str = "_retrieval",
    rewrites: list[str] | None = None,
) -> tuple[str, str]:
    """Run the tool for real and return ``(new source text, new target text)``."""
    source_path = tmp_path / "source.py"
    target_path = tmp_path / "target.py"
    _write(source_path, source_text)
    _write(target_path, _TARGET_SCAFFOLD)

    argv = [
        "--source",
        str(source_path),
        "--source-class",
        "Source",
        "--target",
        str(target_path),
        "--target-class",
        "Target",
    ]
    for name in methods:
        argv += ["--method", name]
    for name in stubs:
        argv += ["--stub", name]
    argv += ["--delegate-attr", delegate_attr]
    for rewrite in rewrites or []:
        argv += ["--rewrite", rewrite]

    exit_code = extract_methods.main(argv)
    assert exit_code == 0
    return source_path.read_text(encoding="utf-8"), target_path.read_text(encoding="utf-8")


def _assert_ruff_format_clean(path: Path, text: str) -> None:
    """Fail if ``ruff format --check`` would change *text*."""
    path.write_text(text, encoding="utf-8")
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "ruff", "format", "--check", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"ruff format --check would change {path}:\n{result.stdout}\n{result.stderr}"
    )


class TestAsyncStub:
    """An ``async def`` stub with positional-or-keyword and keyword-only parameters."""

    SOURCE = '''\
    class Source:
        def __init__(self, x):
            self._x = x

        async def recall(self, key: str, *, top_k: int = 5) -> list[str]:
            """Recall things.

            Args:
                key: the key.
                top_k: how many.

            Returns:
                A list.

            """
            value = self._x.get(key)
            return [value] * top_k
    '''

    def test_source_keeps_signature_and_docstring_then_a_delegating_call(
        self, tmp_path: Path
    ) -> None:
        source_text, _ = _run(
            tmp_path,
            self.SOURCE,
            methods=["recall"],
            stubs=["recall"],
            rewrites=["self._x=>self._core._x"],
        )
        expected = '''\
        class Source:
            def __init__(self, x):
                self._x = x

            async def recall(self, key: str, *, top_k: int = 5) -> list[str]:
                """Recall things.

                Args:
                    key: the key.
                    top_k: how many.

                Returns:
                    A list.

                """
                return await self._retrieval.recall(
                    key=key,
                    top_k=top_k,
                )
        '''
        assert source_text == textwrap.dedent(expected)

    def test_target_gets_generated_docstring_and_the_rewritten_real_body(
        self, tmp_path: Path
    ) -> None:
        _, target_text = _run(
            tmp_path,
            self.SOURCE,
            methods=["recall"],
            stubs=["recall"],
            rewrites=["self._x=>self._core._x"],
        )
        expected_tail = '''\

        async def recall(self, key: str, *, top_k: int = 5) -> list[str]:
            """Body of :meth:`Source.recall`; see its docstring."""
            value = self._core._x.get(key)
            return [value] * top_k
        '''
        expected_target_tail = textwrap.indent(textwrap.dedent(expected_tail), "    ")
        assert target_text == _TARGET_SCAFFOLD + expected_target_tail

    def test_generated_call_parses_and_forwards_every_parameter_by_keyword(
        self, tmp_path: Path
    ) -> None:
        source_text, _ = _run(
            tmp_path,
            self.SOURCE,
            methods=["recall"],
            stubs=["recall"],
            rewrites=["self._x=>self._core._x"],
        )
        tree = ast.parse(source_text)
        (cls,) = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        (recall,) = [n for n in cls.body if isinstance(n, ast.AsyncFunctionDef)]
        call_stmt = recall.body[-1]
        assert isinstance(call_stmt, ast.Return)
        call = call_stmt.value
        assert isinstance(call, ast.Await)
        assert isinstance(call.value, ast.Call)
        kw_names = [kw.arg for kw in call.value.keywords]
        assert kw_names == ["key", "top_k"]
        assert call.value.args == []

    def test_ruff_format_check_leaves_both_files_unchanged(self, tmp_path: Path) -> None:
        source_text, target_text = _run(
            tmp_path,
            self.SOURCE,
            methods=["recall"],
            stubs=["recall"],
            rewrites=["self._x=>self._core._x"],
        )
        _assert_ruff_format_clean(tmp_path / "check_source.py", source_text)
        _assert_ruff_format_clean(tmp_path / "check_target.py", target_text)


class TestSyncStubWithNoParameters:
    """A plain ``def`` stub with no parameters but ``self`` gets a one-line call, no ``await``."""

    SOURCE = '''\
    class Source:
        def __init__(self, x):
            self._x = x

        def count(self) -> int:
            """Count things."""
            return len(self._x)
    '''

    def test_source_and_target_text(self, tmp_path: Path) -> None:
        source_text, target_text = _run(
            tmp_path,
            self.SOURCE,
            methods=["count"],
            stubs=["count"],
            rewrites=["self._x=>self._core._x"],
        )
        expected_source = '''\
        class Source:
            def __init__(self, x):
                self._x = x

            def count(self) -> int:
                """Count things."""
                return self._retrieval.count()
        '''
        assert source_text == textwrap.dedent(expected_source)

        expected_tail = '''\

        def count(self) -> int:
            """Body of :meth:`Source.count`; see its docstring."""
            return len(self._core._x)
        '''
        expected_target_tail = textwrap.indent(textwrap.dedent(expected_tail), "    ")
        assert target_text == _TARGET_SCAFFOLD + expected_target_tail

    def test_ruff_format_check_leaves_it_unchanged(self, tmp_path: Path) -> None:
        source_text, target_text = _run(
            tmp_path,
            self.SOURCE,
            methods=["count"],
            stubs=["count"],
            rewrites=["self._x=>self._core._x"],
        )
        _assert_ruff_format_clean(tmp_path / "check_source.py", source_text)
        _assert_ruff_format_clean(tmp_path / "check_target.py", target_text)


class TestDryRunShowsTheGeneratedStub:
    """``--dry-run`` prints each stub's generated source-side text, and writes neither file.

    Reuses ``TestSyncStubWithNoParameters``'s fixture, whose generated stub
    (``count``'s body replaced by one forwarding call) is already pinned
    exactly by that class's own ``test_source_and_target_text``.
    """

    SOURCE = TestSyncStubWithNoParameters.SOURCE

    def test_dry_run_prints_the_stub_and_writes_neither_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        source_path = tmp_path / "source.py"
        target_path = tmp_path / "target.py"
        _write(source_path, self.SOURCE)
        _write(target_path, _TARGET_SCAFFOLD)
        original_source = source_path.read_text(encoding="utf-8")
        original_target = target_path.read_text(encoding="utf-8")

        exit_code = extract_methods.main(
            [
                "--source",
                str(source_path),
                "--source-class",
                "Source",
                "--target",
                str(target_path),
                "--target-class",
                "Target",
                "--method",
                "count",
                "--stub",
                "count",
                "--delegate-attr",
                "_retrieval",
                "--rewrite",
                "self._x=>self._core._x",
                "--dry-run",
            ]
        )
        assert exit_code == 0

        captured = capsys.readouterr()
        expected_stub_lines = [
            "    def count(self) -> int:",
            '        """Count things."""',
            "        return self._retrieval.count()",
        ]
        expected_block = "\n".join(f"    | {line}" for line in expected_stub_lines)
        assert expected_block in captured.out, captured.out

        # dry-run never touches either file.
        assert source_path.read_text(encoding="utf-8") == original_source
        assert target_path.read_text(encoding="utf-8") == original_target


class TestDecoratedStubWithNoqa:
    """A decorator and a ``# noqa`` on the ``def`` line move to the source unchanged."""

    SOURCE = '''\
    class Source:
        def __init__(self, x):
            self._x = x

        @some_decorator
        async def search(self, query: str) -> list[str]:  # noqa: PLR0911
            """Search things."""
            return [self._x, query]
    '''

    def test_decorator_and_noqa_survive_verbatim_in_the_source(self, tmp_path: Path) -> None:
        source_text, _ = _run(
            tmp_path,
            self.SOURCE,
            methods=["search"],
            stubs=["search"],
            rewrites=["self._x=>self._core._x"],
        )
        expected = '''\
        class Source:
            def __init__(self, x):
                self._x = x

            @some_decorator
            async def search(self, query: str) -> list[str]:  # noqa: PLR0911
                """Search things."""
                return await self._retrieval.search(
                    query=query,
                )
        '''
        assert source_text == textwrap.dedent(expected)

    def test_decorator_and_noqa_also_survive_verbatim_in_the_target(self, tmp_path: Path) -> None:
        _, target_text = _run(
            tmp_path,
            self.SOURCE,
            methods=["search"],
            stubs=["search"],
            rewrites=["self._x=>self._core._x"],
        )
        expected_tail = '''\

        @some_decorator
        async def search(self, query: str) -> list[str]:  # noqa: PLR0911
            """Body of :meth:`Source.search`; see its docstring."""
            return [self._core._x, query]
        '''
        expected_target_tail = textwrap.indent(textwrap.dedent(expected_tail), "    ")
        assert target_text == _TARGET_SCAFFOLD + expected_target_tail


class TestStubInTheMiddleOfARun:
    """A stub flanked by non-stubbed members in the same run.

    ``before`` and ``after`` are fully moved and deleted, as any non-stubbed
    member would be; ``mid_stub`` keeps its reduced source form in place. A
    comment between ``before`` and ``mid_stub`` is preserved on the target
    side exactly where it sat, proving the per-member-plus-gap reconstruction
    does not need a run to be stub-free to keep an inline comment.
    """

    SOURCE = '''\
    class Source:
        def __init__(self, x):
            self._x = x

        def before(self) -> int:
            """Before method."""
            return 1

        # a banner comment between before and the stub
        async def mid_stub(self) -> int:
            """Zero-param stub."""
            return self._x

        async def after(self) -> int:
            """After method."""
            return 3
    '''

    def test_source_keeps_only_the_stub_remainder(self, tmp_path: Path) -> None:
        source_text, _ = _run(
            tmp_path,
            self.SOURCE,
            methods=["before", "mid_stub", "after"],
            stubs=["mid_stub"],
        )
        expected = '''\
        class Source:
            def __init__(self, x):
                self._x = x

            async def mid_stub(self) -> int:
                """Zero-param stub."""
                return await self._retrieval.mid_stub()
        '''
        assert source_text == textwrap.dedent(expected)

    def test_target_gets_all_three_in_original_order_with_the_comment_kept(
        self, tmp_path: Path
    ) -> None:
        _, target_text = _run(
            tmp_path,
            self.SOURCE,
            methods=["before", "mid_stub", "after"],
            stubs=["mid_stub"],
        )
        expected_tail = '''\

        def before(self) -> int:
            """Before method."""
            return 1

        # a banner comment between before and the stub
        async def mid_stub(self) -> int:
            """Body of :meth:`Source.mid_stub`; see its docstring."""
            return self._x

        async def after(self) -> int:
            """After method."""
            return 3
        '''
        expected_target_tail = textwrap.indent(textwrap.dedent(expected_tail), "    ")
        assert target_text == _TARGET_SCAFFOLD + expected_target_tail


class TestRefusals:
    """Each documented refusal raises ``ValueError``, naming the method and the reason."""

    def test_refuses_a_stub_with_star_args(self, tmp_path: Path) -> None:
        source = '''\
        class Source:
            def __init__(self, x):
                self._x = x

            async def bad(self, *args: int) -> int:
                """Has *args."""
                return sum(args)
        '''
        with pytest.raises(ValueError, match=r"bad.*\*args"):
            _run(tmp_path, source, methods=["bad"], stubs=["bad"])

    def test_refuses_a_stub_with_star_star_kwargs(self, tmp_path: Path) -> None:
        source = '''\
        class Source:
            def __init__(self, x):
                self._x = x

            async def bad(self, **kwargs: int) -> int:
                """Has **kwargs."""
                return sum(kwargs.values())
        '''
        with pytest.raises(ValueError, match=r"bad.*\*\*kwargs"):
            _run(tmp_path, source, methods=["bad"], stubs=["bad"])

    def test_refuses_a_stub_with_no_docstring(self, tmp_path: Path) -> None:
        source = """\
        class Source:
            def __init__(self, x):
                self._x = x

            def no_doc(self) -> int:
                return 4
        """
        with pytest.raises(ValueError, match=r"no_doc.*no docstring"):
            _run(tmp_path, source, methods=["no_doc"], stubs=["no_doc"])

    def test_cli_refuses_a_stub_not_also_given_as_a_method(self, tmp_path: Path) -> None:
        source_path = tmp_path / "source.py"
        target_path = tmp_path / "target.py"
        _write(
            source_path,
            '''\
            class Source:
                async def mid_stub(self) -> int:
                    """Doc."""
                    return 1
            ''',
        )
        _write(target_path, _TARGET_SCAFFOLD)

        with pytest.raises(SystemExit):
            extract_methods.main(
                [
                    "--source",
                    str(source_path),
                    "--source-class",
                    "Source",
                    "--target",
                    str(target_path),
                    "--target-class",
                    "Target",
                    "--method",
                    "before",
                    "--stub",
                    "mid_stub",
                    "--delegate-attr",
                    "_retrieval",
                ]
            )

    def test_cli_refuses_a_stub_with_no_delegate_attr(self, tmp_path: Path) -> None:
        source_path = tmp_path / "source.py"
        target_path = tmp_path / "target.py"
        _write(
            source_path,
            '''\
            class Source:
                async def mid_stub(self) -> int:
                    """Doc."""
                    return 1
            ''',
        )
        _write(target_path, _TARGET_SCAFFOLD)

        with pytest.raises(SystemExit):
            extract_methods.main(
                [
                    "--source",
                    str(source_path),
                    "--source-class",
                    "Source",
                    "--target",
                    str(target_path),
                    "--target-class",
                    "Target",
                    "--method",
                    "mid_stub",
                    "--stub",
                    "mid_stub",
                ]
            )
