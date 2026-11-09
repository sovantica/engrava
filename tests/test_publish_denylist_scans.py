"""The publish gate's scans and exit codes, run on temporary repositories and archives.

Every term is invented (see ``_publish_denylist_support``). After every case, the
captured stdout and stderr are checked for any fragment of any term.
"""

from __future__ import annotations

import re
import tarfile
from typing import TYPE_CHECKING

import pytest

from tests._publish_denylist_support import (
    CONTROL_DENYLIST,
    CONTROL_TERMS,
    DENYLIST,
    ENV_NAME,
    LONG_SPELLINGS,
    OVERLAP_DENYLIST,
    OVERLAP_TERMS,
    SHORT_TERM,
    SINGLE_TERM,
    WHITESPACE_SPELLINGS,
    assert_no_fragment,
    assert_no_term,
    clean_repo,
    commit,
    git,
    init_repo,
    load_module,
    make_sdist,
    make_wheel,
    run_gate,
    write_tracked,
)

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

RECORD = re.compile(
    r"^(tree|history|wheel|sdist|changelog|generated|output): .+ ?(\(name\)|:\d+): term [1-9]\d*$"
)
NAME_FORMS = ("{t}.py", "my_{t}", "{t}-cli", "{t}_adapter", "pkg/{t}/mod.py", "{t}")
ALL_TERMS = (
    ("zorblax-quuxnode", 1),
    ("zorblax_quuxnode", 1),
    ("zorblax quuxnode", 1),
    (SINGLE_TERM, 2),
    (SINGLE_TERM.upper(), 2),
    (SHORT_TERM, 3),
)


@pytest.fixture(scope="module")
def gate() -> ModuleType:
    return load_module()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return clean_repo(tmp_path / "repo")


@pytest.fixture
def scan(
    gate: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> object:
    def run(cwd: Path, *arguments: str, denylist: str | None = DENYLIST) -> tuple[int, str, str]:
        monkeypatch.chdir(cwd)
        environment = {} if denylist is None else {ENV_NAME: denylist}
        code = gate.main(list(arguments), environment)
        captured = capsys.readouterr()
        assert_no_term(captured.out, captured.err)
        return code, captured.out, captured.err

    return run


class TestTree:
    def test_a_clean_tree_exits_zero(self, repo: Path, scan: object) -> None:
        code, out, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err) == (0, "")
        assert "clean (tree)" in out

    def test_a_hit_in_a_tracked_files_content_exits_one_with_an_opaque_record(
        self, repo: Path, scan: object
    ) -> None:
        write_tracked(repo, "notes.txt", f"one\nuses {SINGLE_TERM} here\n")
        code, out, err = scan(repo, "--tree")  # type: ignore[operator]
        assert code == 1
        assert out == ""
        assert err.splitlines()[0] == "tree: notes.txt:2: term 2"
        assert err.splitlines()[-1].startswith("FAIL: 1 finding(s)")

    def test_a_hit_in_a_tracked_files_path_exits_one_with_a_sanitized_path(
        self, repo: Path, scan: object
    ) -> None:
        write_tracked(repo, f"src/{SINGLE_TERM}_helper.py", "clean\n")
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0] == "tree: src/[***]_helper.py (name): term 2"

    @pytest.mark.parametrize("form", NAME_FORMS)
    @pytest.mark.parametrize(("spelling", "number"), ALL_TERMS)
    def test_a_term_in_a_file_name_is_a_hit_in_every_form(
        self, repo: Path, scan: object, spelling: str, number: int, form: str
    ) -> None:
        write_tracked(repo, form.format(t=spelling), "clean\n")
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0].endswith(f"(name): term {number}")

    @pytest.mark.parametrize("spelling", LONG_SPELLINGS)
    def test_every_spelling_of_a_term_in_content_is_a_hit(
        self, repo: Path, scan: object, spelling: str
    ) -> None:
        write_tracked(repo, "doc.txt", f"see {spelling} for details\n")
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "tree: doc.txt:1: term 1")

    @pytest.mark.parametrize(
        "text",
        ["xfrumbletonx", "frumbletons", "xqz", "qzx", "1qz", "qz2", "zorblaxquuxnode"],
    )
    def test_a_term_inside_a_longer_word_is_not_a_hit(
        self, repo: Path, scan: object, text: str
    ) -> None:
        write_tracked(repo, "word.txt", f"{text}\n")
        write_tracked(repo, f"{text}.txt", "clean\n")
        assert scan(repo, "--tree")[0] == 0  # type: ignore[operator]

    def test_an_untracked_file_is_not_part_of_the_tree(self, repo: Path, scan: object) -> None:
        (repo / "scratch.txt").write_text(f"{SINGLE_TERM}\n", encoding="utf-8")
        assert scan(repo, "--tree")[0] == 0  # type: ignore[operator]

    def test_a_binary_files_name_is_checked_and_its_bytes_are_not(
        self, repo: Path, scan: object
    ) -> None:
        write_tracked(repo, "data.bin", b"\x00\x01" + SINGLE_TERM.encode() + b"\x00")
        assert scan(repo, "--tree")[0] == 0  # type: ignore[operator]
        write_tracked(repo, f"{SINGLE_TERM}.bin", b"\x00\x01\x02")
        assert scan(repo, "--tree")[0] == 1  # type: ignore[operator]

    def test_utf16_text_with_a_byte_order_mark_is_scanned(self, repo: Path, scan: object) -> None:
        write_tracked(repo, "wide.txt", f"a\n{SINGLE_TERM}\n".encode("utf-16"))
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "tree: wide.txt:2: term 2")

    def test_a_tracked_symlinks_target_path_is_its_content_and_is_not_followed(
        self, repo: Path, scan: object, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside.txt"
        outside.write_text(f"{SINGLE_TERM}\n", encoding="utf-8")
        (repo / "link").symlink_to(outside)
        git(repo, "add", "link")
        assert scan(repo, "--tree")[0] == 0  # type: ignore[operator]
        (repo / "named").symlink_to(f"missing/{SINGLE_TERM}/target")
        git(repo, "add", "named")
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "tree: named:1: term 2")

    def test_a_tracked_file_deleted_from_the_work_tree_is_skipped(
        self, repo: Path, scan: object
    ) -> None:
        (repo / "README.txt").unlink()
        assert scan(repo, "--tree")[0] == 0  # type: ignore[operator]

    def test_a_name_with_a_line_break_cannot_forge_a_record(self, repo: Path, scan: object) -> None:
        write_tracked(repo, f"a\nFAIL: forged {SINGLE_TERM}", "clean\n")
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert code == 1
        assert all(RECORD.match(line) or line.startswith("FAIL: 1") for line in err.splitlines())
        assert not any(line.startswith("FAIL: forged") for line in err.splitlines())

    def test_only_the_first_hundred_records_are_printed(self, repo: Path, scan: object) -> None:
        write_tracked(repo, "many.txt", f"{SINGLE_TERM}\n" * 105)
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        lines = err.splitlines()
        assert code == 1
        assert sum(1 for line in lines if line.startswith("tree: many.txt:")) == 100
        assert "... and 5 more" in lines

    def test_a_subdirectory_is_refused_because_it_lists_part_of_the_tree(
        self, repo: Path, scan: object
    ) -> None:
        (repo / "sub").mkdir()
        code, _, err = scan(repo / "sub", "--tree")  # type: ignore[operator]
        assert code == 2
        assert "top of the repository" in err

    def test_a_directory_that_is_not_a_repository_is_refused(
        self, tmp_path: Path, scan: object
    ) -> None:
        plain = tmp_path / "plain"
        plain.mkdir()
        code, _, err = scan(plain, "--tree")  # type: ignore[operator]
        assert code == 2
        assert err == "no verified scan: git could not locate the repository top\n"


class TestOverlappingOccurrencesInTheTree:
    @pytest.mark.parametrize(
        "name",
        [
            "zorblax zorblax zorblax.txt",
            "zorblax-zorblax_zorblax.txt",
            "zorblax_zorblax-zorblax.txt",
            "ovlpa ovlpb ovlpc.txt",
            "ovlpa-ovlpb_ovlpc.txt",
        ],
    )
    def test_a_name_with_overlapping_occurrences_is_masked_whole(
        self, repo: Path, scan: object, name: str
    ) -> None:
        write_tracked(repo, name, "clean\n")
        code, out, err = scan(repo, "--tree", denylist=OVERLAP_DENYLIST)  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0].startswith("tree: [***].txt (name): term ")
        assert_no_fragment(OVERLAP_TERMS, out, err)

    def test_a_content_line_with_overlapping_occurrences_is_found_and_not_echoed(
        self, repo: Path, scan: object
    ) -> None:
        write_tracked(repo, "notes.txt", "x\nzorblax zorblax zorblax\n")
        code, out, err = scan(repo, "--tree", denylist=OVERLAP_DENYLIST)  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "tree: notes.txt:2: term 1")
        assert_no_fragment(OVERLAP_TERMS, out, err)

    def test_overlapping_matches_in_a_wheel_member_name_are_masked_whole(
        self, tmp_path: Path, scan: object
    ) -> None:
        wheel = make_wheel(
            tmp_path / "pkg-1.0-py3-none-any.whl", {"pkg/zorblax zorblax zorblax.txt": b"\x00"}
        )
        code, out, err = scan(tmp_path, "--wheel", str(wheel), denylist=OVERLAP_DENYLIST)  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (
            1,
            "wheel: pkg-1.0-py3-none-any.whl!pkg/[***].txt (name): term 1",
        )
        assert_no_fragment(OVERLAP_TERMS, out, err)


class TestWhitespaceSpellingsInTheTree:
    NOTES = "# Notes\n\nSome intro text, and then the zorblax{gap}quuxnode appears.\nMore text.\n"

    @pytest.mark.parametrize(
        ("ending", "gap"),
        [("\n", "\n"), ("\r\n", "\r\n"), ("\n", "\n\n"), ("\r\n", "\r\n  ")],
        ids=["lf", "crlf", "blank-line", "crlf-indented"],
    )
    def test_a_term_wrapped_across_a_line_break_in_markdown_is_found_where_it_starts(
        self, repo: Path, scan: object, ending: str, gap: str
    ) -> None:
        text = self.NOTES.format(gap=gap).replace("\n", ending)
        write_tracked(repo, "notes.md", text.encode())
        code, out, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "tree: notes.md:3: term 1")
        assert out == ""

    @pytest.mark.parametrize("spelling", WHITESPACE_SPELLINGS)
    def test_every_whitespace_spelling_in_content_is_found_at_its_line(
        self, repo: Path, scan: object, spelling: str
    ) -> None:
        write_tracked(repo, "doc.txt", f"one\ntwo {spelling} three\n".encode())
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "tree: doc.txt:2: term 1")

    @pytest.mark.parametrize("spelling", WHITESPACE_SPELLINGS)
    def test_every_whitespace_spelling_in_a_name_is_masked_whole(
        self, repo: Path, scan: object, spelling: str
    ) -> None:
        write_tracked(repo, f"dir/{spelling}.txt", "clean\n")
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0] == "tree: dir/[***].txt (name): term 1"

    def test_a_term_written_with_a_tab_finds_the_space_the_hyphen_and_the_wrapped_spelling(
        self, repo: Path, scan: object
    ) -> None:
        write_tracked(repo, "a.txt", "see zorblax quuxnode\n")
        write_tracked(repo, "b.txt", "see zorblax-quuxnode\n")
        write_tracked(repo, "c.md", b"see zorblax\r\nquuxnode\n")
        code, _, err = scan(repo, "--tree", denylist="zorblax\tquuxnode")  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[:3] == [
            "tree: a.txt:1: term 1",
            "tree: b.txt:1: term 1",
            "tree: c.md:1: term 1",
        ]

    def test_two_words_on_separate_lines_with_other_text_between_are_not_a_hit(
        self, repo: Path, scan: object
    ) -> None:
        write_tracked(repo, "words.txt", "zorblax\nand then\nquuxnode\n")
        assert scan(repo, "--tree")[0] == 0  # type: ignore[operator]


class TestControlCharactersInTheTree:
    @pytest.mark.parametrize("term", CONTROL_TERMS)
    def test_a_tracked_name_with_a_control_character_in_the_term_is_masked_whole(
        self, repo: Path, scan: object, term: str
    ) -> None:
        write_tracked(repo, f"dir/{term}.txt", "clean\n")
        code, out, err = scan(repo, "--tree", denylist=CONTROL_DENYLIST)  # type: ignore[operator]
        assert code == 1
        number = CONTROL_TERMS.index(term) + 1
        assert err.splitlines()[0] == f"tree: dir/[***].txt (name): term {number}"
        assert_no_fragment(CONTROL_TERMS, out, err)

    @pytest.mark.parametrize("term", CONTROL_TERMS)
    def test_content_with_a_control_character_in_the_term_is_found_and_not_echoed(
        self, repo: Path, scan: object, term: str
    ) -> None:
        write_tracked(repo, "notes.txt", f"one\nsee {term} here\n")
        code, out, err = scan(repo, "--tree", denylist=CONTROL_DENYLIST)  # type: ignore[operator]
        number = CONTROL_TERMS.index(term) + 1
        assert (code, err.splitlines()[0]) == (1, f"tree: notes.txt:2: term {number}")
        assert_no_fragment(CONTROL_TERMS, out, err)

    def test_a_stored_finding_never_holds_the_term(self, gate: ModuleType) -> None:
        scanner = gate.Scanner(gate.Matcher(list(CONTROL_TERMS)))
        scanner.scan_name("tree", "dir/zorblax\tquuxnode.txt\x1b")
        assert [finding.label for finding in scanner.findings] == ["dir/[***].txt?"]

    def test_an_archive_member_name_with_the_term_is_masked_whole(
        self, tmp_path: Path, scan: object
    ) -> None:
        wheel = make_wheel(
            tmp_path / "pkg-1.0-py3-none-any.whl", {"pkg/zorblax\tquuxnode.py": b"x"}
        )
        code, out, err = scan(tmp_path, "--wheel", str(wheel), denylist=CONTROL_DENYLIST)  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (
            1,
            "wheel: pkg-1.0-py3-none-any.whl!pkg/[***].py (name): term 1",
        )
        assert_no_fragment(CONTROL_TERMS, out, err)

    @pytest.mark.parametrize("term", CONTROL_TERMS)
    def test_an_exception_message_with_the_term_is_masked_whole(
        self,
        gate: ModuleType,
        repo: Path,
        scan: object,
        monkeypatch: pytest.MonkeyPatch,
        term: str,
    ) -> None:
        def boom(self: object, root: object) -> None:
            msg = f"broke on {term} now\x1b[31m"
            raise RuntimeError(msg)

        monkeypatch.setattr(gate.Scanner, "scan_tracked_tree", boom)
        code, out, err = scan(repo, "--tree", denylist=CONTROL_DENYLIST)  # type: ignore[operator]
        assert code == 2
        assert err == "no verified scan: unexpected RuntimeError: broke on [***] now?[31m\n"
        assert_no_fragment(CONTROL_TERMS, out, err)

    def test_an_exception_message_cannot_forge_a_line(
        self, gate: ModuleType, repo: Path, scan: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(self: object, root: object) -> None:
            msg = "first\n::error::forged"
            raise RuntimeError(msg)

        monkeypatch.setattr(gate.Scanner, "scan_tracked_tree", boom)
        _, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert err.count("\n") == 1


class TestArtifacts:
    def test_a_hit_in_a_wheel_text_member_exits_one(self, tmp_path: Path, scan: object) -> None:
        wheel = make_wheel(
            tmp_path / "pkg-1.0-py3-none-any.whl",
            {"pkg/__init__.py": "x = 1\n", "pkg/mod.py": f"a = 1\n# {SINGLE_TERM}\n"},
        )
        code, _, err = scan(tmp_path, "--wheel", str(wheel))  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0] == "wheel: pkg-1.0-py3-none-any.whl!pkg/mod.py:2: term 2"

    def test_a_hit_in_an_sdist_member_exits_one(self, tmp_path: Path, scan: object) -> None:
        sdist = make_sdist(
            tmp_path / "pkg-1.0.tar.gz",
            {"pkg-1.0/PKG-INFO": "Name: pkg\n", "pkg-1.0/src/mod.py": f"{SHORT_TERM} = 1\n"},
        )
        code, _, err = scan(tmp_path, "--sdist", str(sdist))  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0] == "sdist: pkg-1.0.tar.gz!pkg-1.0/src/mod.py:1: term 3"

    def test_a_hit_in_a_binary_members_name_exits_one(self, tmp_path: Path, scan: object) -> None:
        wheel = make_wheel(
            tmp_path / "pkg-1.0-py3-none-any.whl",
            {f"pkg/data_{SINGLE_TERM}.bin": b"\x00\x01\x02\x03"},
        )
        code, _, err = scan(tmp_path, "--wheel", str(wheel))  # type: ignore[operator]
        assert code == 1
        assert (
            err.splitlines()[0]
            == "wheel: pkg-1.0-py3-none-any.whl!pkg/data_[***].bin (name): term 2"
        )

    def test_a_binary_members_bytes_are_not_scanned(self, tmp_path: Path, scan: object) -> None:
        wheel = make_wheel(
            tmp_path / "pkg-1.0-py3-none-any.whl",
            {"pkg/data.bin": b"\x00" + SINGLE_TERM.encode() + b"\x00"},
        )
        assert scan(tmp_path, "--wheel", str(wheel))[0] == 0  # type: ignore[operator]

    def test_a_term_in_the_archive_file_name_is_a_hit(self, tmp_path: Path, scan: object) -> None:
        wheel = make_wheel(tmp_path / f"{SINGLE_TERM}-1.0-py3-none-any.whl", {"a.py": "x = 1\n"})
        code, _, err = scan(tmp_path, "--wheel", str(wheel))  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (
            1,
            "wheel: [***]-1.0-py3-none-any.whl (name): term 2",
        )

    def test_a_link_member_of_an_sdist_is_scanned_by_its_target(
        self, tmp_path: Path, scan: object
    ) -> None:
        path = tmp_path / "pkg-1.0.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            info = tarfile.TarInfo("pkg-1.0/link")
            info.type = tarfile.SYMTYPE
            info.linkname = f"../{SINGLE_TERM}/x"
            archive.addfile(info)
        code, _, err = scan(tmp_path, "--sdist", str(path))  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "sdist: pkg-1.0.tar.gz!pkg-1.0/link:1: term 2")

    def test_a_hit_in_the_changelog_exits_one(self, tmp_path: Path, scan: object) -> None:
        changelog = tmp_path / "CHANGELOG.md"
        changelog.write_text(f"# Changelog\n\n- fixed {SINGLE_TERM} support\n", encoding="utf-8")
        code, _, err = scan(tmp_path, "--changelog", str(changelog))  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "changelog: CHANGELOG.md:3: term 2")

    def test_clean_artifacts_exit_zero(self, tmp_path: Path, scan: object) -> None:
        wheel = make_wheel(tmp_path / "pkg-1.0-py3-none-any.whl", {"pkg/a.py": "x = 1\n"})
        sdist = make_sdist(tmp_path / "pkg-1.0.tar.gz", {"pkg-1.0/a.py": "x = 1\n"})
        changelog = tmp_path / "CHANGELOG.md"
        changelog.write_text("# Changelog\n", encoding="utf-8")
        code, out, err = scan(  # type: ignore[operator]
            tmp_path, "--wheel", str(wheel), "--sdist", str(sdist), "--changelog", str(changelog)
        )
        assert (code, err) == (0, "")
        assert "clean (wheel, sdist, changelog)" in out

    def test_several_files_after_one_option_are_all_scanned(
        self, tmp_path: Path, scan: object
    ) -> None:
        clean = make_wheel(tmp_path / "a-1.0-py3-none-any.whl", {"a.py": "x = 1\n"})
        dirty = make_wheel(tmp_path / "b-1.0-py3-none-any.whl", {"b.py": f"{SINGLE_TERM}\n"})
        code, _, err = scan(tmp_path, "--wheel", str(clean), str(dirty))  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "wheel: b-1.0-py3-none-any.whl!b.py:1: term 2")

    @pytest.mark.parametrize("option", ["--wheel", "--sdist", "--changelog"])
    def test_a_missing_file_is_not_a_clean_scan(
        self, tmp_path: Path, scan: object, option: str
    ) -> None:
        code, _, err = scan(tmp_path, option, str(tmp_path / "absent.file"))  # type: ignore[operator]
        assert code == 2
        assert "FileNotFoundError" in err

    def test_a_corrupt_or_wrong_kind_of_archive_is_not_a_clean_scan(
        self, tmp_path: Path, scan: object
    ) -> None:
        broken = tmp_path / "broken-1.0-py3-none-any.whl"
        broken.write_bytes(b"not a zip")
        assert scan(tmp_path, "--wheel", str(broken))[0] == 2  # type: ignore[operator]
        sdist = make_sdist(tmp_path / "pkg-1.0.tar.gz", {"a": "x\n"})
        assert scan(tmp_path, "--wheel", str(sdist))[0] == 2  # type: ignore[operator]
        assert scan(tmp_path, "--sdist", str(broken))[0] == 2  # type: ignore[operator]


class TestWorkPerHit:
    def test_a_label_is_masked_once_however_many_lines_hit(
        self, gate: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        original = gate.Matcher.label

        def counting(self: object, text: str) -> str:
            calls.append(text)
            return original(self, text)

        monkeypatch.setattr(gate.Matcher, "label", counting)
        scanner = gate.Scanner(gate.Matcher([SINGLE_TERM]))
        scanner.scan_text("tree", "a/" + "d" * 3000 + ".txt", f"{SINGLE_TERM}\n" * 5000)
        assert len(scanner.findings) == 5000
        assert len(calls) == 1

    def test_egg_info_trees_in_one_directory_are_all_found(
        self, gate: ModuleType, tmp_path: Path
    ) -> None:
        for index in range(50):
            (tmp_path / f"pkg{index}.egg-info").mkdir()
        scanner = gate.Scanner(gate.Matcher([SINGLE_TERM]))
        assert len(scanner.find_generated(tmp_path)) == 50


class TestDirectoryMembersOfArchives:
    def test_an_empty_directory_member_of_a_wheel_is_checked_by_name(
        self, tmp_path: Path, scan: object
    ) -> None:
        wheel = make_wheel(
            tmp_path / "pkg-1.0-py3-none-any.whl", {"pkg/": "", f"pkg/{SINGLE_TERM}/": ""}
        )
        code, out, err = scan(tmp_path, "--wheel", str(wheel))  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0] == "wheel: pkg-1.0-py3-none-any.whl!pkg/[***]/ (name): term 2"
        assert_no_term(out, err)

    def test_an_empty_directory_member_of_an_sdist_is_checked_by_name(
        self, tmp_path: Path, scan: object
    ) -> None:
        path = tmp_path / "pkg-1.0.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name in ("pkg-1.0", f"pkg-1.0/{SINGLE_TERM}"):
                info = tarfile.TarInfo(name)
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
        code, out, err = scan(tmp_path, "--sdist", str(path))  # type: ignore[operator]
        assert code == 1
        assert err.splitlines()[0] == "sdist: pkg-1.0.tar.gz!pkg-1.0/[***] (name): term 2"
        assert_no_term(out, err)

    def test_clean_directory_members_pass(self, tmp_path: Path, scan: object) -> None:
        wheel = make_wheel(tmp_path / "pkg-1.0-py3-none-any.whl", {"pkg/": "", "pkg/sub/": ""})
        assert scan(tmp_path, "--wheel", str(wheel))[0] == 0  # type: ignore[operator]


class TestTermsThatStartOrEndWithASeparator:
    @pytest.mark.parametrize(
        "term", ["_zorblax", "zorblax_", "-zorblax-", "\tzorblax", "__zorblax__"]
    )
    def test_the_ends_of_a_term_are_ignored_and_it_is_found_where_it_stands(
        self, repo: Path, scan: object, term: str
    ) -> None:
        write_tracked(repo, "a.txt", "see x_zorblax here\n")
        write_tracked(repo, "b.txt", "zorblax\n")
        code, _, err = scan(repo, "--tree", denylist=term)  # type: ignore[operator]
        assert (code, err.splitlines()[:2]) == (
            1,
            ["tree: a.txt:1: term 1", "tree: b.txt:1: term 1"],
        )

    @pytest.mark.parametrize("term", ["--", "_", "- _ -", "\t-\t"])
    def test_a_term_that_is_only_separators_is_refused_by_position(
        self, repo: Path, scan: object, term: str
    ) -> None:
        code, out, err = scan(repo, "--tree", denylist=f"fine\n{term}")  # type: ignore[operator]
        assert (code, out) == (2, "")
        assert err == "no verified scan: term 2 holds nothing but separators\n"


class TestDiscoveryAndReadFailures:
    def test_a_repository_that_lists_no_tracked_file_is_not_a_clean_scan(
        self, tmp_path: Path, scan: object
    ) -> None:
        empty = init_repo(tmp_path / "empty")
        code, _, err = scan(empty, "--tree")  # type: ignore[operator]
        assert code == 2
        assert err == "no verified scan: git lists no tracked file\n"

    def test_a_corrupt_wheel_member_is_not_a_clean_scan(self, tmp_path: Path, scan: object) -> None:
        import zipfile

        text = "".join(f"line {i} some words here\n" for i in range(4000))
        path = tmp_path / "bad-1.0-py3-none-any.whl"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("a/b.txt", text)
        raw = bytearray(path.read_bytes())
        for index in range(60, 120):
            raw[index] ^= 0xFF
        path.write_bytes(bytes(raw))
        code, _, err = scan(tmp_path, "--wheel", str(path))  # type: ignore[operator]
        assert code == 2
        assert "could not read bad-1.0-py3-none-any.whl: zlib.error" in err

    def test_a_changelog_that_is_a_link_is_read_through_the_link(
        self, tmp_path: Path, scan: object
    ) -> None:
        (tmp_path / "real.md").write_text(f"# Changelog\n\n- {SINGLE_TERM}\n", encoding="utf-8")
        (tmp_path / "CHANGELOG.md").symlink_to("real.md")
        code, _, err = scan(tmp_path, "--changelog", str(tmp_path / "CHANGELOG.md"))  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "changelog: CHANGELOG.md:3: term 2")

    def test_a_dangling_changelog_link_is_checked_as_a_link(
        self, tmp_path: Path, scan: object
    ) -> None:
        (tmp_path / "CHANGELOG.md").symlink_to("missing.md")
        assert scan(tmp_path, "--changelog", str(tmp_path / "CHANGELOG.md"))[0] == 0  # type: ignore[operator]
        (tmp_path / "CHANGELOG.md").unlink()
        (tmp_path / "CHANGELOG.md").symlink_to(f"gone/{SINGLE_TERM}.md")
        code, _, err = scan(tmp_path, "--changelog", str(tmp_path / "CHANGELOG.md"))  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "changelog: CHANGELOG.md:1: term 2")

    def test_a_directory_named_as_the_changelog_is_not_a_clean_scan(
        self, tmp_path: Path, scan: object
    ) -> None:
        (tmp_path / "CHANGELOG.md").mkdir()
        code, _, err = scan(tmp_path, "--changelog", str(tmp_path / "CHANGELOG.md"))  # type: ignore[operator]
        assert code == 2
        assert "CHANGELOG.md: not a regular file or a link" in err

    def test_a_plain_tracked_path_that_became_a_directory_is_not_a_clean_scan(
        self, repo: Path, scan: object
    ) -> None:
        write_tracked(repo, "data.txt", "clean\n")
        (repo / "data.txt").unlink()
        (repo / "data.txt").mkdir()
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert code == 2
        assert "data.txt: not a regular file or a link" in err

    def test_a_stat_failure_on_a_generated_tree_is_recorded(
        self, gate: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        real_stat, real_lstat = os.stat, os.lstat

        def failing(real: object) -> object:
            def call(path: object, *args: object, **kwargs: object) -> os.stat_result:
                if str(path).endswith("dist"):
                    raise PermissionError(13, "denied")
                return real(path, *args, **kwargs)  # type: ignore[operator]

            return call

        monkeypatch.setattr(gate.os, "stat", failing(real_stat))
        monkeypatch.setattr(gate.os, "lstat", failing(real_lstat))
        scanner = gate.Scanner(gate.Matcher(["frumbleton"]))
        scanner.scan_generated(tmp_path)
        assert scanner.errors == ["could not look for a generated tree: PermissionError"]

    def test_a_file_named_like_an_egg_info_tree_is_scanned_too(
        self, gate: ModuleType, tmp_path: Path
    ) -> None:
        (tmp_path / "pkg.egg-info").write_text(f"{SINGLE_TERM}\n", encoding="utf-8")
        scanner = gate.Scanner(gate.Matcher(["frumbleton"]))
        scanner.scan_generated(tmp_path)
        assert [finding.render() for finding in scanner.findings] == [
            "generated: pkg.egg-info:1: term 1"
        ]


class TestSubmodules:
    """A tracked submodule is a gitlink: its path name is scanned, its directory is not read."""

    @staticmethod
    def _gitlink(repo: Path, name: str) -> None:
        git(repo, "update-index", "--add", "--cacheinfo", f"160000,{'a' * 40},{name}")

    def test_an_uninitialized_submodule_directory_passes(self, repo: Path, scan: object) -> None:
        self._gitlink(repo, "vendor")
        (repo / "vendor").mkdir()
        code, out, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err) == (0, "")
        assert "clean (tree)" in out

    def test_a_submodule_that_is_not_checked_out_at_all_passes(
        self, repo: Path, scan: object
    ) -> None:
        self._gitlink(repo, "vendor")
        assert scan(repo, "--tree")[0] == 0  # type: ignore[operator]

    def test_an_initialized_submodule_passes_and_its_files_are_not_read(
        self, repo: Path, scan: object, tmp_path: Path
    ) -> None:
        inner = init_repo(tmp_path / "inner")
        write_tracked(inner, "leak.txt", f"{SINGLE_TERM}\n")
        commit(inner, "chore: start")
        git(
            repo,
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            "--quiet",
            inner.as_uri(),
            "ext",
        )
        assert (repo / "ext" / "leak.txt").exists()
        code, out, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err) == (0, "")
        assert "clean (tree)" in out

    def test_a_submodule_whose_path_holds_a_term_is_found_by_name(
        self, repo: Path, scan: object
    ) -> None:
        self._gitlink(repo, f"vendor/{SINGLE_TERM}")
        (repo / "vendor" / SINGLE_TERM).mkdir(parents=True)
        code, out, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, err.splitlines()[0]) == (1, "tree: vendor/[***] (name): term 2")
        assert_no_term(out, err)


class TestExitCodesAndMessages:
    @pytest.mark.parametrize("denylist", [None, "", "\n", "  \r\n  "])
    def test_a_missing_or_empty_variable_exits_two_before_any_scan(
        self, repo: Path, scan: object, denylist: str | None
    ) -> None:
        write_tracked(repo, "notes.txt", f"{SINGLE_TERM}\n")
        code, out, err = scan(repo, "--tree", denylist=denylist)  # type: ignore[operator]
        assert (code, out) == (2, "")
        assert err == f"no verified scan: {ENV_NAME} is missing or empty\n"

    @pytest.mark.parametrize(
        "arguments",
        [[], ["--run"], ["--tree", "--", "true"], ["--run", "--tree", "--", "true"]],
    )
    def test_a_wrong_combination_of_options_exits_two(
        self, repo: Path, scan: object, arguments: list[str]
    ) -> None:
        assert scan(repo, *arguments)[0] == 2  # type: ignore[operator]

    def test_an_unknown_option_exits_two_without_echoing_it(
        self, repo: Path, scan: object, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as raised:
            scan(repo, f"--{SINGLE_TERM}")  # type: ignore[operator]
        assert raised.value.code == 2
        captured = capsys.readouterr()
        assert_no_term(captured.out, captured.err)
        assert "invalid arguments" in captured.err

    def test_an_always_false_matcher_exits_two_not_zero(
        self, gate: ModuleType, repo: Path, scan: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        write_tracked(repo, "notes.txt", f"{SINGLE_TERM}\n")
        monkeypatch.setattr(gate.Matcher, "search", lambda *_: False)
        code, out, err = scan(repo, "--tree")  # type: ignore[operator]
        assert (code, out) == (2, "")
        assert "positive control" in err

    def test_an_unexpected_exception_exits_two_and_its_text_is_sanitized(
        self, gate: ModuleType, repo: Path, scan: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(self: object, root: object) -> None:
            msg = f"broke while reading {SINGLE_TERM}_file and {SHORT_TERM}"
            raise RuntimeError(msg)

        monkeypatch.setattr(gate.Scanner, "scan_tracked_tree", boom)
        code, _, err = scan(repo, "--tree")  # type: ignore[operator]
        assert code == 2
        assert err == (
            "no verified scan: unexpected RuntimeError: broke while reading [***]_file and [***]\n"
        )

    def test_a_hit_wins_over_an_unreadable_file(
        self, repo: Path, scan: object, tmp_path: Path
    ) -> None:
        write_tracked(repo, "notes.txt", f"{SINGLE_TERM}\n")
        code, _, err = scan(repo, "--tree", "--changelog", str(tmp_path / "absent.md"))  # type: ignore[operator]
        assert code == 1
        assert "FileNotFoundError" in err

    def test_every_record_has_the_opaque_shape(self, repo: Path, scan: object) -> None:
        write_tracked(repo, f"{SHORT_TERM}/a.txt", f"x {SINGLE_TERM}\n")
        commit(repo, f"feat: {SINGLE_TERM} support")
        _, _, err = scan(repo, "--tree", "--history")  # type: ignore[operator]
        records = [line for line in err.splitlines() if not line.startswith("FAIL: ")]
        assert len(records) == 3
        assert all(RECORD.match(line) for line in records)


class TestAsSubprocess:
    def test_the_script_exits_zero_one_and_two(self, repo: Path) -> None:
        assert run_gate(["--tree"], repo).returncode == 0
        assert run_gate(["--tree"], repo, denylist=None).returncode == 2
        write_tracked(repo, "notes.txt", f"{SINGLE_TERM}\n")
        hit = run_gate(["--tree"], repo)
        assert hit.returncode == 1
        assert_no_term(hit.stdout, hit.stderr)

    def test_a_term_that_is_not_text_exits_two(self, repo: Path) -> None:
        # A byte that is not UTF-8 reaches the script as a lone surrogate.
        completed = run_gate(["--tree"], repo, denylist=f"{SINGLE_TERM}\nbad\udcffterm")
        assert completed.returncode == 2
        assert "term 2 cannot be written" in completed.stderr
        assert_no_term(completed.stdout, completed.stderr)

    def test_help_needs_no_variable(self, repo: Path) -> None:
        completed = run_gate(["--help"], repo, denylist=None)
        assert completed.returncode == 0
        assert "--tree" in completed.stdout
