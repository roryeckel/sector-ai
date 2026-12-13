"""The inspect_source tool: read-only, confined to the package, and opt-out."""

import asyncio
import json
import os
import time
import tokenize
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from sector_ai import capabilities, source
from sector_ai.agent import run_agent
from sector_ai.capabilities import builtin_tools
from sector_ai.coding import html_cmd
from sector_ai.prompts import agent_system_prompt
from sector_ai.tools import NONE, AgentTool, result_content
from tests.test_agent import ToolModel, tool_call

LIMIT = 16000
SECRET = "hunter2-do-not-leak"


@pytest.fixture(autouse=True)
def _default_environment(monkeypatch):
    # These tests assert defaults; a developer's exported settings must not decide them.
    for name in ("SECTOR_AI_DISABLED_TOOLS", "SECTOR_AI_AGENT_TOOLS_ENABLED", "SECTOR_AI_TOOL_RESULT_MAX_CHARS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def tree(tmp_path):
    """A package directory that also holds everything the tool must never show."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text(f"TOKEN = '{SECRET}'\n", encoding="utf-8")
    (tmp_path / ".env").write_text(f"TELEGRAM_BOT_TOKEN={SECRET}\n", encoding="utf-8")
    root = tmp_path / "sector_ai"
    (root / "storage").mkdir(parents=True)
    (root / "__init__.py").write_text('"""Package."""\n', encoding="utf-8")
    (root / "agent.py").write_text(
        "import os\n\n\ndef run_agent():\n    return 'Hello'\n\n\ndef other():\n    return run_agent()\n",
        encoding="utf-8",
    )
    (root / "storage" / "store.py").write_text("class Store:\n    pass\n", encoding="utf-8")
    (root / "storage" / "script.py.mako").write_text("revision = ${up_revision}\n", encoding="utf-8")
    # Runtime data and secrets that ended up next to the code.
    for name in (
        ".env",
        ".env.local",
        ".secret.py",
        "config.json",
        "mcp.json",
        "sector-ai.db",
        "sector-ai.db-wal",
        "bot.log",
        "credentials.txt",
        "id_rsa",
        "key.pem",
        "notes.md",
    ):
        (root / name).write_text(SECRET, encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config.py").write_text(SECRET, encoding="utf-8")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "agent.py").write_text(SECRET, encoding="utf-8")
    return root.resolve()


def run(tree, **arguments):
    return source.inspect_source(tree, arguments, limit=LIMIT)


def link(target, name, *, directory=False):
    try:
        os.symlink(target, name, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")


def test_list_shows_only_source_files(tree):
    result = run(tree, action="list")

    assert result == {
        "status": "success",
        "root": "sector_ai",
        "files": [
            {"path": "sector_ai/__init__.py", "lines": 1},
            {"path": "sector_ai/agent.py", "lines": 9},
            {"path": "sector_ai/storage/script.py.mako", "lines": 1},
            {"path": "sector_ai/storage/store.py", "lines": 2},
        ],
        "total_files": 4,
    }
    assert SECRET not in json.dumps(result)


def test_list_can_be_scoped_to_a_directory_or_file(tree):
    assert [entry["path"] for entry in run(tree, action="list", path="sector_ai/storage")["files"]] == [
        "sector_ai/storage/script.py.mako",
        "sector_ai/storage/store.py",
    ]
    assert run(tree, action="list", path="agent.py")["files"] == [{"path": "sector_ai/agent.py", "lines": 9}]


def test_a_long_listing_is_paged(tree):
    first = source.inspect_source(tree, {"action": "list"}, limit=230)
    assert [entry["path"] for entry in first["files"]] == ["sector_ai/__init__.py", "sector_ai/agent.py"]
    assert (first["start"], first["next_start"], first["total_files"], first["truncated"]) == (1, 3, 4, True)

    rest = source.inspect_source(tree, {"action": "list", "start": first["next_start"]}, limit=LIMIT)
    # The files directly in the package are reachable too, not only subdirectories.
    assert [entry["path"] for entry in rest["files"]] == [
        "sector_ai/storage/script.py.mako",
        "sector_ai/storage/store.py",
    ]
    assert rest["start"] == 3 and "next_start" not in rest and "truncated" not in rest
    assert run(tree, action="list", start=5)["error"] == "There are only 4 files here."
    assert "start must be" in run(tree, action="list", start=0)["error"]


def test_read_returns_numbered_lines_and_pages(tree):
    result = run(tree, action="read", path="sector_ai/agent.py", start=4, max_lines=2)

    assert result == {
        "status": "success",
        "path": "sector_ai/agent.py",
        "start": 4,
        "end": 5,
        "total_lines": 9,
        "content": "4: def run_agent():\n5:     return 'Hello'",
        "next_start": 6,
    }
    rest = run(tree, action="read", path="agent.py", start=6)
    assert rest["end"] == 9
    assert "next_start" not in rest


@pytest.mark.parametrize("path", ["src/sector_ai/agent.py", "sector_ai\\agent.py", "./agent.py", " agent.py "])
def test_read_accepts_the_spellings_a_model_meets(tree, path):
    assert run(tree, action="read", path=path)["path"] == "sector_ai/agent.py"


def test_search_is_literal_case_insensitive_and_scoped(tree):
    result = run(tree, action="search", query="RUN_AGENT(")

    assert result["matches"] == [
        {"path": "sector_ai/agent.py", "line": 4, "text": "def run_agent():"},
        {"path": "sector_ai/agent.py", "line": 9, "text": "return run_agent()"},
    ]
    # A regular expression is not interpreted.
    assert run(tree, action="search", query="run_.*")["matches"] == []
    assert run(tree, action="search", query="class", path="storage")["matches"][0]["path"] == (
        "sector_ai/storage/store.py"
    )
    assert run(tree, action="search", query=SECRET)["matches"] == []


@pytest.mark.parametrize(
    "path",
    [
        "..",
        "../.env",
        "../outside/secret.py",
        "sector_ai/../../outside/secret.py",
        "storage/../../outside/secret.py",
        "/etc/passwd",
        "\\\\server\\share\\x.py",
        "C:\\Windows\\win.ini",
        "C:agent.py",
        "agent.py::$DATA",
        "agent.py\x00.txt",
        "~/secret.py",
    ],
)
@pytest.mark.parametrize("action", ["read", "list", "search"])
def test_paths_outside_the_package_are_refused(tree, path, action):
    result = run(tree, action=action, path=path, query="TOKEN")

    assert result["status"] == "error"
    assert SECRET not in json.dumps(result)


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".secret.py",
        ".git/config.py",
        "__pycache__/agent.py",
        "config.json",
        "mcp.json",
        "sector-ai.db",
        "sector-ai.db-wal",
        "bot.log",
        "credentials.txt",
        "id_rsa",
        "key.pem",
        "notes.md",
        "agent.py.",
        "storage /store.py",
        "AGENT.PYC",
    ],
)
def test_secrets_and_runtime_data_inside_the_package_are_refused(tree, path):
    for action in ("read", "list", "search"):
        result = run(tree, action=action, path=path, query="hunter")
        assert result["status"] == "error", (action, result)
        assert SECRET not in json.dumps(result)


def test_a_missing_non_source_file_answers_like_an_existing_one(tree):
    # Otherwise the tool could probe for a database or key file by name.
    assert run(tree, action="read", path="sector-ai.db") == run(tree, action="read", path="absent.db")
    assert run(tree, action="read", path="absent.py")["error"] == source.NOT_FOUND


def test_symlinks_are_never_followed(tree):
    link(tree.parent / "outside" / "secret.py", tree / "leak.py")
    link(tree.parent / "outside", tree / "linked", directory=True)
    link(tree / "agent.py", tree / "alias.py")

    listing = json.dumps(run(tree, action="list"))
    assert "leak.py" not in listing and "linked" not in listing and "alias.py" not in listing
    assert run(tree, action="search", query="TOKEN")["matches"] == []
    for path in ("leak.py", "linked/secret.py", "linked", "alias.py"):
        for action in ("read", "list", "search"):
            result = run(tree, action=action, path=path, query="TOKEN")
            assert result["status"] == "error", (path, action)
            assert SECRET not in json.dumps(result)


def test_a_junction_or_other_redirection_is_refused_without_following_it(tree, monkeypatch):
    # What Windows reports for a junction: not a symbolic link, but a reparse point.
    (tree / "mounted").mkdir()
    (tree / "mounted" / "inside.py").write_text("x = 1\n", encoding="utf-8")
    real_lstat, real_resolve = source.Path.lstat, source.Path.resolve

    def lstat(self):
        info = real_lstat(self)
        if self.name == "mounted":
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x10 | source.REPARSE_POINT)
        return info

    def resolve(self, strict=False):
        # Following it is what could reach another disk or a network share.
        assert "mounted" not in self.parts, "the redirection was followed"
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(source.Path, "lstat", lstat)
    monkeypatch.setattr(source.Path, "resolve", resolve)

    listing = run(tree, action="list")
    assert "mounted" not in json.dumps(listing) and listing["total_files"] == 4
    assert run(tree, action="search", query="x = 1")["matches"] == []
    for action in ("read", "list", "search"):
        for path in ("mounted", "mounted/inside.py"):
            assert run(tree, action=action, path=path, query="x")["status"] == "error", (action, path)


def test_other_spellings_of_a_name_are_not_resolved(tree, monkeypatch):
    # A case-insensitive or short-name match resolves to a different path.
    real = source.Path.resolve

    def resolve(self, strict=False):
        resolved = real(self, strict=strict)
        return resolved.with_name("agent.py") if self.name == "AGENT~1.PY" else resolved

    monkeypatch.setattr(source.Path, "resolve", resolve)
    (tree / "AGENT~1.PY").write_text("x = 1\n", encoding="utf-8")

    assert run(tree, action="read", path="AGENT~1.PY")["status"] == "error"
    assert "AGENT~1" not in json.dumps(run(tree, action="list"))


def test_letter_case_is_exact_even_where_the_file_system_ignores_it(tree):
    if not (tree / "AGENT.PY").exists():
        # A case-sensitive file system: the other spelling is simply absent.
        assert run(tree, action="read", path="AGENT.PY")["error"] == source.NOT_FOUND
        return
    for path in ("AGENT.PY", "Agent.py", "STORAGE/store.py", "__PYCACHE__/agent.py", "__PYCACHE__"):
        for action in ("read", "list", "search"):
            result = run(tree, action=action, path=path, query="hunter")
            assert result["status"] == "error", (path, action, result)
            assert SECRET not in json.dumps(result)


@pytest.mark.parametrize(
    "name",
    [
        "NUL",
        "nul.py",
        "CON.py",
        "com1.py",
        "LPT9.py",
        "aux",
        "storage/PRN.py",
        "COM\u00b9.py",
        "LPT\u00b2.py",
        "NUL .py",
    ]
    + ["CON  .py"],
)
def test_windows_device_names_are_refused_before_touching_the_file_system(tree, name, monkeypatch):
    def touched(*args, **kwargs):
        raise AssertionError("the file system was consulted")

    real = source._plain
    if "/" not in name:
        # Only the root itself may be looked at.
        monkeypatch.setattr(source, "_plain", lambda entry: real(entry) if entry == tree else touched())
        monkeypatch.setattr(source.os, "open", touched)

    assert run(tree, action="read", path=name) == {"status": "error", "error": source.OUT_OF_SCOPE}


def test_names_that_cannot_be_written_into_a_result_are_invisible():
    # What a non-UTF-8 file name on Linux decodes to, and control characters.
    assert not source._visible_name("bad\udcff.py", directory=False)
    assert not source._visible_name("bad\udcff", directory=True)
    assert not source._visible_name("tab\t.py", directory=False)
    assert source._visible_name("caf\u00e9.py", directory=False)


def test_a_link_put_in_place_after_the_check_is_not_followed(tree):
    # The opened file is judged, not the name that was checked a moment before.
    if not getattr(os, "O_NOFOLLOW", 0):
        pytest.skip("this platform cannot refuse a link at open time")
    link(tree.parent / "outside" / "secret.py", tree / "late.py")

    assert source._read_lines(tree / "late.py") is None
    assert source._read_lines(tree / "storage") is None
    assert source._read_lines(tree / "agent.py")[0] == "import os"


def test_a_root_that_became_a_link_is_not_read_through(tree):
    moved = tree.parent / "moved"
    tree.rename(moved)
    link(tree.parent / "outside", tree, directory=True)

    for action in ("list", "search", "read"):
        result = run(tree, action=action, path="secret.py", query="TOKEN")
        assert result == {"status": "error", "error": source.UNAVAILABLE}


def test_only_real_line_breaks_number_lines(tree):
    (tree / "breaks.py").write_bytes(b"a = 1\r\nb = '\x0c\xe2\x80\xa8'\rc = 3\n\xff = 4")

    result = run(tree, action="read", path="breaks.py")

    assert result["total_lines"] == 4
    assert result["content"].split("\n")[2:] == ["3: c = 3", "4: \ufffd = 4"]
    (tree / "empty.py").write_bytes(b"")
    assert run(tree, action="read", path="empty.py")["total_lines"] == 0
    assert run(tree, action="read", path="empty.py")["content"] == ""


@pytest.mark.parametrize(
    "arguments,fragment",
    [
        ({"action": "delete", "path": "agent.py"}, "action must be"),
        ({"action": "write", "path": "agent.py", "content": "x"}, "action must be"),
        ({}, "action must be"),
        ({"action": "read"}, "read needs the path"),
        ({"action": "read", "path": "storage"}, "directory"),
        ({"action": "read", "path": "agent.py", "start": 0}, "start"),
        ({"action": "read", "path": "agent.py", "start": True}, "start"),
        ({"action": "read", "path": "agent.py", "start": 99}, "only 9 lines"),
        ({"action": "read", "path": "agent.py", "max_lines": 401}, "max_lines"),
        ({"action": "read", "path": "a" * 301}, "at most 300"),
        ({"action": "read", "path": "a" * 288 + ".py"}, "at most 300"),
        ({"action": "read", "path": 7}, "read needs the path"),
        ({"action": "list", "path": 7}, "at most 300"),
        ({"action": "search"}, "query must be"),
        ({"action": "search", "query": "  "}, "query must be"),
        ({"action": "search", "query": "x" * 201}, "query must be"),
        ({"action": "list", "path": "agent.py/extra.py"}, "No such"),
        ({"action": "list", "path": "missing/agent.py"}, "No such"),
    ],
)
def test_invalid_requests_are_errors_not_exceptions(tree, arguments, fragment):
    result = source.inspect_source(tree, arguments, limit=LIMIT)

    assert result["status"] == "error"
    assert fragment in result["error"]


def test_the_tree_is_left_untouched(tree):
    def snapshot():
        return sorted(
            (str(path.relative_to(tree.parent)), path.stat().st_mtime_ns, path.stat().st_size)
            for path in tree.parent.rglob("*")
        )

    before = snapshot()
    run(tree, action="list")
    run(tree, action="search", query="run")
    run(tree, action="read", path="agent.py")

    assert snapshot() == before


def test_the_module_has_no_write_execute_or_network_path():
    # A tripwire for a later edit, next to the behavioural checks around it:
    # the identifiers the module uses, without comments or strings.
    with tokenize.open(source.__file__) as handle:
        names = [token.string for token in tokenize.generate_tokens(handle.readline) if token.type == tokenize.NAME]

    forbidden = {
        "subprocess", "socket", "httpx", "httpx2", "urllib", "requests", "shutil", "importlib", "__import__",
        "write", "write_text", "write_bytes", "unlink", "remove", "rename", "mkdir", "rmdir", "chmod", "truncate",
        "touch", "O_WRONLY", "O_RDWR", "O_CREAT", "O_APPEND", "O_TRUNC", "system", "popen", "exec", "eval",
        "compile", "read_text", "read_bytes", "fdopen",
    }  # fmt: skip
    assert not forbidden & set(names)
    # The one way a file is opened, and it is read-only.
    assert names.count("open") == 1
    assert "O_RDONLY" in names


def test_files_are_only_ever_opened_for_reading(tree, monkeypatch):
    real = os.open
    modes = []

    def opened(path, flags, *args, **kwargs):
        modes.append(flags)
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(source.os, "open", opened)
    run(tree, action="list")
    run(tree, action="search", query="run")
    run(tree, action="read", path="agent.py")

    writing = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    assert modes and not any(flags & writing for flags in modes)


def test_read_fits_the_result_limit_and_says_where_to_continue(tree):
    (tree / "big.py").write_text("".join(f'value_{n} = "{"x" * 60}"\n' for n in range(400)), encoding="utf-8")

    result = source.inspect_source(tree, {"action": "read", "path": "big.py", "max_lines": 400}, limit=2000)

    assert len(json.dumps(result, ensure_ascii=False)) <= 2000
    assert result["start"] == 1
    assert result["next_start"] == result["end"] + 1 < 400
    assert result["content"].count("\n") == result["end"] - 1
    following = source.inspect_source(
        tree, {"action": "read", "path": "big.py", "start": result["next_start"]}, limit=2000
    )
    assert following["content"].startswith(f"{result['next_start']}: value_{result['end']} ")


def test_long_lines_are_cut_so_the_file_stays_readable(tree):
    (tree / "wide.py").write_text('x = "' + "\\" * 5000 + '"\nshort = 1\n', encoding="utf-8")

    result = source.inspect_source(tree, {"action": "read", "path": "wide.py"}, limit=1024 - source.RESULT_MARGIN)

    assert len(json.dumps(result, ensure_ascii=False)) <= 1024
    assert "…[line cut]" in result["content"]
    assert result["end"] >= 1


def test_a_limit_too_small_for_one_line_is_an_error(tree):
    result = source.inspect_source(tree, {"action": "read", "path": "agent.py"}, limit=50)

    assert result == {"status": "error", "error": source.TOO_SMALL}
    assert source.inspect_source(tree, {"action": "list"}, limit=10)["status"] == "error"
    assert source.inspect_source(tree, {"action": "search", "query": "run"}, limit=10)["status"] == "error"


def test_list_and_search_truncate_inside_the_limit(tree):
    for number in range(120):
        (tree / f"module_{number:03}.py").write_text("needle = 1\n" * 3, encoding="utf-8")

    listing = source.inspect_source(tree, {"action": "list"}, limit=1500)
    assert len(json.dumps(listing, ensure_ascii=False)) <= 1500
    assert listing["truncated"] is True
    assert listing["total_files"] == 124
    assert 0 < len(listing["files"]) < 124
    assert listing["next_start"] == len(listing["files"]) + 1

    found = run(tree, action="search", query="needle")
    assert len(found["matches"]) == source.MAX_SEARCH_MATCHES
    assert found["truncated"] is True
    small = source.inspect_source(tree, {"action": "search", "query": "needle"}, limit=600)
    assert len(json.dumps(small, ensure_ascii=False)) <= 600
    assert small["truncated"] is True

    long_line = "needle " + "y" * 1000
    (tree / "storage" / "long.py").write_text(long_line + "\n", encoding="utf-8")
    match = run(tree, action="search", query="needle", path="storage/long.py")["matches"][0]
    assert match["text"] == long_line[: source.MAX_MATCH_CHARS] + "…"


def test_oversized_and_unreadable_files_are_skipped(tree, monkeypatch):
    monkeypatch.setattr(source, "MAX_FILE_BYTES", 20)

    skipped = run(tree, action="list")
    assert [entry["path"] for entry in skipped["files"]] == ["sector_ai/__init__.py"]
    # The files left out are not hidden behind a total.
    assert skipped["note"] == source.SCAN_CUT and "total_files" not in skipped
    assert run(tree, action="read", path="agent.py")["error"] == "That file is too large or cannot be read."

    monkeypatch.setattr(source, "MAX_FILE_BYTES", 2_000_000)

    def refuse(*args, **kwargs):
        raise PermissionError("denied")

    with monkeypatch.context() as patch:
        patch.setattr(source.os, "open", refuse)
        # Nothing could be read: that is not evidence that nothing is there.
        assert run(tree, action="list") == {
            "status": "success",
            "root": "sector_ai",
            "files": [],
            "truncated": True,
            "note": source.SCAN_CUT,
        }
        found = run(tree, action="search", query="run")
        assert found["matches"] == [] and found["truncated"] is True and found["note"] == source.SCAN_CUT
        assert run(tree, action="list", path="agent.py")["note"] == source.SCAN_CUT
    with monkeypatch.context() as patch:
        patch.setattr(source.os, "read", refuse)
        unread = run(tree, action="list")
        assert unread["files"] == [] and unread["note"] == source.SCAN_CUT and "total_files" not in unread
    # A file that grew after its size was checked is read only up to that size.
    monkeypatch.setattr(source.os, "fstat", lambda descriptor: SimpleNamespace(st_mode=0o100644, st_size=6))
    assert run(tree, action="read", path="agent.py")["content"] == "1: import"


def test_walk_limits_bound_the_work(tree, monkeypatch):
    deep = tree / "a" / "b"
    deep.mkdir(parents=True)
    (deep / "deep.py").write_text("x = 1\n", encoding="utf-8")
    complete = run(tree, action="list")
    assert "truncated" not in complete and "sector_ai/a/b/deep.py" in json.dumps(complete)

    with monkeypatch.context() as patch:
        patch.setattr(source, "MAX_DEPTH", 2)
        shallow = run(tree, action="list")
        assert "sector_ai/a/b/deep.py" not in json.dumps(shallow)
        assert shallow["truncated"] is True and shallow["note"] == source.SCAN_CUT
    with monkeypatch.context() as patch:
        patch.setattr(source, "MAX_FILES", 2)
        few = run(tree, action="list")
        assert len(few["files"]) == 2 and few["note"] == source.SCAN_CUT
    with monkeypatch.context() as patch:
        # Entries count whether or not they are source, so junk cannot stall a scan.
        patch.setattr(source, "MAX_ENTRIES", 3)
        cut = run(tree, action="search", query="zzz-absent")
        assert cut == {
            "status": "success",
            "query": "zzz-absent",
            "matches": [],
            "truncated": True,
            "note": source.SCAN_CUT,
        }
    with monkeypatch.context() as patch:
        patch.setattr(source, "MAX_SCAN_BYTES", 40)
        capped = run(tree, action="list")
        # agent.py would pass the total, so it is left out and the result says so.
        assert "sector_ai/agent.py" not in json.dumps(capped) and "sector_ai/__init__.py" in json.dumps(capped)
        assert capped["note"] == source.SCAN_CUT
        # One named file is not subject to the scan total.
        assert run(tree, action="read", path="agent.py")["total_lines"] == 9


def test_scan_limits_stop_the_work_itself(tree, monkeypatch):
    for name in ("b", "c", "d"):
        (tree / name).mkdir()
        (tree / name / "module.py").write_text("needle = 1\n", encoding="utf-8")
    scanned, opened, read = [], [], []
    real_scandir, real_open, real_read = os.scandir, os.open, os.read
    monkeypatch.setattr(source.os, "scandir", lambda path: scanned.append(path) or real_scandir(path))
    monkeypatch.setattr(source.os, "open", lambda path, flags: opened.append(path) or real_open(path, flags))

    def counted(descriptor, size):
        chunk = real_read(descriptor, size)
        read.append(len(chunk))
        return chunk

    monkeypatch.setattr(source.os, "read", counted)

    def reset():
        scanned.clear()
        opened.clear()
        read.clear()

    with monkeypatch.context() as patch:
        # The budget is spent in the first directory: no other directory is opened,
        # and the entries that were admitted are still searched.
        patch.setattr(source, "MAX_ENTRIES", 3)
        result = run(tree, action="search", query="needle")
        assert result["note"] == source.SCAN_CUT
        assert scanned == [tree]
    reset()
    with monkeypatch.context() as patch:
        # A directory larger than what is left keeps the names that fitted, and
        # no entry beyond the allowance is even fetched.
        patch.setattr(source, "MAX_ENTRIES", 2)
        (tree / "storage" / "third.py").write_text("x = 1\n", encoding="utf-8")
        fetched = []

        class Counting:
            def __init__(self, path):
                self.inner = real_scandir(path)

            def __enter__(self):
                self.inner.__enter__()
                return self

            def __exit__(self, *details):
                return self.inner.__exit__(*details)

            def __iter__(self):
                return self

            def __next__(self):
                entry = next(self.inner)
                fetched.append(entry.name)
                return entry

        patch.setattr(source.os, "scandir", Counting)
        result = run(tree, action="list", path="storage")
        assert len(result["files"]) == 2 and result["note"] == source.SCAN_CUT
        assert len(fetched) == 2
        (tree / "storage" / "third.py").unlink()
    reset()
    with monkeypatch.context() as patch:
        # At exactly the allowance the rest is unknown, so it is not called complete.
        patch.setattr(source, "MAX_ENTRIES", 2)
        assert run(tree, action="list", path="storage")["note"] == source.SCAN_CUT
        patch.setattr(source, "MAX_ENTRIES", 3)
        assert "note" not in run(tree, action="list", path="storage")
    reset()
    with monkeypatch.context() as patch:
        # A directory right after the last allowed file is not opened either.
        patch.setattr(source, "MAX_FILES", 1)
        only = tree / "only"
        (only / "sub").mkdir(parents=True)
        (only / "a.py").write_text("x = 1\n", encoding="utf-8")
        (only / "sub" / "b.py").write_text("x = 1\n", encoding="utf-8")
        reset()
        result = run(tree, action="list", path="only")
        assert result["files"] == [{"path": "sector_ai/only/a.py", "lines": 1}]
        assert result["note"] == source.SCAN_CUT and scanned == [only]
        (only / "sub" / "b.py").unlink()
        (only / "sub").rmdir()
        (only / "a.py").unlink()
        only.rmdir()
    reset()
    with monkeypatch.context() as patch:
        # After the last allowed file nothing else is opened, directories included.
        patch.setattr(source, "MAX_FILES", 1)
        result = run(tree, action="list")
        assert len(result["files"]) == 1 and result["note"] == source.SCAN_CUT
        assert len(opened) == 1 and scanned == [tree]
        assert run(tree, action="list", start=2) == {"status": "error", "error": source.SCAN_CUT}
        # Nothing after the last allowed file is examined at all.
        examined = []
        real_plain = source._plain
        patch.setattr(source, "_plain", lambda entry, scan=None: examined.append(entry.name) or real_plain(entry, scan))
        run(tree, action="list")
        assert examined == ["sector_ai", "__init__.py"]
    reset()
    sizes = [(tree / name).stat().st_size for name in ("__init__.py", "agent.py")]
    with monkeypatch.context() as patch:
        # Exactly the total: both files are read, not one byte more, and nothing after them.
        patch.setattr(source, "MAX_SCAN_BYTES", sum(sizes))
        result = run(tree, action="list")
        assert [entry["path"] for entry in result["files"]] == ["sector_ai/__init__.py", "sector_ai/agent.py"]
        assert sum(read) == sum(sizes)
        assert result["note"] == source.SCAN_CUT and "total_files" not in result
        assert len(opened) == 2 and scanned == [tree]
    reset()
    with monkeypatch.context() as patch:
        # One byte short: the second file is not read at all.
        patch.setattr(source, "MAX_SCAN_BYTES", sum(sizes) - 1)
        result = run(tree, action="list")
        assert result["files"] == [{"path": "sector_ai/__init__.py", "lines": 1}]
        assert sum(read) == sizes[0]
        assert result["note"] == source.SCAN_CUT
    reset()
    # With room to spare nothing is reported as cut.
    assert "truncated" not in run(tree, action="list")


def test_a_result_takes_a_bounded_share_of_the_known_context_window(make_context, make_settings, make_update):
    context = make_context(settings=make_settings(context_length=8192))

    assert source.result_limit(context) == 8192 * 3 // 8
    assert source.result_limit(make_context(settings=make_settings(context_length=200000))) == (
        16000 - source.RESULT_MARGIN
    )
    assert source.result_limit(make_context(settings=make_settings(context_length=1024))) == source.MIN_RESULT_CHARS
    # Tokens reserved for the answer are not room for a result.
    reserved = make_context(
        settings=make_settings(context_length=40960, generation={"chat": {"max_output_tokens": 32768}})
    )
    assert source.result_limit(reserved) == 8192 * 3 // 8

    # Without a configured window: what a lookup already cached, else the default.
    unknown = make_context(settings=make_settings(context_length=0))
    assert unknown.known_context_budget() == 8192
    cache = unknown.bot_data.setdefault("context_lengths", {})
    cache[unknown._context_length_key()] = 32768
    assert unknown.known_context_budget() == 32768
    cache[unknown._context_length_key()] = (65536, 0.0)  # provisional and expired: still a size
    assert unknown.known_context_budget() == 65536
    cache[unknown._context_length_key()] = None  # the server advertises none
    assert unknown.known_context_budget() == 8192


async def test_reading_source_never_asks_the_model_server(make_context, make_settings, make_update, monkeypatch):
    # The window is not configured and not cached: the tool still must not look it up.
    context = make_context(settings=make_settings(context_length=0))

    def reached(*args, **kwargs):
        raise AssertionError("the tool made a network request")

    monkeypatch.setattr(httpx.AsyncClient, "send", reached)
    monkeypatch.setattr(httpx.Client, "send", reached)
    monkeypatch.setattr(context, "get_context_length", reached)
    monkeypatch.setattr(context, "get_context_budget", reached)

    def tool():
        return next(
            item
            for item in builtin_tools(make_update(text="hi"), context, context.bot_llm)
            if item.name == "inspect_source"
        )

    read = await tool().invoke({"action": "read", "path": "sector_ai/prompts.py"})
    # A default read does not fill a small window, and says where to continue.
    assert len(json.dumps(read, ensure_ascii=False)) <= 3072
    assert read["next_start"] == read["end"] + 1
    assert (await tool().invoke({"action": "list"}))["status"] == "success"
    assert (await tool().invoke({"action": "search", "query": "def run_agent"}))["status"] == "success"


def test_a_vanished_root_degrades_to_an_error(tmp_path):
    result = source.inspect_source(tmp_path / "gone", {"action": "list"}, limit=LIMIT)

    assert result == {"status": "error", "error": source.UNAVAILABLE}


def test_a_failure_while_reading_degrades_to_an_error(tree, monkeypatch):
    def broken(root, path):
        raise OSError("device gone")

    monkeypatch.setattr(source, "_locate", broken)

    assert run(tree, action="list") == {"status": "error", "error": source.UNAVAILABLE}


def test_an_unlistable_directory_is_skipped(tree, monkeypatch):
    real = os.scandir

    def scandir(path):
        if source.Path(path).name == "storage":
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(source.os, "scandir", scandir)

    result = run(tree, action="list")
    assert [entry["path"] for entry in result["files"]] == ["sector_ai/__init__.py", "sector_ai/agent.py"]
    assert result["note"] == source.SCAN_CUT


def test_paths_too_long_to_ask_for_again_are_not_listed(tree, monkeypatch):
    monkeypatch.setattr(source, "MAX_PATH_CHARS", 30)

    result = run(tree, action="list")

    assert [entry["path"] for entry in result["files"]] == [
        "sector_ai/__init__.py",
        "sector_ai/agent.py",
        "sector_ai/storage/store.py",
    ]
    # Every path the tool hands out is one it accepts back.
    assert all(run(tree, action="read", path=entry["path"])["status"] == "success" for entry in result["files"])
    assert result["note"] == source.SCAN_CUT
    # Naming the long file directly does not get around it, in any spelling,
    # so a read never hands back a path that the next page would be refused for.
    for path in ("storage/script.py.mako", "sector_ai/storage/script.py.mako", "src/sector_ai/storage/script.py.mako"):
        for action in ("read", "list", "search"):
            refused = run(tree, action=action, path=path, query="revision")
            assert refused == {"status": "error", "error": "path must be text of at most 30 characters."}


def test_an_entry_that_cannot_be_examined_makes_the_result_partial(tree, monkeypatch):
    real = source.Path.resolve

    def resolve(self, strict=False):
        if self.name == "agent.py":
            raise PermissionError("denied")
        return real(self, strict=strict)

    monkeypatch.setattr(source.Path, "resolve", resolve)

    listing = run(tree, action="list")
    assert "sector_ai/agent.py" not in json.dumps(listing)
    assert listing["note"] == source.SCAN_CUT and "total_files" not in listing
    found = run(tree, action="search", query="def run_agent")
    assert found["matches"] == [] and found["truncated"] is True and found["note"] == source.SCAN_CUT


def test_links_left_out_on_purpose_do_not_make_a_result_partial(tree):
    link(tree / "agent.py", tree / "alias.py")

    listing = run(tree, action="list")
    assert listing["total_files"] == 4 and "truncated" not in listing


def test_a_linked_module_does_not_move_the_root(tmp_path, monkeypatch):
    # sector_ai/source.py is a link into another directory that is also named sector_ai.
    other = tmp_path / "elsewhere" / "sector_ai"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("", encoding="utf-8")
    (other / "source.py").write_text("", encoding="utf-8")
    (other / "extra.py").write_text(f"TOKEN = '{SECRET}'\n", encoding="utf-8")
    installed = tmp_path / "site-packages" / "sector_ai"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("", encoding="utf-8")
    link(other / "source.py", installed / "source.py")
    monkeypatch.setattr(source, "__file__", str(installed / "source.py"))
    source.source_root.cache_clear()
    try:
        root = source.source_root()
        assert root == installed.resolve()
        listing = run(root, action="list")
        assert [entry["path"] for entry in listing["files"]] == ["sector_ai/__init__.py"]
        assert run(root, action="read", path="extra.py")["status"] == "error"

        # A package whose __init__.py is a link has no trustworthy anchor.
        (installed / "__init__.py").unlink()
        link(other / "__init__.py", installed / "__init__.py")
        source.source_root.cache_clear()
        assert source.source_root() is None
    finally:
        source.source_root.cache_clear()


def test_source_root_is_the_installed_package(monkeypatch, tmp_path):
    source.source_root.cache_clear()
    try:
        root = source.source_root()
        assert root is not None and root.name == "sector_ai"
        assert (root / "source.py").is_file()

        # Bytecode-only or archived installs carry no readable source.
        source.source_root.cache_clear()
        compiled = tmp_path / "sector_ai"
        compiled.mkdir()
        monkeypatch.setattr(source, "__file__", str(compiled / "source.pyc"))
        assert source.source_root() is None

        source.source_root.cache_clear()
        monkeypatch.setattr(source, "__file__", str(tmp_path / "app.zip" / "sector_ai" / "source.py"))
        assert source.source_root() is None

        source.source_root.cache_clear()

        def broken(self, strict=False):
            raise OSError("no such device")

        monkeypatch.setattr(source.Path, "resolve", broken)
        assert source.source_root() is None
    finally:
        source.source_root.cache_clear()


async def test_the_real_tool_reads_the_real_package(make_context, make_settings, make_update):
    # A window large enough that the whole listing is one page.
    context = make_context(settings=make_settings(context_length=200000))
    update = make_update(text="what can you do?")
    tool = next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "inspect_source")

    assert tool.effects == NONE
    assert not tool.marks_side_effects
    assert tool.cacheable is False
    assert tool.parameters["properties"]["action"]["enum"] == ["list", "search", "read"]
    assert tool.parameters["additionalProperties"] is False

    listing = await tool.invoke({"action": "list"})
    paths = {entry["path"] for entry in listing["files"]}
    assert {"sector_ai/agent.py", "sector_ai/source.py", "sector_ai/storage/store.py"} <= paths
    assert all(path.startswith("sector_ai/") and path.endswith((".py", ".pyi", ".mako")) for path in paths)
    assert not any("__pycache__" in path for path in paths)

    found = await tool.invoke({"action": "search", "query": "def inspect_source_tool"})
    assert found["matches"][0]["path"] == "sector_ai/source.py"
    read = await tool.invoke({"action": "read", "path": "sector_ai/source.py", "max_lines": 3})
    assert read["content"].startswith('1: """Read-only view of the bot\'s own source code')
    for result in (listing, found, read):
        # What the tool returns is what the model sees: never cut blindly.
        assert json.loads(result_content(result, context.settings)) == result
    assert (await tool.invoke({"action": "read", "path": "../../.env"}))["status"] == "error"
    assert context.bot_llm.call_count == 0
    assert update.message.shown() == []


def test_the_tool_is_not_offered_without_source(make_context, make_update, monkeypatch):
    monkeypatch.setattr(capabilities, "source_root", lambda: None)
    context = make_context()

    names = {tool.name for tool in builtin_tools(make_update(text="hi"), context, context.bot_llm)}

    assert "inspect_source" not in names
    assert "search_svg_fonts" in names


def test_prompt_mentions_only_tools_that_are_offered():
    assert "inspect_source" not in agent_system_prompt()
    assert "inspect_source" in agent_system_prompt(source=True)
    assert "inspect_source" not in agent_system_prompt(source=True, disabled=["inspect_source"])
    assert "send_voice" not in agent_system_prompt(speech=True, disabled=["send_voice"])
    assert "describe_sticker" not in agent_system_prompt(describe=True, disabled=["describe_sticker"])
    assert "Switched off" not in agent_system_prompt(disabled=["inspect_source", "some_mcp_tool"])
    prompt = agent_system_prompt(disabled=["some_mcp_tool", "send_file", "generate_svg"])
    assert prompt.endswith(
        "Switched off on this bot and not available to you: generate_svg, send_file. Never claim you can use them."
    )
    assert "some_mcp_tool" not in prompt


@pytest.fixture
def agent_context(make_context, make_settings):
    def make(*responses, **settings):
        return make_context(
            model=ToolModel(responses=list(responses)),
            settings=make_settings(
                **{"context_length": 16384, "streaming_interval_sec": 999, "streaming_chunk_size": 999999, **settings}
            ),
        )

    return make


def offered(context):
    return [tool["function"]["name"] for tool in context.bot_llm.received_kwargs[0]["tools"]]


def tool_prompt(context):
    return next(
        message.content
        for message in context.bot_llm.received[0]
        if isinstance(message, SystemMessage) and "available tools" in (message.content or "")
    )


async def test_the_agent_can_inspect_its_source_by_default(agent_context, make_update):
    context = agent_context(
        tool_call("inspect_source", action="search", query="def builtin_tools"), AIMessage(content="It is there.")
    )
    update = make_update(text="can you read your own code?")

    await run_agent(update, context, force=True)

    assert "inspect_source" in offered(context)
    assert "inspect_source reads your own source code" in tool_prompt(context)
    receipt = json.loads(next(m for m in context.chat_message_history if isinstance(m, ToolMessage)).content)
    assert receipt["status"] == "success"
    assert receipt["matches"][0]["path"] == "sector_ai/capabilities.py"
    assert update.message.texts("reply_text") == ["It is there."]
    # The token estimate reads the same instruction the model was sent.
    counted = await context._current_context_messages()
    assert any("inspect_source reads" in (message.content or "") for message in counted)


async def test_an_undetermined_window_does_not_offer_source_inspection(agent_context, make_update, monkeypatch):
    # Detection fails first and only later reports a small window: the tool must
    # not have been bound on the strength of the default.
    def turn(**settings):
        context = agent_context(AIMessage(content="Hello."), context_length=0, llm_provider="ollama", **settings)
        answers = [RuntimeError("timeout")]
        attempts = []

        async def detect():
            attempts.append(1)
            if answers:
                raise answers.pop(0)
            return 6000, False

        monkeypatch.setattr(context, "_ollama_context_length", detect)
        return context, attempts

    context, attempts = turn()
    await run_agent(make_update(text="Hi"), context, force=True)

    assert "inspect_source" not in offered(context)
    assert context.known_context_budget() == 6000
    # The check asked the server nothing: no more lookups than with the tool disabled.
    baseline, baseline_attempts = turn(disabled_tools=["inspect_source"])
    await run_agent(make_update(text="Hi"), baseline, force=True)
    assert len(attempts) == len(baseline_attempts)


async def test_the_window_is_taken_from_an_earlier_lookup(agent_context, make_update, monkeypatch):
    context = agent_context(
        AIMessage(content="Hello."), AIMessage(content="Again."), context_length=0, llm_provider="ollama"
    )

    async def detect():
        return None, False

    monkeypatch.setattr(context, "_ollama_context_length", detect)
    assert context.settled_context_budget() is None

    await run_agent(make_update(text="Hi"), context, force=True)
    # Not known when the first turn started, so the tool waited one turn.
    assert "inspect_source" not in offered(context)
    # The server reports no window: settled as unknown, and the default 8192 applies.
    assert context.settled_context_budget() == 8192

    await run_agent(make_update(text="Hi again", message_id=5), context, force=True)
    assert "inspect_source" in [tool["function"]["name"] for tool in context.bot_llm.received_kwargs[-1]["tools"]]


def test_a_settled_window_is_whatever_is_cached(make_context, make_settings):
    assert make_context(settings=make_settings(context_length=4096)).settled_context_budget() == 4096
    context = make_context(settings=make_settings(context_length=0, llm_provider="ollama"))
    assert context.settled_context_budget() is None
    cache = context.bot_data.setdefault("context_lengths", {})
    cache[context._context_length_key()] = 6000
    assert context.settled_context_budget() == 6000
    cache[context._context_length_key()] = (32768, time.time() + 60)
    assert context.settled_context_budget() == 32768
    # A provisional value past its time is due for re-detection: not settled,
    # though it still sizes a result.
    cache[context._context_length_key()] = (32768, 0.0)
    assert context.settled_context_budget() is None
    assert context.known_context_budget() == 32768
    cache[context._context_length_key()] = None
    assert context.settled_context_budget() == 8192


async def test_a_stale_small_window_does_not_stop_the_chat_from_recovering(agent_context, make_update, monkeypatch):
    # An expired 4096 estimate with 4096 tokens reserved for output leaves no
    # room at all; the check must neither fail the turn nor block the fresh lookup.
    context = agent_context(
        AIMessage(content="Hello."),
        context_length=0,
        llm_provider="ollama",
        generation={"chat": {"max_output_tokens": 4096}},
    )
    context.bot_data.setdefault("context_lengths", {})[context._context_length_key()] = (4096, 0.0)

    async def detect():
        return 16384, False

    monkeypatch.setattr(context, "_ollama_context_length", detect)
    update = make_update(text="Hi")

    await run_agent(update, context, force=True)

    assert update.message.texts("reply_text") == ["Hello."]
    assert "inspect_source" not in offered(context)
    assert context.settled_context_budget() == 16384


def test_input_room_never_raises(make_context, make_settings):
    context = make_context(settings=make_settings(generation={"chat": {"max_output_tokens": 4096}}))
    assert context.chat_input_room(16384) == 12288
    assert context.chat_input_room(4096) == 0
    assert context.chat_input_room(1024) == 0
    assert make_context(settings=make_settings()).chat_input_room(8192) == 8192


async def test_reserved_output_counts_against_the_room_for_source_inspection(agent_context, make_update):
    # An 8192 window with half of it reserved for the answer is a small window for input.
    context = agent_context(
        AIMessage(content="Hello."),
        context_length=8192,
        generation={"chat": {"max_output_tokens": 4096}},
    )
    update = make_update(text="Hi")

    await run_agent(update, context, force=True)

    assert update.message.texts("reply_text") == ["Hello."]
    assert "inspect_source" not in offered(context)

    roomy = agent_context(
        AIMessage(content="Hello."),
        context_length=16384,
        generation={"chat": {"max_output_tokens": 4096}},
    )
    await run_agent(make_update(text="Hi"), roomy, force=True)
    assert "inspect_source" in offered(roomy)


@pytest.mark.parametrize("window,expected", [(6000, False), (8191, False), (8192, True)])
async def test_source_inspection_is_not_offered_on_a_small_context_window(window, expected, agent_context, make_update):
    context = agent_context(AIMessage(content="Hello."), context_length=window)
    update = make_update(text="Hi")

    await run_agent(update, context, force=True)

    assert update.message.texts("reply_text") == ["Hello."]
    names = offered(context)
    assert ("inspect_source" in names) is expected
    assert "generate_svg" in names
    assert ("inspect_source" in tool_prompt(context)) is expected
    counted = await context._current_context_messages()
    assert any("inspect_source" in (message.content or "") for message in counted) is expected


async def test_source_results_of_one_turn_share_a_budget(make_context, make_settings, make_update):
    context = make_context(settings=make_settings(context_length=8192))
    assert source.turn_limit(context) == 8192 * 3 // 4

    def tool():
        return next(
            item
            for item in builtin_tools(make_update(text="hi"), context, context.bot_llm)
            if item.name == "inspect_source"
        )

    turn = tool()
    results = [
        await turn.invoke({"action": "read", "path": path})
        for path in ("agent.py", "sector_context.py", "capabilities.py", "tools.py", "prompts.py")
    ]

    statuses = [result["status"] for result in results]
    assert statuses == ["success", "success", "error", "error", "error"]
    assert results[2] == {"status": "error", "error": source.TURN_SPENT}
    total = sum(len(json.dumps(result, ensure_ascii=False)) for result in results)
    assert total <= source.turn_limit(context) + 3 * len(json.dumps(results[2]))
    # Small results leave room for more calls, and what is left shrinks a later read.
    turn = tool()
    for _ in range(4):
        assert (await turn.invoke({"action": "search", "query": "def inspect_source_tool"}))["status"] == "success"
    first = await turn.invoke({"action": "read", "path": "agent.py"})
    second = await turn.invoke({"action": "read", "path": "agent.py", "start": first["next_start"]})
    assert second["status"] == "success"
    assert len(json.dumps(second, ensure_ascii=False)) < len(json.dumps(first, ensure_ascii=False)) - 500
    # The next turn starts afresh.
    assert (await tool().invoke({"action": "read", "path": "agent.py"}))["status"] == "success"

    # A large window is not held to the small one's numbers.
    large = make_context(settings=make_settings(context_length=200000))
    assert source.turn_limit(large) == 200000 * 3 // 4
    tiny = make_context(settings=make_settings(context_length=1024))
    assert source.turn_limit(tiny) == source.MIN_RESULT_CHARS


class RepeatingModel(ToolModel):
    """Answers every call after the scripted ones with the last response."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(self.responses) == 1:
            self.responses.append(self.responses[0])
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def test_several_reads_in_one_response_still_get_an_answer(make_context, make_settings, make_update):
    response = tool_call("inspect_source", action="read", path="agent.py")
    for number, path in enumerate(("sector_context.py", "capabilities.py", "tools.py", "prompts.py"), 2):
        response.tool_calls.extend(
            tool_call("inspect_source", identifier=f"call-{number}", action="read", path=path).tool_calls
        )
    # The reads fill enough of the window that the bot also counts tokens and
    # summarizes with the model; every such call gets the same text here.
    context = make_context(
        model=RepeatingModel(responses=[response, AIMessage(content="Here is what I found.")]),
        settings=make_settings(context_length=8192, streaming_interval_sec=999, streaming_chunk_size=999999),
    )
    update = make_update(text="How do you work?")

    await run_agent(update, context, force=True)

    # Five reads at the smallest window that offers the tool: the turn still
    # answers instead of refusing for lack of room.
    assert update.message.texts("reply_text") == ["Here is what I found."]
    receipts = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert [receipt["status"] for receipt in receipts] == ["success", "success", "error", "error", "error"]


async def test_repeated_identical_reads_are_budgeted_too(make_context, make_settings, make_update):
    # The agent answers identical calls of a cacheable tool from its per-turn
    # cache, which would skip the budget and append the full text each time.
    response = tool_call("inspect_source", action="read", path="agent.py")
    for number, path in enumerate(("sector_context.py", "agent.py", "sector_context.py"), 2):
        response.tool_calls.extend(
            tool_call("inspect_source", identifier=f"call-{number}", action="read", path=path).tool_calls
        )
    context = make_context(
        model=RepeatingModel(responses=[response, AIMessage(content="Here is what I found.")]),
        settings=make_settings(context_length=8192, streaming_interval_sec=999, streaming_chunk_size=999999),
    )
    update = make_update(text="How do you work?")

    await run_agent(update, context, force=True)

    assert update.message.texts("reply_text") == ["Here is what I found."]
    receipts = [m.content for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert [json.loads(receipt)["status"] for receipt in receipts] == ["success", "success", "error", "error"]
    assert json.loads(receipts[2]) == {"status": "error", "error": source.TURN_SPENT}
    assert sum(len(receipt) for receipt in receipts[:2]) <= source.turn_limit(context)


async def test_disabled_tools_opt_out_of_source_inspection(agent_context, make_update):
    context = agent_context(
        tool_call("inspect_source", action="list"),
        AIMessage(content="I cannot read it."),
        disabled_tools=["inspect_source"],
    )
    update = make_update(text="read your code")

    await run_agent(update, context, force=True)

    names = offered(context)
    assert "inspect_source" not in names
    assert "generate_svg" in names and "search_svg_fonts" in names
    assert "inspect_source" not in tool_prompt(context)
    # A model that calls it anyway is refused; nothing is read.
    receipt = json.loads(next(m for m in context.chat_message_history if isinstance(m, ToolMessage)).content)
    assert receipt["status"] == "error"
    assert "files" not in receipt
    counted = await context._current_context_messages()
    assert not any("inspect_source" in (message.content or "") for message in counted)


async def test_disabled_tools_cover_any_tool_and_ignore_unknown_names(agent_context, make_update, monkeypatch):
    specs = [
        AgentTool(name, name, {"type": "object"}, AsyncMock(return_value={"status": "success"}), 1)
        for name in ("generate_svg", "send_file", "keep_me")
    ]
    monkeypatch.setattr("sector_ai.agent.builtin_tools", lambda *args, **kwargs: specs)
    context = agent_context(AIMessage(content="done"), disabled_tools=["send_file", "generate_svg", "no_such_tool"])

    await run_agent(make_update(text="hello"), context, force=True)

    assert offered(context) == ["keep_me"]
    assert "not available to you: generate_svg, send_file." in tool_prompt(context)


async def test_disabled_tools_cover_react_to_message_and_its_clear_action(agent_context, make_update):
    # The opt-out goes by tool name, so it covers every action of the tool.
    response = tool_call("react_to_message", action="clear")
    response.tool_calls.extend(tool_call("react_to_message", identifier="call-2", emoji="👍").tool_calls)
    context = agent_context(response, AIMessage(content="Okay."), disabled_tools=["react_to_message"])
    update = make_update(text="remove your reaction", message_id=7)

    await run_agent(update, context, force=True)

    names = offered(context)
    assert "react_to_message" not in names and "inspect_source" in names
    assert "not available to you: react_to_message." in tool_prompt(context)
    receipts = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert [receipt["status"] for receipt in receipts] == ["error", "error"]
    context.bot.set_message_reaction.assert_not_awaited()


async def test_source_inspection_reads_the_reaction_tool_as_shipped(make_context, make_settings, make_update):
    context = make_context(settings=make_settings(context_length=200000))
    tool = next(
        item
        for item in builtin_tools(make_update(text="hi"), context, context.bot_llm)
        if item.name == "inspect_source"
    )

    found = await tool.invoke({"action": "search", "query": '"enum": ["set", "clear"]', "path": "reactions.py"})

    assert [match["path"] for match in found["matches"]] == ["sector_ai/reactions.py"]
    read = await tool.invoke(
        {"action": "read", "path": "sector_ai/reactions.py", "start": found["matches"][0]["line"], "max_lines": 1}
    )
    assert '"enum": ["set", "clear"]' in read["content"]


async def test_disabling_every_tool_falls_back_to_plain_chat(agent_context, make_update, monkeypatch):
    spec = AgentTool("only", "Only", {"type": "object"}, AsyncMock(return_value={"status": "success"}), 1)
    monkeypatch.setattr("sector_ai.agent.builtin_tools", lambda *args, **kwargs: [spec])
    context = agent_context(AIMessage(content="plain"), disabled_tools=["only"])
    update = make_update(text="hello")

    await run_agent(update, context, force=True)

    assert update.message.texts("reply_text") == ["plain"]
    # Not an empty tool list: nothing is bound and no tool instructions are sent.
    assert "tools" not in context.bot_llm.received_kwargs[0]
    assert not any("available tools" in (message.content or "") for message in context.bot_llm.received[0])
    assert context.conversation_data["tool_schemas"] == []
    counted = await context._current_context_messages()
    assert not any("available tools" in (message.content or "") for message in counted)


async def test_disabled_tools_apply_to_mcp_tools(agent_context, make_update):
    kept = AsyncMock(return_value={"status": "success", "result": "Sunny"})
    dropped = AsyncMock(return_value={"status": "success", "result": "deleted"})
    registry = SimpleNamespace(
        tools_for_chat=AsyncMock(
            return_value=[
                AgentTool("mcp_weather__lookup", "Read weather", {"type": "object"}, kept, 1),
                AgentTool("mcp_files__delete", "Delete a file", {"type": "object"}, dropped, 1),
            ]
        )
    )
    response = tool_call("mcp_files__delete", file="x")
    response.tool_calls.extend(tool_call("mcp_weather__lookup", identifier="call-2", location="NYC").tool_calls)
    context = agent_context(
        response,
        AIMessage(content="Done."),
        mcp_config="unused.json",
        disabled_tools=["mcp_files__delete"],
    )
    context.bot_data["mcp_registry"] = registry

    await run_agent(make_update(text="weather?"), context, force=True)

    names = offered(context)
    assert "mcp_weather__lookup" in names and "mcp_files__delete" not in names
    # The model named the disabled tool anyway: it never runs.
    dropped.assert_not_awaited()
    kept.assert_awaited_once_with({"location": "NYC"})
    receipts = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert [receipt["status"] for receipt in receipts] == ["error", "success"]


async def test_a_source_timeout_is_an_ordinary_error(agent_context, make_update, monkeypatch):
    async def slow(arguments):
        await asyncio.Event().wait()

    weather = AsyncMock(return_value={"status": "success", "result": "Sunny"})
    specs = [
        AgentTool("inspect_source", "Read", {"type": "object"}, slow, 0.01, effects=NONE),
        AgentTool("weather", "Weather", {"type": "object"}, weather, 1),
    ]
    monkeypatch.setattr("sector_ai.agent.builtin_tools", lambda *args, **kwargs: specs)
    response = tool_call("inspect_source", action="list")
    response.tool_calls.extend(tool_call("weather", identifier="call-2", location="NYC").tool_calls)
    context = agent_context(response, AIMessage(content="Done."))

    await run_agent(make_update(text="look"), context, force=True)

    receipts = [json.loads(m.content) for m in context.chat_message_history if isinstance(m, ToolMessage)]
    assert receipts[0] == {"status": "error", "error": "Reading the source timed out; nothing was changed."}
    # A lookup cannot leave a side effect behind, so later tools still run.
    assert receipts[1]["status"] == "success"


async def test_a_disabled_tool_keeps_its_explicit_command(agent_context, make_update):
    context = agent_context(AIMessage(content="<html><body>Blue</body></html>"), disabled_tools=["generate_html"])
    update = make_update(text="/html a blue page", message_id=2)

    await html_cmd(update, context)

    assert update.message.calls_to("reply_document")


def test_startup_logs_say_whether_source_inspection_is_on(tmp_path, monkeypatch, caplog):
    from sector_ai import __main__ as entrypoint
    from tests.test_main import _run_main

    def lines():
        caplog.clear()
        with caplog.at_level("INFO"):
            _run_main(tmp_path, monkeypatch)
        return [record.getMessage() for record in caplog.records if "ource inspection" in record.getMessage()]

    assert lines() == [f"Source inspection: inspect_source reads {source.source_root()}, read-only"]
    monkeypatch.setattr(entrypoint, "source_root", lambda: None)
    assert lines() == ["Source inspection: unavailable (this installation carries no Python source files)"]
    monkeypatch.setenv("SECTOR_AI_DISABLED_TOOLS", "inspect_source,send_file")
    assert lines() == ["Source inspection: disabled"]
    monkeypatch.setenv("SECTOR_AI_AGENT_TOOLS_ENABLED", "false")
    assert lines() == ["Source inspection: off (SECTOR_AI_AGENT_TOOLS_ENABLED is false)"]
    assert any(
        record.getMessage().startswith("Disabled tools (SECTOR_AI_DISABLED_TOOLS): inspect_source, send_file;")
        for record in caplog.records
    )


def test_disabled_tools_setting(make_settings, monkeypatch):
    from tests.test_settings import env_only

    assert make_settings().disabled_tools == []
    monkeypatch.setenv("SECTOR_AI_DISABLED_TOOLS", " inspect_source, send_file inspect_source ")
    assert env_only().disabled_tools == ["inspect_source", "send_file"]
    monkeypatch.setenv("SECTOR_AI_DISABLED_TOOLS", '["inspect_source", " "]')
    assert env_only().disabled_tools == ["inspect_source"]
    monkeypatch.setenv("SECTOR_AI_DISABLED_TOOLS", "")
    assert env_only().disabled_tools == []
    monkeypatch.setenv("SECTOR_AI_DISABLED_TOOLS", "[1]")
    with pytest.raises(ValueError, match="must be a tool name"):
        env_only()
    with pytest.raises(ValueError):
        make_settings(disabled_tools=5)
