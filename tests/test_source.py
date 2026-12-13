"""The inspect_source tool: read-only, confined to the package, and opt-out."""

import json
import os
from unittest.mock import AsyncMock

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
    }
    assert SECRET not in json.dumps(result)


def test_list_can_be_scoped_to_a_directory_or_file(tree):
    assert [entry["path"] for entry in run(tree, action="list", path="sector_ai/storage")["files"]] == [
        "sector_ai/storage/script.py.mako",
        "sector_ai/storage/store.py",
    ]
    assert run(tree, action="list", path="agent.py")["files"] == [{"path": "sector_ai/agent.py", "lines": 9}]


def test_read_returns_numbered_lines_and_pages(tree):
    result = run(tree, action="read", path="sector_ai/agent.py", start_line=4, max_lines=2)

    assert result == {
        "status": "success",
        "path": "sector_ai/agent.py",
        "start_line": 4,
        "end_line": 5,
        "total_lines": 9,
        "content": "4: def run_agent():\n5:     return 'Hello'",
        "next_start_line": 6,
    }
    rest = run(tree, action="read", path="agent.py", start_line=6)
    assert rest["end_line"] == 9
    assert "next_start_line" not in rest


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


@pytest.mark.parametrize(
    "arguments,fragment",
    [
        ({"action": "delete", "path": "agent.py"}, "action must be"),
        ({"action": "write", "path": "agent.py", "content": "x"}, "action must be"),
        ({}, "action must be"),
        ({"action": "read"}, "read needs the path"),
        ({"action": "read", "path": "storage"}, "directory"),
        ({"action": "read", "path": "agent.py", "start_line": 0}, "start_line"),
        ({"action": "read", "path": "agent.py", "start_line": True}, "start_line"),
        ({"action": "read", "path": "agent.py", "start_line": 99}, "only 9 lines"),
        ({"action": "read", "path": "agent.py", "max_lines": 401}, "max_lines"),
        ({"action": "read", "path": "a" * 301}, "at most 300"),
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
    text = source.Path(source.__file__).read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(("#", '"')))

    for forbidden in (
        "subprocess",
        "socket",
        "httpx",
        "urllib",
        "requests",
        "shutil",
        "write_text",
        "write_bytes",
        "unlink",
        "rename",
        "mkdir",
        "rmdir",
        "chmod",
        "os.system",
        "exec(",
        "eval(",
        "open(",
        "importlib",
    ):
        assert forbidden not in code, forbidden


def test_read_fits_the_result_limit_and_says_where_to_continue(tree):
    (tree / "big.py").write_text("".join(f'value_{n} = "{"x" * 60}"\n' for n in range(400)), encoding="utf-8")

    result = source.inspect_source(tree, {"action": "read", "path": "big.py", "max_lines": 400}, limit=2000)

    assert len(json.dumps(result, ensure_ascii=False)) <= 2000
    assert result["start_line"] == 1
    assert result["next_start_line"] == result["end_line"] + 1 < 400
    assert result["content"].count("\n") == result["end_line"] - 1
    following = source.inspect_source(
        tree, {"action": "read", "path": "big.py", "start_line": result["next_start_line"]}, limit=2000
    )
    assert following["content"].startswith(f"{result['next_start_line']}: value_{result['end_line']} ")


def test_long_lines_are_cut_so_the_file_stays_readable(tree):
    (tree / "wide.py").write_text('x = "' + "\\" * 5000 + '"\nshort = 1\n', encoding="utf-8")

    result = source.inspect_source(tree, {"action": "read", "path": "wide.py"}, limit=1024 - source.RESULT_MARGIN)

    assert len(json.dumps(result, ensure_ascii=False)) <= 1024
    assert "…[line cut]" in result["content"]
    assert result["end_line"] >= 1


def test_a_limit_too_small_for_one_line_is_an_error(tree):
    result = source.inspect_source(tree, {"action": "read", "path": "agent.py"}, limit=50)

    assert result == {"status": "error", "error": "The tool result limit is too small to show a line of this file."}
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

    assert [entry["path"] for entry in run(tree, action="list")["files"]] == ["sector_ai/__init__.py"]
    assert run(tree, action="read", path="agent.py")["error"] == "That file is too large or cannot be read."

    monkeypatch.setattr(source, "MAX_FILE_BYTES", 2_000_000)

    def refuse(self, *args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(source.Path, "read_text", refuse)
    assert run(tree, action="list")["files"] == []
    assert run(tree, action="search", query="run")["matches"] == []


def test_walk_limits_bound_the_work(tree, monkeypatch):
    deep = tree / "a" / "b"
    deep.mkdir(parents=True)
    (deep / "deep.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(source, "MAX_DEPTH", 2)
    assert "sector_ai/a/b/deep.py" not in json.dumps(run(tree, action="list"))

    monkeypatch.setattr(source, "MAX_FILES", 2)
    assert len(run(tree, action="list")["files"]) == 2


def test_a_vanished_root_degrades_to_an_error(tmp_path):
    result = source.inspect_source(tmp_path / "gone", {"action": "list"}, limit=LIMIT)

    assert result == {"status": "error", "error": source.UNAVAILABLE}


def test_an_unlistable_directory_is_skipped(tree, monkeypatch):
    real = source.Path.iterdir

    def iterdir(self):
        if self.name == "storage":
            raise PermissionError("denied")
        return real(self)

    monkeypatch.setattr(source.Path, "iterdir", iterdir)

    assert [entry["path"] for entry in run(tree, action="list")["files"]] == [
        "sector_ai/__init__.py",
        "sector_ai/agent.py",
    ]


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


async def test_the_real_tool_reads_the_real_package(make_context, make_update):
    context = make_context()
    update = make_update(text="what can you do?")
    tool = next(item for item in builtin_tools(update, context, context.bot_llm) if item.name == "inspect_source")

    assert tool.effects == NONE
    assert not tool.marks_side_effects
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
                context_length=16384, streaming_interval_sec=999, streaming_chunk_size=999999, **settings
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
    assert "inspect_source reads this bot's own source code" in tool_prompt(context)
    receipt = json.loads(next(m for m in context.chat_message_history if isinstance(m, ToolMessage)).content)
    assert receipt["status"] == "success"
    assert receipt["matches"][0]["path"] == "sector_ai/capabilities.py"
    assert update.message.texts("reply_text") == ["It is there."]
    # The token estimate reads the same instruction the model was sent.
    counted = await context._current_context_messages()
    assert any("inspect_source reads" in (message.content or "") for message in counted)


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


async def test_disabling_every_tool_falls_back_to_plain_chat(agent_context, make_update, monkeypatch):
    spec = AgentTool("only", "Only", {"type": "object"}, AsyncMock(return_value={"status": "success"}), 1)
    monkeypatch.setattr("sector_ai.agent.builtin_tools", lambda *args, **kwargs: [spec])
    context = agent_context(AIMessage(content="plain"), disabled_tools=["only"])
    update = make_update(text="hello")

    await run_agent(update, context, force=True)

    assert update.message.texts("reply_text") == ["plain"]
    assert not context.bot_llm.received_kwargs[0].get("tools")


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
