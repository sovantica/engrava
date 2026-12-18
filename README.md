# Engrava

**Memory your agent can query, in one SQLite file inside your process.**

![Terminal recording: engrava remember stores "The user prefers tabs over spaces and a dark theme" in demo.db, then engrava recall "dark theme" prints it as a ranked result.](https://raw.githubusercontent.com/sovantica/engrava/v0.8.1/docs/assets/engrava-demo.gif)

Who it is for:

- Python developers building agents who want memory without running a database service.
- People who use Claude Code, Cursor or another MCP client and are tired of re-explaining their project every session.

Your agent stores what it learns (preferences, decisions, facts that changed) in a file you own. Next session it asks with a few words and gets the relevant memories back, ranked, straight from that file.

## Try it in two commands

You need [uv](https://docs.astral.sh/uv/). Nothing to install first.

```bash
uvx --from engrava engrava --db demo.db remember "The user prefers tabs over spaces and a dark theme"
```

```
Created database: demo.db
7b84fb63-645c-4e2e-bc70-825247437eb2
```

```bash
uvx --from engrava engrava --db demo.db recall "dark theme"
```

```
thought_id                            score               essence
------------------------------------  ------------------  --------------------------------------------------
7b84fb63-645c-4e2e-bc70-825247437eb2  0.5142857142857143  The user prefers tabs over spaces and a dark theme
Note: recall did not use vector search because no embedding provider is configured. To search by meaning, see https://docs.engrava.ai/guides/embeddings/
```

The memory is now in `demo.db`. `score` ranks the match and `essence` is the text you stored. Run `recall` tomorrow, in the same folder, and it is still there.

A plain install matches words, not meaning: `recall "which editor setting?"` prints `(no rows)`. To search by meaning, run an embedding model (for example Ollama with `ollama pull nomic-embed-text`), start from the `network` profile in the guide below (it turns on embedding at write time), set `database.path` to a new file such as `./semantic.db`, and run `remember` and then `recall` with the extra installed: `uvx --from 'engrava[embeddings-ollama]' engrava --config engrava.yaml remember "..."`. Memories already in `demo.db` were stored without embeddings, so a search by meaning does not find them. [Full steps](https://docs.engrava.ai/guides/configuration/).

## Use it from your coding agent

`engrava-mcp` gives any MCP client that starts a local (stdio) server a memory. In Claude Code, one line:

```bash
claude mcp add --scope user engrava -e ENGRAVA_DB_PATH="/absolute/path/to/memory.db" -- uvx engrava-mcp
```

In the others, add this one entry to the file named below, with the path pointing into a folder that exists and that you can write to:

```json
"engrava": {"command": "uvx", "args": ["engrava-mcp"], "env": {"ENGRAVA_DB_PATH": "/absolute/path/to/memory.db"}}
```

| Host | File | Put the entry under |
|---|---|---|
| Cursor | `~/.cursor/mcp.json` | `"mcpServers"` |
| Claude Desktop | `claude_desktop_config.json` | `"mcpServers"` |
| Windsurf | `~/.codeium/windsurf/mcp_config.json` | `"mcpServers"` |
| VS Code | `.vscode/mcp.json` | `"servers"`, with the VS Code entry below |

VS Code needs `"type": "stdio"` in the entry:

```json
"engrava": {"type": "stdio", "command": "uvx", "args": ["engrava-mcp"], "env": {"ENGRAVA_DB_PATH": "/absolute/path/to/memory.db"}}
```

The `engrava` command line does not read `ENGRAVA_DB_PATH`. To look at what the agent stored, give the CLI the same file with `--db`, for example `uvx --from engrava engrava --db /absolute/path/to/memory.db recall "dark theme"`.

More in the [MCP guide](https://docs.engrava.ai/guides/mcp/).

## Use it from Python

```bash
pip install engrava
```

```python
import asyncio

from engrava import open_store


async def main() -> None:
    async with open_store("agent.db") as store:
        await store.remember("User prefers concise answers")
        await store.remember("User works in Berlin")
        result = await store.recall("concise answers")
        thoughts = await store.get_thoughts([tid for tid, _ in result.results])
        for thought in thoughts:
            if thought is not None:
                print(thought.essence)


asyncio.run(main())
```

```
User prefers concise answers
```

`remember()` stores text. `recall()` returns ids and scores, and `get_thoughts()` turns the ids into the text you stored.

## What you get

- One SQLite file. Open it with any SQLite tool; the CLI can snapshot and restore it.
- Search that combines keywords, recency and priority, and meaning when you turn it on.
- Memories you can link to each other, and facts that carry the date they stopped being true.
- No account. Runs inside your Python process: no subprocess, no open port. MIT licence.

## Does it work

On LongMemEval-S, Engrava 0.8.0 answered 415 of 500 questions correctly (83.0%), with GPT-4o as reader and judge. LongMemEval-S asks a memory system questions about long chat histories; the [benchmarks page](https://engrava.ai/benchmarks/) lists every run, the exact setup and the files to reproduce it. Our four published runs, 0.5.0 to 0.8.0, sit within seven questions of each other, so read the number as where Engrava stands, not as a trend.

## When to use something else

Use a hosted memory service if several machines must share one memory, or if you want a model to extract the facts for you. Use Engrava if you want the memory in one local file, inside your own process.

With no embedding provider configured, Engrava's own code calls no model when writing, and it never calls a language model. A hook you register runs whatever code it contains.

## Questions

Ask in [GitHub Discussions](https://github.com/sovantica/engrava/discussions). Report bugs as [issues](https://github.com/sovantica/engrava/issues). We answer within two working days.

More in the [documentation](https://docs.engrava.ai/) and on [engrava.ai](https://engrava.ai/).
