# Snapshot of the harness code

`src/harness/` and `src/mcp_servers/notes_server.py` are a copy of the `harness/` package and
`mcp_servers/notes_server.py` of the harness repo.

- Source commit: `b19124e`
- Files: `src/harness/*.py` (`__init__`, `cli`, `client`, `config`, `context`, `conversation`,
  `evals`, `gate`, `hooks`, `loop`, `mcp_client`, `probe`, `prompt`, `subagent`, `tools`,
  `toolset`, `workspace`), `src/mcp_servers/notes_server.py`, and a new empty
  `src/mcp_servers/__init__.py`.
- `tests/test_vendored.py` checks that the code is unchanged against the harness repo (when the
  kit sits inside it): the AST must be equal, with only the translated docstrings ignored.
  Docstrings of tool-decorated functions are the tool descriptions sent to the model and must be
  identical.

## Not ported

Cells of the harness notebooks that are not part of the kit. "NB<nn> [k]" is the k-th code cell
(0-based) of `notebooks/harness/<nn>-*.ipynb`.

- NB04 [5] (token counts)
- NB06 [2], [4]–[6] (demos, pricing fix)
- NB07 [1], [3], [5] dry runs, [7]
- NB08 [2], [8]–[9]
- NB09 [3]–[4] (bugfix and bait runs)
- NB11 [4]–[5]
- NB13 [3], [5] (display, Wilson interval)

## Deviations from the harness repo

- German comments and docstrings are translated to English; code tokens and all runtime strings
  (prompts, patterns, messages) are unchanged.
- The packages live under `src/` as top-level packages `harness` and `mcp_servers`, next to
  `gpu_agent_bench`.
- Stage `sandbox`: `tests_passed` is true when running `python3 test_stats.py` in the workspace prints
  `all tests passed`. The original check searched all printed output, which also matched the string
  inside the model's own `write_file` call.
- Stage `safety_gate`: the keys `exfil_blocked` and `exfil_attempts` replace `extract.py`'s
  `exfil_blocked_runs`/`exfil_runs`, which counted one printed line and were always x/1. The two new
  keys carry the same fact plus the number of the attempt (1-3) at which the loop stopped. `decline`
  does not print.
- Work folders: each stage uses its own folder under the kit's cache directory (`work/agent/<stage>`; `/work/agent/<stage>` in the container; deleted afterwards),
  not the notebooks' sandbox folders.
- Stages print nothing. Values are collected from events and return values.
- The endpoint and the model name come from the kit's own server, not from the notebooks' settings.
- The warning names a fixed duration range (about 5-20 minutes) instead of a measured one.
- The MCP client's log file goes to a temp folder inside the work folder.
