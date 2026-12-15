# Plan: howdy

Minimal terminal agent: bash tool + tools of one MCP server, on any
OpenAI-compatible chat completions API. Module `github.com/banovic/howdy`.

## Standing decisions
- ONE source file `howdy.go` (section comments for navigation), ONE test file
  `howdy_test.go`. Never split.
- go.mod `go` = newest local toolchain (1.27.3). Deps on latest stable, incl.
  new majors (openai-go v4: needs `option.WithUnsafeAllowHTTP()` for an API
  key over loopback http; remote http + key is refused by the SDK).
- Unix-only (`//go:build unix` in both files): process groups need syscall.

## Phase 1 (done)
module + deps, restructure, 10 bug fixes with tests, README/Makefile; then
merged back into one file, openai-go v3 -> v4, go 1.27.3.

## Phase 2: implement review suggestions
Design:
- `run(ctx, args, getenv, stdin, stdout, stderr) error` with its own FlagSet;
  main maps flag.ErrHelp -> exit 0, errBadFlags -> exit 2, else log.Fatal.
  End-to-end test: fake LLM + test binary as stdio MCP server (TestMain,
  env HOWDY_TEST_MCP_SERVER).
- Tool defs sorted by name (deterministic request -> provider prompt caching).
- MCP Implementation.Version from debug.ReadBuildInfo.
- callMCP: text as is; resource_link -> "[resource: URI]"; embedded text
  resource -> its text; other content -> "[<kind> content omitted]".
- MCP command started as `bash -c <command>` (quotes, env vars, ~ work).
- Process groups: bash commands get Setsid (phase 3; was Setpgid) + Cancel
  kills -pgid (timeout and Ctrl+C kill the whole tree; keep WaitDelay as
  backstop). Setsid also drops the controlling terminal: sudo/ssh prompts fail
  at once instead of SIGTTIN-hanging until timeout. MCP subprocess gets
  Setpgid so terminal Ctrl+C does not reach it.
- MCP tool named "bash": warn on stderr, built-in wins.
- Ctrl+C: signal.NotifyContext per turn (in ask). During a turn it cancels the
  turn; at the prompt the default (exit) applies. runTool returns
  "interrupted" without running once ctx is done, so every tool call still
  gets a result and history stays valid.
- History: `-history` KB flag (default 200, 0 = unlimited), Agent.MaxHistory
  bytes. Before each request drop oldest whole turns (a turn starts at a user
  message) while JSON size > budget; never drop system prompt or current turn.

## Tasks
- [x] 1. testable run() + FlagSet; end-to-end test harness
- [x] 2. sort tool defs; version from build info
- [x] 3. non-text MCP content
- [x] 4. MCP via bash -c; Unix-only; process groups (bash + MCP)
- [x] 5. warn on MCP "bash" clash
- [x] 6. Ctrl+C cancels the turn
- [x] 7. history trimming
- [x] 8. README; verify: gofmt, vet, staticcheck, test -race, cross-build unix GOOSes

## Phase 3
- [x] 1. bash commands without a terminal (Setsid), test TestBashNoTerminal
