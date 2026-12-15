# howdy

A minimal terminal agent: a bash tool plus the tools of one
[MCP](https://modelcontextprotocol.io) server, on any OpenAI-compatible chat
completions API (OpenRouter, llama-server, OpenAI, …).

## Install

```sh
go install github.com/banovic/howdy@latest
```

Requires Go 1.27.3 or later, a Unix system (Linux, macOS, BSD, …), and `bash`
on `PATH`.

## Configure

| Variable       | Required | Example                                                        |
|----------------|----------|----------------------------------------------------------------|
| `LLM_BASE_URL` | yes      | `https://openrouter.ai/api/v1`, `http://localhost:8080/v1`      |
| `LLM_MODEL`    | yes      | `qwen/qwen3-coder`                                             |
| `LLM_API_KEY`  | no       | empty for local servers                                        |
| `MCP`          | no       | default for `-mcp`                                             |

When `LLM_API_KEY` is set, `LLM_BASE_URL` must use `https://`, except for
`localhost` and loopback IPs: the key is never sent over plain HTTP to another
machine.

## Use

```sh
howdy [-system "..."] [-y] [-mcp URL|command] [-history KB] [initial prompt...]
```

```sh
howdy "what is using port 8080?"                  # then keep chatting at the > prompt
howdy -mcp http://localhost:3000/mcp              # MCP server already running
howdy -mcp 'npx -y @modelcontextprotocol/server-filesystem "$HOME/My Docs"'  # started as a subprocess
howdy -y "run the tests" < /dev/null              # one task, no prompts, then exit
```

An `-mcp` command is run with `bash -c`, so quotes, `$VARS` and `~` work as in
a terminal.

Before each bash command, howdy shows it and asks `run? [y/N]`. `-y` skips
the question: use it only in a sandbox. Each command times out after 2 minutes;
then the command and everything it started are killed. Tool output is clipped
to 16 KB before it goes to the model.

Commands run without a terminal, so a program that prompts there (`sudo`, or
`ssh` and `git` asking for a password) fails at once with an error instead of
hanging until the timeout.

Ctrl+C during a turn stops it (a running command is killed) and returns to
the `>` prompt; at the prompt, Ctrl+C quits.

The conversation is kept under `-history` KB (default 200, about 50k tokens):
beyond it, the oldest turns are forgotten. Lower it for models with a small
context window; `-history 0` turns the limit off.

## Develop

```sh
make test    # go test -race ./...
make lint    # go vet + staticcheck
make build
```
