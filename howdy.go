// howdy runs commands in their own sessions and process groups (see
// bash.run), which only Unix has. It needs bash anyway.

//go:build unix

// Command howdy is a minimal terminal agent: a bash tool plus the tools of one
// MCP server, on any OpenAI-compatible chat completions API.
//
// Usage:
//
//	howdy [-system "..."] [-y] [-mcp URL|command] [-history KB] [initial prompt...]
//
// Environment:
//
//	LLM_BASE_URL  API base URL, e.g. https://openrouter.ai/api/v1,
//	              or http://localhost:8080/v1 for llama-server
//	LLM_API_KEY   API key (may be empty for local servers)
//	LLM_MODEL     model name
//	MCP           default for -mcp
//
// After the initial prompt, howdy reads further prompts from stdin, one per
// line. With stdin closed (< /dev/null) it exits after the first task.
// Ctrl+C during a turn stops the turn; at the prompt, it quits.
//
// # How it works
//
// howdy keeps one conversation with the model. Each prompt starts a turn: the
// conversation so far goes to the model together with the list of tools. If
// the model answers with tool calls, howdy runs them, appends their output to
// the conversation and asks again, round after round, until the model answers
// with text alone.
package main

import (
	"bufio"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"maps"
	"os"
	"os/exec"
	"os/signal"
	"runtime/debug"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("howdy: ")
	err := run(context.Background(), os.Args[1:], os.Getenv, os.Stdin, os.Stdout, os.Stderr)
	switch {
	case err == nil, errors.Is(err, flag.ErrHelp):
	case errors.Is(err, errBadFlags):
		os.Exit(2) // the flag package has already said what is wrong
	default:
		log.Fatal(err)
	}
}

// errBadFlags reports command-line flags that could not be parsed.
var errBadFlags = errors.New("bad flags")

// run is howdy itself: it reads the configuration, collects the tools and
// starts the chat. Arguments, environment and standard streams come in as
// parameters, so tests can run it whole. It returns errors instead of
// exiting, so deferred cleanup (closing the MCP session, which stops a
// subprocess server) always happens.
func run(ctx context.Context, args []string, getenv func(string) string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("howdy", flag.ContinueOnError)
	fs.SetOutput(stderr)
	system := fs.String("system", "You are a helpful agent. Use tools when useful. Be concise.",
		"system prompt: standing instructions sent with every request")
	var yes bool
	fs.BoolVar(&yes, "y", false, "auto-approve all bash commands (use only in a sandbox)")
	fs.BoolVar(&yes, "yes", false, "same as -y")
	mcpFlag := fs.String("mcp", getenv("MCP"),
		`MCP server: a URL ("http://localhost:3000/mcp") or a command ("npx -y some-server")`)
	historyKB := fs.Int("history", 200,
		"conversation limit in KB (200 KB is about 50k tokens): beyond it, the oldest turns are forgotten; 0 means no limit")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: howdy [flags] [initial prompt...]")
		fs.PrintDefaults()
		fmt.Fprintln(stderr, "\nenvironment: LLM_BASE_URL, LLM_MODEL (required), LLM_API_KEY, MCP")
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return errBadFlags
	}

	baseURL, model := getenv("LLM_BASE_URL"), getenv("LLM_MODEL")
	if baseURL == "" || model == "" {
		return errors.New("LLM_BASE_URL and LLM_MODEL must be set (see -h)")
	}

	// The chat and the bash tool's "run?" question both read stdin. They
	// share one buffered reader, so neither loses input the other buffered.
	in := bufio.NewReader(stdin)
	tools := map[string]Tool{}

	// 1. MCP tools: the server already provides name, description and schema.
	if *mcpFlag != "" {
		transport, err := mcpTransport(*mcpFlag)
		if err != nil {
			return err
		}
		client := mcp.NewClient(&mcp.Implementation{Name: "howdy", Version: version()}, nil)
		session, err := client.Connect(ctx, transport, nil)
		if err != nil {
			return fmt.Errorf("mcp: %w", err)
		}
		defer session.Close()
		if tools, err = mcpTools(ctx, session); err != nil {
			return fmt.Errorf("mcp: %w", err)
		}
		if _, ok := tools["bash"]; ok {
			log.Print("the MCP server's bash tool is hidden by howdy's own")
		}
	}

	// 2. Bash tool: we write the schema ourselves.
	tools["bash"] = bash{in: in, out: stdout, yes: yes, timeout: 2 * time.Minute}.tool()

	// 3. Chat: the initial prompt from the command line (if any), then stdin.
	llm := newLLMClient(baseURL, getenv("LLM_API_KEY"))
	agent := NewAgent(llm, model, *system, tools, stdout)
	agent.MaxHistory = *historyKB * 1000
	agent.Chat(ctx, in, strings.Join(fs.Args(), " "))
	return nil
}

// version is howdy's module version, e.g. "v0.2.0" when installed with
// go install, or "(devel)" for a local build.
func version() string {
	if bi, ok := debug.ReadBuildInfo(); ok && bi.Main.Version != "" {
		return bi.Main.Version
	}
	return "(devel)"
}

// newLLMClient returns a client for the OpenAI-compatible API at baseURL.
// Tests pass extra options, such as disabling retries.
func newLLMClient(baseURL, apiKey string, opts ...option.RequestOption) openai.Client {
	return openai.NewClient(append([]option.RequestOption{
		option.WithBaseURL(baseURL),
		option.WithAPIKey(apiKey),
		// openai-go refuses to send an API key over plain HTTP. This lets it
		// do so to localhost and loopback IPs only (llama-server, Ollama),
		// where the key never leaves the machine.
		option.WithUnsafeAllowHTTP(),
	}, opts...)...)
}

// ---------------------------------------------------------------------------
// The agent: one conversation and the loop that drives it.

// maxRounds caps the model -> tools round trips in one turn, so a model that
// keeps calling tools cannot run forever.
const maxRounds = 25

// An Agent holds one conversation with the model and the tools it may call.
type Agent struct {
	// MaxHistory caps the conversation sent to the model, in bytes of JSON,
	// so it fits the model's context window: beyond it, the oldest turns are
	// forgotten. 0 means no limit.
	MaxHistory int

	llm      openai.Client
	model    string
	tools    map[string]Tool
	defs     []openai.ChatCompletionToolUnionParam // tools as advertised to the model
	messages []openai.ChatCompletionMessageParamUnion
	out      io.Writer // where the model's text is printed
}

// NewAgent returns an agent whose conversation starts with the system prompt.
func NewAgent(llm openai.Client, model, system string, tools map[string]Tool, out io.Writer) *Agent {
	// Sorted, so every run sends the same request prefix: providers that
	// cache prompts (OpenRouter, llama-server) can then reuse the cache.
	var defs []openai.ChatCompletionToolUnionParam
	for _, name := range slices.Sorted(maps.Keys(tools)) {
		t := tools[name]
		defs = append(defs, openai.ChatCompletionFunctionTool(openai.FunctionDefinitionParam{
			Name:        name,
			Description: openai.String(t.Description),
			Parameters:  t.Schema,
		}))
	}
	return &Agent{
		llm:      llm,
		model:    model,
		tools:    tools,
		defs:     defs,
		messages: []openai.ChatCompletionMessageParamUnion{openai.SystemMessage(system)},
		out:      out,
	}
}

// Chat runs a turn for prompt, then one for each line read from in, until in
// is exhausted. Blank input is skipped. Errors are logged, and the chat goes on.
func (a *Agent) Chat(ctx context.Context, in *bufio.Reader, prompt string) {
	a.ask(ctx, prompt)
	for {
		fmt.Fprint(a.out, "\n> ")
		line, err := in.ReadString('\n')
		a.ask(ctx, line) // a last line without '\n' still counts
		if err != nil {
			return
		}
	}
}

// ask runs a turn for input unless it is blank, and logs a failed turn.
func (a *Agent) ask(ctx context.Context, input string) {
	input = strings.TrimSpace(input)
	if input == "" {
		return
	}
	// While the turn runs, Ctrl+C (SIGINT) cancels it instead of ending
	// howdy. At the prompt, Ctrl+C keeps its usual meaning: quit.
	ctx, stop := signal.NotifyContext(ctx, os.Interrupt)
	defer stop()
	if err := a.Turn(ctx, input); err != nil {
		if ctx.Err() != nil {
			err = errors.New("interrupted")
		}
		log.Println(err)
	}
}

// Turn sends input to the model and runs the tools it asks for, round after
// round, until it answers without calling a tool. The text of each reply is
// printed, including any the model sends along with tool calls.
func (a *Agent) Turn(ctx context.Context, input string) error {
	a.messages = append(a.messages, openai.UserMessage(input))

	for range maxRounds {
		a.trimHistory()
		resp, err := a.llm.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
			Model:    openai.ChatModel(a.model),
			Messages: a.messages,
			Tools:    a.defs,
		})
		if err != nil {
			return fmt.Errorf("llm: %w", err)
		}
		if len(resp.Choices) == 0 {
			return errors.New("llm: response has no choices")
		}
		msg := resp.Choices[0].Message
		// The model's reply, tool calls included, joins the conversation:
		// each tool result below must follow the call it answers.
		a.messages = append(a.messages, msg.ToParam())
		if msg.Content != "" {
			fmt.Fprintln(a.out, msg.Content)
		}
		if len(msg.ToolCalls) == 0 {
			return nil
		}
		for _, call := range msg.ToolCalls {
			out := a.runTool(ctx, call.Function.Name, call.Function.Arguments)
			a.messages = append(a.messages, openai.ToolMessage(out, call.ID))
		}
	}
	return fmt.Errorf("stopped after %d tool rounds without a final answer", maxRounds)
}

// trimHistory forgets the oldest turns while the conversation is larger than
// a.MaxHistory. It keeps the system prompt and the current turn, and drops
// whole turns only: the API rejects a tool result without its tool call.
func (a *Agent) trimHistory() {
	if a.MaxHistory <= 0 {
		return
	}
	size := 0
	sizes := make([]int, len(a.messages))
	var turns []int // where each turn starts: at its user message
	for i, m := range a.messages {
		b, _ := json.Marshal(m) // an error here would also fail the request itself
		sizes[i] = len(b)
		size += len(b)
		if m.OfUser != nil {
			turns = append(turns, i)
		}
	}
	// a.messages[1:end] is what will be forgotten. turns[n] is the start of
	// the turn after the n oldest; the last turn is the current one.
	end, n := 1, 0
	for n+1 < len(turns) && size > a.MaxHistory {
		n++
		for _, s := range sizes[end:turns[n]] {
			size -= s
		}
		end = turns[n]
	}
	if n > 0 {
		a.messages = slices.Delete(a.messages, 1, end)
		log.Printf("forgot the %d oldest turns to stay within -history", n)
	}
}

// runTool runs one tool call and returns what the model gets back. Problems,
// such as a tool that does not exist, are reported to the model as text, so
// it can correct itself.
func (a *Agent) runTool(ctx context.Context, name, args string) string {
	if ctx.Err() != nil {
		// Interrupted: run nothing more, but answer every call, as the
		// API requires.
		return "interrupted by the user"
	}
	t, ok := a.tools[name]
	if !ok {
		return "unknown tool: " + name
	}
	args = cmp.Or(args, "{}") // some models send "" for no-arg tools
	return clip(t.Run(ctx, json.RawMessage(args)))
}

// clip keeps tool output from flooding the context window (~4k tokens).
func clip(s string) string {
	const limit = 16_000
	if len(s) <= limit {
		return s
	}
	// The cut may split a multi-byte character; drop the broken bytes.
	return strings.ToValidUTF8(s[:limit], "") + "\n...[truncated]"
}

// ---------------------------------------------------------------------------
// Tools: what the model may call.

// A Tool is what the model sees (description and JSON Schema; the name is its
// key in the agent's tool map) plus the function that runs it. Run returns
// text for the model, errors included, rather than a Go error: a failed tool
// call is information for the model, not a reason to stop.
type Tool struct {
	Description string
	Schema      map[string]any
	Run         func(ctx context.Context, args json.RawMessage) string
}

// bash runs commands the model asks for with bash -c.
type bash struct {
	in      *bufio.Reader // the user's answers to "run?"
	out     io.Writer     // where each command and the "run?" question are shown
	yes     bool          // run without asking
	timeout time.Duration // limit per command
}

// tool describes bash to the model.
func (b bash) tool() Tool {
	return Tool{
		Description: "Run a command with bash -c. Returns combined stdout/stderr.",
		Schema: map[string]any{
			"type":       "object",
			"properties": map[string]any{"command": map[string]any{"type": "string"}},
			"required":   []string{"command"},
		},
		Run: b.run,
	}
}

// run shows the command, asks the user unless b.yes is set, and runs it.
func (b bash) run(ctx context.Context, args json.RawMessage) string {
	var a struct {
		Command string `json:"command"`
	}
	if err := json.Unmarshal(args, &a); err != nil {
		return "bad arguments: " + err.Error()
	}
	fmt.Fprintf(b.out, "$ %s\n", a.Command)
	if !b.yes {
		// Reading stdin cannot be cancelled, so Ctrl+C at this question
		// takes effect only once the user presses Enter.
		fmt.Fprint(b.out, "run? [y/N] ")
		if answer, _ := b.in.ReadString('\n'); strings.TrimSpace(answer) != "y" {
			return "user denied the command"
		}
	}

	ctx, cancel := context.WithTimeout(ctx, b.timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "bash", "-c", a.Command)
	// The command runs in a session of its own (setsid), which does two
	// things:
	//   - It has no controlling terminal, so a program that wants to prompt
	//     there (sudo, ssh, git asking for a password) fails at once with an
	//     error the model can read. With the terminal it would be stopped
	//     (SIGTTIN) and hang until the timeout.
	//   - It leads a process group of its own, so when ctx ends (timeout or
	//     Ctrl+C) the whole group is killed: bash and everything it started.
	//     Killing bash alone would leave its children running.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }
	// A child that left the group (setsid) can still hold the output pipe
	// open; WaitDelay stops CombinedOutput from waiting for it.
	cmd.WaitDelay = time.Second
	out, err := cmd.CombinedOutput()
	switch {
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return fmt.Sprintf("%s\n[timed out after %v]", out, b.timeout)
	case ctx.Err() != nil:
		return fmt.Sprintf("%s\n[interrupted by the user]", out)
	case err != nil:
		return fmt.Sprintf("%s\n[%v]", out, err) // e.g. "[exit status 1]"
	}
	return string(out)
}

// mcpTransport returns how to reach an MCP server: over HTTP if target is a
// URL, otherwise by starting target as a command and talking to it on stdio.
func mcpTransport(target string) (mcp.Transport, error) {
	if strings.HasPrefix(target, "http://") || strings.HasPrefix(target, "https://") {
		return &mcp.StreamableClientTransport{Endpoint: target}, nil
	}
	if strings.TrimSpace(target) == "" {
		return nil, errors.New("mcp: empty server command")
	}
	// bash parses the command as a terminal would: quotes, $VARS and ~ work.
	cmd := exec.Command("bash", "-c", target)
	// Its own process group keeps Ctrl+C in the terminal, meant to stop the
	// current turn, from reaching the server too.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	return &mcp.CommandTransport{Command: cmd}, nil
}

// mcpTools returns the tools an MCP server offers, keyed by name. Running one
// calls it on the server through s.
func mcpTools(ctx context.Context, s *mcp.ClientSession) (map[string]Tool, error) {
	tools := map[string]Tool{}
	for t, err := range s.Tools(ctx, nil) {
		if err != nil {
			return nil, err
		}
		// The SDK types InputSchema as any; the model needs a JSON object.
		var schema map[string]any
		b, err := json.Marshal(t.InputSchema)
		if err == nil {
			err = json.Unmarshal(b, &schema)
		}
		if err != nil {
			return nil, fmt.Errorf("tool %s: input schema: %w", t.Name, err)
		}
		tools[t.Name] = Tool{t.Description, schema, func(ctx context.Context, args json.RawMessage) string {
			return callMCP(ctx, s, t.Name, args)
		}}
	}
	return tools, nil
}

// callMCP calls a tool on the MCP server and returns its content as text. A
// failed call is marked with "error: " so the model can tell.
func callMCP(ctx context.Context, s *mcp.ClientSession, name string, args json.RawMessage) string {
	res, err := s.CallTool(ctx, &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		return "error: " + err.Error()
	}
	var sb strings.Builder
	if res.IsError {
		sb.WriteString("error: ")
	}
	for _, c := range res.Content {
		sb.WriteString(contentText(c))
		sb.WriteString("\n")
	}
	return sb.String()
}

// contentText turns one piece of MCP tool output into text for the model.
// howdy passes on text only; for anything else, such as an image, the model
// at least learns what it did not get.
func contentText(c mcp.Content) string {
	switch c := c.(type) {
	case *mcp.TextContent:
		return c.Text
	case *mcp.EmbeddedResource:
		if c.Resource != nil && c.Resource.Text != "" {
			return c.Resource.Text
		}
		return "[binary resource omitted]"
	case *mcp.ResourceLink:
		return "[resource link: " + c.URI + "]"
	case *mcp.ImageContent:
		return "[image omitted]"
	case *mcp.AudioContent:
		return "[audio omitted]"
	}
	return fmt.Sprintf("[%T omitted]", c)
}
