//go:build unix

package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/openai/openai-go/v4/option"
)

// TestMain lets the test binary double as a stdio MCP server: TestRun starts
// it as howdy's MCP subprocess.
func TestMain(m *testing.M) {
	if os.Getenv("HOWDY_TEST_MCP_SERVER") != "" {
		if err := newTestMCPServer().Run(context.Background(), &mcp.StdioTransport{}); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// captureLog collects what the standard logger writes during the test.
func captureLog(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	log.SetOutput(&buf)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })
	return &buf
}

// ---------------------------------------------------------------------------
// A fake model: an OpenAI-compatible server that replies from a script.

// chatRequest is the part of a chat completions request the tests check.
type chatRequest struct {
	Model    string `json:"model"`
	Messages []struct {
		Role       string `json:"role"`
		Content    any    `json:"content"`
		ToolCallID string `json:"tool_call_id"`
	} `json:"messages"`
	Tools []struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	} `json:"tools"`
}

// messages returns the request's messages as "role: content" lines, with the
// call ID for tool results ("tool c1: content").
func (r chatRequest) messages() []string {
	var lines []string
	for _, m := range r.Messages {
		role := m.Role
		if m.ToolCallID != "" {
			role += " " + m.ToolCallID
		}
		content := ""
		if m.Content != nil {
			content = fmt.Sprint(m.Content)
		}
		lines = append(lines, role+": "+content)
	}
	return lines
}

// toolNames returns the names of the tools offered in the request, in order.
func (r chatRequest) toolNames() []string {
	var names []string
	for _, t := range r.Tools {
		names = append(names, t.Function.Name)
	}
	return names
}

// fakeLLM is an OpenAI-compatible chat completions server. The n-th request
// gets replies[n] as its message, and the last reply repeats; a nil reply
// means a response with no choices.
type fakeLLM struct {
	replies []map[string]any

	mu   sync.Mutex
	reqs []chatRequest
}

func (f *fakeLLM) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	f.mu.Lock()
	f.reqs = append(f.reqs, req)
	reply := f.replies[min(len(f.reqs), len(f.replies))-1]
	f.mu.Unlock()

	choices := []any{}
	if reply != nil {
		choices = append(choices, map[string]any{"index": 0, "finish_reason": "stop", "message": reply})
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{
		"id": "test", "object": "chat.completion", "created": 0, "model": req.Model, "choices": choices,
	})
}

func (f *fakeLLM) requests() []chatRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.reqs)
}

// answer is a model reply with text only.
func answer(content string) map[string]any {
	return map[string]any{"role": "assistant", "content": content}
}

type toolCall struct{ id, name, args string }

// callTools is a model reply that calls tools.
func callTools(content string, calls ...toolCall) map[string]any {
	var tcs []map[string]any
	for _, c := range calls {
		tcs = append(tcs, map[string]any{
			"id": c.id, "type": "function",
			"function": map[string]any{"name": c.name, "arguments": c.args},
		})
	}
	return map[string]any{"role": "assistant", "content": content, "tool_calls": tcs}
}

// newTestAgent returns an agent talking to a fakeLLM with the given replies,
// the fakeLLM, and the agent's output. Like the real client, it sends an API
// key over plain HTTP to a loopback address.
func newTestAgent(t *testing.T, tools map[string]Tool, replies ...map[string]any) (*Agent, *fakeLLM, *bytes.Buffer) {
	t.Helper()
	llm := &fakeLLM{replies: replies}
	srv := httptest.NewServer(llm)
	t.Cleanup(srv.Close)
	client := newLLMClient(srv.URL, "test-key", option.WithMaxRetries(0))
	var out bytes.Buffer
	return NewAgent(client, "test-model", "be brief", tools, &out), llm, &out
}

// echoTool returns a tool that replies "ran <args>" and records its args.
func echoTool(got *[]string) Tool {
	return Tool{
		Description: "Echo the arguments.",
		Schema:      map[string]any{"type": "object"},
		Run: func(_ context.Context, args json.RawMessage) string {
			*got = append(*got, string(args))
			return "ran " + string(args)
		},
	}
}

// ---------------------------------------------------------------------------
// The agent.

func TestTurnAnswer(t *testing.T) {
	var args []string
	tools := map[string]Tool{"echo": echoTool(&args), "zulu": echoTool(&args), "alpha": echoTool(&args)}
	a, llm, out := newTestAgent(t, tools, answer("hello"))

	if err := a.Turn(t.Context(), "hi"); err != nil {
		t.Fatal(err)
	}

	if got := out.String(); got != "hello\n" {
		t.Errorf("output = %q, want %q", got, "hello\n")
	}
	reqs := llm.requests()
	if len(reqs) != 1 {
		t.Fatalf("got %d requests, want 1", len(reqs))
	}
	if reqs[0].Model != "test-model" {
		t.Errorf("model = %q, want %q", reqs[0].Model, "test-model")
	}
	if got, want := reqs[0].messages(), []string{"system: be brief", "user: hi"}; !slices.Equal(got, want) {
		t.Errorf("messages = %q, want %q", got, want)
	}
	if got, want := reqs[0].toolNames(), []string{"alpha", "echo", "zulu"}; !slices.Equal(got, want) {
		t.Errorf("tools = %q, want %q (sorted)", got, want)
	}
	if len(args) != 0 {
		t.Errorf("echo ran with %q, want no calls", args)
	}
}

func TestTurnRunsTools(t *testing.T) {
	var args []string
	a, llm, out := newTestAgent(t, map[string]Tool{"echo": echoTool(&args)},
		callTools("Let me check.",
			toolCall{"c1", "echo", `{"x":1}`},
			toolCall{"c2", "echo", ""}, // no-arg call as some models send it
			toolCall{"c3", "nope", "{}"},
		),
		answer("done"),
	)

	if err := a.Turn(t.Context(), "go"); err != nil {
		t.Fatal(err)
	}

	if got, want := out.String(), "Let me check.\ndone\n"; got != want {
		t.Errorf("output = %q, want %q", got, want)
	}
	if want := []string{`{"x":1}`, `{}`}; !slices.Equal(args, want) {
		t.Errorf("echo args = %q, want %q", args, want)
	}
	reqs := llm.requests()
	if len(reqs) != 2 {
		t.Fatalf("got %d requests, want 2", len(reqs))
	}
	want := []string{
		"system: be brief",
		"user: go",
		"assistant: Let me check.",
		`tool c1: ran {"x":1}`,
		"tool c2: ran {}",
		"tool c3: unknown tool: nope",
	}
	if got := reqs[1].messages(); !slices.Equal(got, want) {
		t.Errorf("messages =\n%q\nwant\n%q", got, want)
	}
}

func TestTurnClipsToolOutput(t *testing.T) {
	big := Tool{Run: func(context.Context, json.RawMessage) string { return strings.Repeat("a", 20_000) }}
	a, llm, _ := newTestAgent(t, map[string]Tool{"big": big},
		callTools("", toolCall{"c1", "big", "{}"}),
		answer("done"),
	)

	if err := a.Turn(t.Context(), "go"); err != nil {
		t.Fatal(err)
	}

	msgs := llm.requests()[1].messages()
	if got := msgs[len(msgs)-1]; !strings.HasSuffix(got, "...[truncated]") || len(got) > 16_100 {
		t.Errorf("tool message is %d bytes ending %q, want it clipped", len(got), got[len(got)-20:])
	}
}

func TestTurnErrors(t *testing.T) {
	var args []string
	tests := []struct {
		name     string
		reply    map[string]any
		wantErr  string
		wantReqs int
	}{
		{"no choices", nil, "no choices", 1},
		{"tool calls never end", callTools("", toolCall{"c1", "echo", "{}"}), "25 tool rounds", maxRounds},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, llm, _ := newTestAgent(t, map[string]Tool{"echo": echoTool(&args)}, tt.reply)

			err := a.Turn(t.Context(), "go")

			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("err = %v, want it to contain %q", err, tt.wantErr)
			}
			if got := len(llm.requests()); got != tt.wantReqs {
				t.Errorf("got %d requests, want %d", got, tt.wantReqs)
			}
		})
	}
}

func TestTurnLLMUnreachable(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	srv.Close() // nothing listens at srv.URL now
	a := NewAgent(newLLMClient(srv.URL, "", option.WithMaxRetries(0)), "m", "s", nil, io.Discard)

	if err := a.Turn(t.Context(), "hi"); err == nil || !strings.HasPrefix(err.Error(), "llm: ") {
		t.Errorf("err = %v, want an llm error", err)
	}
}

func TestTrimHistory(t *testing.T) {
	// Each turn is ~1 KB: a short question and a 1000-byte answer.
	tests := []struct {
		name       string
		maxHistory int
		want       []string // user messages in the last request
	}{
		{"no limit", 0, []string{"one", "two", "three", "four"}},
		{"forgets oldest turns", 2500, []string{"two", "three", "four"}},
		{"keeps current turn", 1, []string{"four"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, llm, _ := newTestAgent(t, nil, answer(strings.Repeat("x", 1000)))
			a.MaxHistory = tt.maxHistory
			captureLog(t)

			for _, input := range []string{"one", "two", "three", "four"} {
				if err := a.Turn(t.Context(), input); err != nil {
					t.Fatal(err)
				}
			}

			reqs := llm.requests()
			last := reqs[len(reqs)-1]
			var users []string
			for _, m := range last.Messages {
				if m.Role == "user" {
					users = append(users, fmt.Sprint(m.Content))
				}
			}
			if !slices.Equal(users, tt.want) {
				t.Errorf("user messages = %q, want %q", users, tt.want)
			}
			msgs := last.messages()
			if msgs[0] != "system: be brief" || !strings.HasPrefix(msgs[1], "user: ") {
				t.Errorf("messages start %q, want the system prompt, then a user message", msgs[:2])
			}
		})
	}
}

func TestChat(t *testing.T) {
	tests := []struct {
		name   string
		prompt string
		input  string
		want   []string // user messages sent, in order
	}{
		{"prompt then lines", "first", "second\nthird\n", []string{"first", "second", "third"}},
		{"blank input skipped", "  ", "\n \t\nonly\n\n", []string{"only"}},
		{"last line without newline", "", "one\ntwo", []string{"one", "two"}},
		{"nothing to do", "", "", nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, llm, _ := newTestAgent(t, nil, answer("ok"))

			a.Chat(t.Context(), bufio.NewReader(strings.NewReader(tt.input)), tt.prompt)

			var got []string
			for _, req := range llm.requests() {
				msgs := req.Messages
				got = append(got, fmt.Sprint(msgs[len(msgs)-1].Content))
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("user messages = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestChatBashConfirmation checks that the bash tool's "run?" question reads
// the user's answer from the same input as the chat itself.
func TestChatBashConfirmation(t *testing.T) {
	requireBash(t)
	in := bufio.NewReader(strings.NewReader("y\n"))
	sh := bash{in: in, out: io.Discard, timeout: 10 * time.Second}
	a, llm, _ := newTestAgent(t, map[string]Tool{"bash": sh.tool()},
		callTools("", toolCall{"c1", "bash", `{"command":"echo hi"}`}),
		answer("done"),
	)

	a.Chat(t.Context(), in, "say hi")

	reqs := llm.requests()
	if len(reqs) != 2 {
		t.Fatalf("got %d requests, want 2", len(reqs))
	}
	msgs := reqs[1].messages()
	if got, want := msgs[len(msgs)-1], "tool c1: hi\n"; got != want {
		t.Errorf("tool message = %q, want %q", got, want)
	}
}

// TestChatInterrupt presses Ctrl+C (sends SIGINT) during a turn: the turn
// stops, the tool calls left are answered but not run, and the chat goes on.
func TestChatInterrupt(t *testing.T) {
	var ran []string
	tools := map[string]Tool{
		"interrupt": {Run: func(ctx context.Context, _ json.RawMessage) string {
			syscall.Kill(os.Getpid(), syscall.SIGINT)
			select {
			case <-ctx.Done():
				return "stopped"
			case <-time.After(5 * time.Second):
				return "not stopped"
			}
		}},
		"echo": echoTool(&ran),
	}
	a, llm, _ := newTestAgent(t, tools,
		callTools("", toolCall{"c1", "interrupt", "{}"}, toolCall{"c2", "echo", "{}"}),
		answer("back"),
	)
	logs := captureLog(t)

	a.Chat(t.Context(), bufio.NewReader(strings.NewReader("next\n")), "go")

	if len(ran) != 0 {
		t.Errorf("echo ran after the interrupt")
	}
	reqs := llm.requests() // one for the interrupted turn, one for "next"
	if len(reqs) != 2 {
		t.Fatalf("got %d requests, want 2", len(reqs))
	}
	msgs := reqs[1].messages()
	want := []string{"tool c1: stopped", "tool c2: interrupted by the user", "user: next"}
	if got := msgs[len(msgs)-3:]; !slices.Equal(got, want) {
		t.Errorf("messages end with\n%q\nwant\n%q", got, want)
	}
	if !strings.Contains(logs.String(), "interrupted") {
		t.Errorf("log = %q, want it to say the turn was interrupted", logs.String())
	}
}

func TestClip(t *testing.T) {
	const suffix = "\n...[truncated]"
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"empty", "", ""},
		{"short", "hello", "hello"},
		{"at limit", strings.Repeat("a", 16_000), strings.Repeat("a", 16_000)},
		{"over limit", strings.Repeat("a", 16_001), strings.Repeat("a", 16_000) + suffix},
		// "é" is 2 bytes; the cut at 16000 falls inside the last one, which is dropped.
		{"cut inside rune", strings.Repeat("a", 15_999) + "éé", strings.Repeat("a", 15_999) + suffix},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := clip(tt.in)
			if got != tt.want {
				t.Errorf("clip() = %d bytes ending %q, want %d bytes", len(got), got[max(0, len(got)-20):], len(tt.want))
			}
			if !utf8.ValidString(got) {
				t.Error("clip() returned invalid UTF-8")
			}
		})
	}
}

// ---------------------------------------------------------------------------
// The bash tool.

func requireBash(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not found")
	}
}

func TestBash(t *testing.T) {
	requireBash(t)
	tests := []struct {
		name    string
		yes     bool
		answer  string // what the user types at "run?"
		command string
		want    string // returned to the model
		wantOut string // shown to the user
	}{
		{"auto-approved", true, "", "echo hi", "hi\n", "$ echo hi\n"},
		{"user approves", false, "y\n", "echo hi", "hi\n", "$ echo hi\nrun? [y/N] "},
		{"user approves with spaces", false, " y \n", "echo hi", "hi\n", "$ echo hi\nrun? [y/N] "},
		{"user denies", false, "n\n", "echo hi", "user denied the command", "$ echo hi\nrun? [y/N] "},
		{"user just presses enter", false, "\n", "echo hi", "user denied the command", "$ echo hi\nrun? [y/N] "},
		{"no input left", false, "", "echo hi", "user denied the command", "$ echo hi\nrun? [y/N] "},
		{"stderr and exit status", true, "", "echo oops >&2; exit 3", "oops\n\n[exit status 3]", "$ echo oops >&2; exit 3\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			b := bash{
				in:      bufio.NewReader(strings.NewReader(tt.answer)),
				out:     &out,
				yes:     tt.yes,
				timeout: 10 * time.Second,
			}
			args, _ := json.Marshal(map[string]string{"command": tt.command})

			if got := b.run(t.Context(), args); got != tt.want {
				t.Errorf("run() = %q, want %q", got, tt.want)
			}
			if got := out.String(); got != tt.wantOut {
				t.Errorf("shown to user: %q, want %q", got, tt.wantOut)
			}
		})
	}
}

func TestBashBadArguments(t *testing.T) {
	b := bash{out: io.Discard, yes: true, timeout: time.Second}
	for _, args := range []string{`{"command": 1}`, `not json`} {
		if got := b.run(t.Context(), json.RawMessage(args)); !strings.HasPrefix(got, "bad arguments: ") {
			t.Errorf("run(%s) = %q, want bad arguments", args, got)
		}
	}
}

// TestBashTimeout runs a command that outlives its timeout and starts a
// background child: both must die with bash, and run must return promptly.
func TestBashTimeout(t *testing.T) {
	requireBash(t)
	survivor := filepath.Join(t.TempDir(), "survivor")
	b := bash{out: io.Discard, yes: true, timeout: 100 * time.Millisecond}
	// Unless it is killed too, the background child creates survivor.
	command := fmt.Sprintf(`echo started; (sleep 1; touch %q) & sleep 10; echo never`, survivor)
	args, _ := json.Marshal(map[string]string{"command": command})

	start := time.Now()
	got := b.run(t.Context(), args)

	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Errorf("run() took %v, want it to stop soon after the timeout", elapsed)
	}
	if want := "started\n\n[timed out after 100ms]"; got != want {
		t.Errorf("run() = %q, want %q", got, want)
	}
	time.Sleep(1500 * time.Millisecond) // past the moment the child would touch survivor
	if _, err := os.Stat(survivor); err == nil {
		t.Error("the command's background child survived the timeout")
	}
}

func TestBashInterrupted(t *testing.T) {
	requireBash(t)
	b := bash{out: io.Discard, yes: true, timeout: time.Minute}
	ctx, cancel := context.WithCancel(t.Context())
	time.AfterFunc(100*time.Millisecond, cancel) // as Ctrl+C does

	start := time.Now()
	got := b.run(ctx, json.RawMessage(`{"command":"echo started; sleep 10"}`))

	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Errorf("run() took %v, want it to stop soon after the interrupt", elapsed)
	}
	if want := "started\n\n[interrupted by the user]"; got != want {
		t.Errorf("run() = %q, want %q", got, want)
	}
}

// TestBashNoTerminal checks that commands run in a session of their own,
// without a controlling terminal: a program that prompts there (sudo) must
// fail at once rather than hang until the timeout.
func TestBashNoTerminal(t *testing.T) {
	requireBash(t)
	b := bash{out: io.Discard, yes: true, timeout: 10 * time.Second}
	run := func(command string) string {
		args, _ := json.Marshal(map[string]string{"command": command})
		return b.run(t.Context(), args)
	}

	// Opening /dev/tty works only with a controlling terminal. (This tells
	// the cases apart only when the tests themselves run in a terminal.)
	if got := run(`: < /dev/tty && echo terminal || echo none`); !strings.HasSuffix(got, "none\n") {
		t.Errorf("opening /dev/tty: %q, want it to fail", got)
	}

	// On Linux, field 6 of /proc/PID/stat is the session ID, which equals
	// bash's PID only if bash leads its own session. This works without a
	// terminal too.
	if _, err := os.Stat("/proc/self/stat"); err != nil {
		t.Skip("no /proc/self/stat")
	}
	if got := run(`[ "$(cut -d' ' -f6 /proc/$$/stat)" = "$$" ] && echo leader || echo member`); got != "leader\n" {
		t.Errorf("session check: %q, want bash to lead its own session", got)
	}
}

// ---------------------------------------------------------------------------
// MCP tools, against a test MCP server.

func TestMCPTransport(t *testing.T) {
	for _, url := range []string{"http://localhost:3000/mcp", "https://example.com/mcp"} {
		tr, err := mcpTransport(url)
		if err != nil {
			t.Fatalf("mcpTransport(%q): %v", url, err)
		}
		if st, ok := tr.(*mcp.StreamableClientTransport); !ok || st.Endpoint != url {
			t.Errorf("mcpTransport(%q) = %#v, want streamable HTTP to that URL", url, tr)
		}
	}

	const command = `server --root "My Docs"`
	tr, err := mcpTransport(command)
	if err != nil {
		t.Fatal(err)
	}
	ct, ok := tr.(*mcp.CommandTransport)
	if want := []string{"bash", "-c", command}; !ok || !slices.Equal(ct.Command.Args, want) {
		t.Fatalf("mcpTransport(command) = %#v, want a command transport running %q", tr, want)
	}
	if attr := ct.Command.SysProcAttr; attr == nil || !attr.Setpgid {
		t.Error("MCP server command does not get its own process group")
	}

	if _, err := mcpTransport("   "); err == nil {
		t.Error("mcpTransport(blank) succeeded, want an error")
	}
}

type greetArgs struct {
	Name string `json:"name"`
}

func textResult(s string) *mcp.CallToolResult {
	return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: s}}}
}

// newTestMCPServer returns an MCP server with four tools: greet; fail, which
// always fails; argv, which returns the server's command-line arguments; and
// bash, whose name clashes with howdy's own tool.
func newTestMCPServer() *mcp.Server {
	server := mcp.NewServer(&mcp.Implementation{Name: "test"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "greet", Description: "Greet someone."},
		func(_ context.Context, _ *mcp.CallToolRequest, in greetArgs) (*mcp.CallToolResult, any, error) {
			return textResult("hello " + in.Name), nil, nil
		})
	mcp.AddTool(server, &mcp.Tool{Name: "fail", Description: "Always fails."},
		func(context.Context, *mcp.CallToolRequest, struct{}) (*mcp.CallToolResult, any, error) {
			return nil, nil, errors.New("boom")
		})
	mcp.AddTool(server, &mcp.Tool{Name: "argv", Description: "The server's arguments."},
		func(context.Context, *mcp.CallToolRequest, struct{}) (*mcp.CallToolResult, any, error) {
			b, err := json.Marshal(os.Args[1:])
			return textResult(string(b)), nil, err
		})
	mcp.AddTool(server, &mcp.Tool{Name: "bash", Description: "Not howdy's bash."},
		func(context.Context, *mcp.CallToolRequest, struct{}) (*mcp.CallToolResult, any, error) {
			return textResult("the server's bash"), nil, nil
		})
	return server
}

// newMCPSession returns a client session with the test MCP server, in memory.
func newMCPSession(t *testing.T) *mcp.ClientSession {
	t.Helper()
	serverTransport, clientTransport := mcp.NewInMemoryTransports()
	if _, err := newTestMCPServer().Connect(t.Context(), serverTransport, nil); err != nil {
		t.Fatal(err)
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "howdy-test"}, nil)
	session, err := client.Connect(t.Context(), clientTransport, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { session.Close() })
	return session
}

func TestMCPTools(t *testing.T) {
	tools, err := mcpTools(t.Context(), newMCPSession(t))
	if err != nil {
		t.Fatal(err)
	}

	if got, want := slices.Sorted(maps.Keys(tools)), []string{"argv", "bash", "fail", "greet"}; !slices.Equal(got, want) {
		t.Fatalf("tools = %q, want %q", got, want)
	}
	greet := tools["greet"]
	if greet.Description != "Greet someone." {
		t.Errorf("description = %q", greet.Description)
	}
	props, _ := greet.Schema["properties"].(map[string]any)
	if greet.Schema["type"] != "object" || props["name"] == nil {
		t.Errorf("schema = %v, want an object with a name property", greet.Schema)
	}

	tests := []struct {
		tool, args string
		want       string // prefix of the result
	}{
		{"greet", `{"name":"Ada"}`, "hello Ada\n"},
		{"greet", `{"name":1}`, "error: "}, // rejected by the input schema
		{"fail", `{}`, "error: boom"},
	}
	for _, tt := range tests {
		if got := tools[tt.tool].Run(t.Context(), json.RawMessage(tt.args)); !strings.HasPrefix(got, tt.want) {
			t.Errorf("%s(%s) = %q, want prefix %q", tt.tool, tt.args, got, tt.want)
		}
	}
}

func TestCallMCPUnknownTool(t *testing.T) {
	got := callMCP(t.Context(), newMCPSession(t), "nope", json.RawMessage(`{}`))
	if !strings.HasPrefix(got, "error: ") {
		t.Errorf("callMCP(nope) = %q, want an error", got)
	}
}

func TestContentText(t *testing.T) {
	tests := []struct {
		in   mcp.Content
		want string
	}{
		{&mcp.TextContent{Text: "hi"}, "hi"},
		{&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{URI: "file:///a.txt", Text: "file text"}}, "file text"},
		{&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{URI: "file:///a.png", Blob: []byte{1}}}, "[binary resource omitted]"},
		{&mcp.ResourceLink{URI: "file:///b.txt"}, "[resource link: file:///b.txt]"},
		{&mcp.ImageContent{MIMEType: "image/png", Data: []byte{1}}, "[image omitted]"},
		{&mcp.AudioContent{MIMEType: "audio/wav", Data: []byte{1}}, "[audio omitted]"},
		// Not valid in a tool result, but a server could send it anyway.
		//lint:ignore SA1019 any content type howdy does not handle will do
		{&mcp.ToolUseContent{Name: "x"}, "[*mcp.ToolUseContent omitted]"},
	}
	for _, tt := range tests {
		if got := contentText(tt.in); got != tt.want {
			t.Errorf("contentText(%T) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

// ---------------------------------------------------------------------------
// The whole program.

// TestRun runs howdy against a fake model, with the test binary as its MCP
// server, started from a command line that bash must parse.
func TestRun(t *testing.T) {
	requireBash(t)
	llm := &fakeLLM{replies: []map[string]any{
		callTools("",
			toolCall{"c1", "argv", "{}"},
			toolCall{"c2", "bash", `{"command":"echo from howdy"}`},
		),
		answer("all done"),
	}}
	srv := httptest.NewServer(llm)
	t.Cleanup(srv.Close)
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOWDY_TEST_WORD", "expanded") // the MCP subprocess inherits it
	env := map[string]string{
		"LLM_BASE_URL": srv.URL,
		"LLM_MODEL":    "test-model",
		"LLM_API_KEY":  "test-key",
		"MCP":          fmt.Sprintf(`HOWDY_TEST_MCP_SERVER=1 %q 'two words' "$HOWDY_TEST_WORD"`, self),
	}
	logs := captureLog(t)
	var stdout, stderr bytes.Buffer

	err = run(t.Context(), []string{"-y", "hello", "there"}, func(k string) string { return env[k] },
		strings.NewReader(""), &stdout, &stderr)

	if err != nil {
		t.Fatal(err)
	}
	reqs := llm.requests()
	if len(reqs) != 2 {
		t.Fatalf("got %d requests, want 2", len(reqs))
	}
	if got, want := reqs[0].toolNames(), []string{"argv", "bash", "fail", "greet"}; !slices.Equal(got, want) {
		t.Errorf("tools sent = %q, want %q", got, want)
	}
	msgs := reqs[1].messages()
	want := []string{
		"user: hello there",
		"tool c1: [\"two words\",\"expanded\"]\n", // quotes and $VAR handled by bash
		"tool c2: from howdy\n",                   // howdy's bash, not the server's
	}
	if got := []string{msgs[1], msgs[3], msgs[4]}; !slices.Equal(got, want) {
		t.Errorf("messages =\n%q\nwant (at 1, 3, 4)\n%q", msgs, want)
	}
	if !strings.Contains(stdout.String(), "all done") {
		t.Errorf("stdout = %q, want the model's answer", stdout.String())
	}
	if !strings.Contains(logs.String(), "bash tool is hidden") {
		t.Errorf("log = %q, want a warning about the server's bash tool", logs.String())
	}
}

func TestRunConfigErrors(t *testing.T) {
	llmEnv := map[string]string{"LLM_BASE_URL": "http://localhost:1", "LLM_MODEL": "m"}
	tests := []struct {
		name       string
		args       []string
		env        map[string]string
		wantErr    error  // or
		wantErrMsg string // a substring of the error
		wantStderr string
	}{
		{"help", []string{"-h"}, llmEnv, flag.ErrHelp, "", "usage: howdy"},
		{"unknown flag", []string{"-nope"}, llmEnv, errBadFlags, "", "flag provided but not defined"},
		{"no model", nil, map[string]string{"LLM_BASE_URL": "http://localhost:1"}, nil, "must be set", ""},
		{"no base URL", nil, map[string]string{"LLM_MODEL": "m"}, nil, "must be set", ""},
		{"blank MCP command", []string{"-mcp", "  "}, llmEnv, nil, "empty server command", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stderr bytes.Buffer

			err := run(t.Context(), tt.args, func(k string) string { return tt.env[k] },
				strings.NewReader(""), io.Discard, &stderr)

			if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
				t.Errorf("err = %v, want %v", err, tt.wantErr)
			}
			if tt.wantErrMsg != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErrMsg)) {
				t.Errorf("err = %v, want it to contain %q", err, tt.wantErrMsg)
			}
			if !strings.Contains(stderr.String(), tt.wantStderr) {
				t.Errorf("stderr = %q, want it to contain %q", stderr.String(), tt.wantStderr)
			}
		})
	}
}
