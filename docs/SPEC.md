# Technical Specification — agent-rig

## Architecture

```
┌──────────────┐     runs      ┌──────────────┐
│  AgentRunner │──────────────▶│    Agent     │
│              │               └──────────────┘
│  holds:      │               (pure blueprint)
│   model      │
│   registry   │
└──────┬───────┘
       │ holds
┌──────▼───────────┐
│  Arc<dyn LlmModel>│
└──────┬───────────┘
       │ implements
┌──────┴─────────────────────────┐
▼                ▼               ▼
GeminiModel     OllamaModel     DeepSeekModel   AnthropicModel   (more providers …)
```

The library is a single crate (`agent-rig`). Provider adapters live in `src/models/`. Agent logic lives in `src/agent.rs` and `src/runner/`. The `LlmModel` trait in `src/model.rs` is the extension point. Tool types live under `src/tools/`.

`Agent` is a pure data blueprint (name, instructions, optional output schema, optional tool name list) with no model reference. `AgentRunner` owns an `Arc<dyn LlmModel>` (cheap to clone) and a list of tool definitions. The runner is cheap to `Clone` so a single runner can be shared across tasks; the same runner can execute multiple agents, and the same agent can be run by different runners backed by different models.

The runner streams: `AgentRunner::run` returns a `Stream<Item = RunEvent>` that runs the agentic loop itself — no background task is spawned. The loop starts on the first poll and advances only while the consumer polls. A `RunEvent` wraps an `AgentEvent` together with the `run_id` of the run that produced it. Provider errors are surfaced as `AgentEvent::Error(Error)` and terminate the stream; the stream item type is bare `RunEvent`, not `Result`.

Cancellation is cooperative. Dropping the returned stream cancels the run — the in-flight provider call is dropped, and the cancel token carried by every pending `ToolCallRequest` fires so the consumer's tool work can stop. Callers that need to share a cancel signal with a sibling task use `AgentRunner::run_with_cancellation(agent, thread, cancel)`; the runner derives an internal child token from `cancel`, so dropping the stream cancels the run without cancelling the caller's token. A run cancelled through the token emits a terminal `AgentEvent::Cancelled` before the stream ends; dropping the stream drops the loop with it, so no `Cancelled` event is produced in that case.

## Core Types

### `LlmModel` (`src/model.rs`)

```rust
#[async_trait]
pub trait LlmModel: Send + Sync {
    async fn generate(&self, request: ModelRequest) -> Result<ModelResponse, Error>;

    fn generate_stream(
        &self,
        request: ModelRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<ModelStreamChunk, Error>> + Send + '_>> { ... }
}
```

All provider adapters implement this trait. The runner holds an `Arc<dyn LlmModel>` so providers are interchangeable at runtime without generics on the public API.

`generate_stream` has a default implementation that calls `generate` and emits the result as a sequence of `ModelStreamChunk` values (one `Thinking`, the tool calls in order, then one `TextDelta`), so existing adapters compile without changes. Adapters that support true streaming override this method.

### `ModelStreamChunk` (`src/model.rs`)

```rust
pub enum ModelStreamChunk {
    Thinking(String),       // reasoning/thinking token (extended thinking models)
    TextDelta(String),      // incremental text output chunk
    ToolCall(ToolCall),     // a complete tool call (not streamed mid-call)
    Usage(TokenUsage),      // per-call token counts (at most one per stream)
    ProviderMetadata(serde_json::Value), // opaque replay state for this turn's assistant message (at most one per stream)
}
```

Emitted by [`LlmModel::generate_stream`]. The runner wraps these into [`AgentEvent`], adding tool call lifecycle events on top. `Usage` is yielded at most once per `generate_stream` invocation — providers that do not report token counts simply never yield it.

### `AgentEvent` and `RunEvent` (`src/runner/events.rs`)

```rust
pub enum AgentEvent {
    /// Emitted when the model requests a tool call. Carries a `ToolCallRequest`
    /// bundling the call `details` (an `Arc<ToolCall>`), a cancel token, and a
    /// oneshot resolver. The consumer looks up the tool, runs it, and calls
    /// `ToolCallRequest::resolve(result)` to resume the runner; the runner
    /// blocks on that resolution. Hallucinated tool calls (no matching registry
    /// entry) are still emitted — the consumer resolves them with an error so
    /// the assistant turn and tool-result messages stay paired. Within one turn
    /// the runner emits one `ToolCall` per call, in the order the model issued
    /// them, and only then waits for their resolutions — so the consumer may
    /// run them concurrently and resolve them in any order.
    ToolCall(ToolCallRequest),
    /// Reasoning token forwarded from the model stream.
    ThinkingDelta(String),
    /// Incremental text chunk forwarded from the model stream.
    TextDelta(String),
    /// Token counts reported by the provider for one model call.
    /// A run that issues N model calls produces up to N `Usage` events.
    Usage(TokenUsage),
    /// First event of every run, before any model output.
    TurnStart,
    /// Last event on normal completion (no tool calls in the final model turn).
    /// `thread` is the full conversation thread as it stood when the loop
    /// exited, for carrying multi-turn state forward. Not emitted on the
    /// `Cancelled` or `Error` paths.
    TurnFinish { thread: MessageList },
    /// The run was cancelled via the external token. Terminal — the
    /// stream ends after this event. Never emitted when the consumer
    /// drops the stream (the loop is dropped with it).
    Cancelled,
    /// The provider returned an error. The stream ends after this event.
    Error(Error),
}

pub struct RunEvent {
    /// Unique-per-process identifier of the run that produced this event.
    pub run_id: usize,
    pub agent_event: AgentEvent,
}
```

`AgentEvent` is the union of things the runner reports as it drives the agentic loop. `ToolCall` is generated by the runner and resolved by the consumer; `ThinkingDelta` and `TextDelta` are forwarded from the model. Concatenating every `TextDelta` reconstructs the model's final reply.

`RunEvent` is what [`AgentRunner::run`] actually yields — every event is tagged with the identity of the run that produced it, so consumers can distinguish events from a root run and from any sub-agents invoked via `AgentTool`. For a flat single-run consumer the extra field can be ignored.

### `ToolCallResult` (`src/runner/events.rs`)

```rust
pub enum ToolCallResult {
    Ok(serde_json::Value),  // tool returned successfully
    Err(Error),             // tool returned an error
    Denied,                 // consumer denied its own approval prompt
    Unknown,                // model called a tool not registered in the registry
}
```

A convenience enum the consumer can build to describe a call's outcome and hand to `ToolCallRequest::resolve` — `From<ToolCallResult> for ToolResult` converts each variant into a `ToolResult` (`Ok` becomes `ToolResult::ok`; `Err`, `Denied`, and `Unknown` become `ToolResult::error` with descriptive strings). `Denied` covers a call the consumer chose not to run after its own approval prompt; `Unknown` covers a hallucinated tool name, where resolving with *some* result still keeps the assistant turn and tool-result messages paired. Using `ToolCallResult` is optional — the consumer may resolve with a `ToolResult` or any `serde_json::Value` directly.

### `ModelRequest` / `ModelResponse` / `ToolCall` (`src/model.rs`)

```rust
pub struct ModelRequest {
    pub messages: Vec<Message>,                    // conversation history
    pub system: Option<String>,                    // system prompt
    pub output_schema: Option<schemars::Schema>,   // JSON Schema for structured output, typed
    pub tools: Vec<ToolDefinition>,                // tool definitions for this turn
}
// ModelRequest::has_tool_result_media() reports whether any tool result carries media;
// adapters that can't send it use this to return an error instead of dropping it.

pub struct ToolCall {
    pub id: String,                                    // non-empty, unique within a run (provider-supplied or synthesized)
    pub name: String,
    pub args: serde_json::Value,
    pub provider_metadata: Option<serde_json::Value>,  // opaque, round-tripped (e.g. Gemini thought_signature, synthetic_id)
}

pub struct ModelResponse {
    pub text: Option<String>,          // None when the model issued tool calls
    pub tool_calls: Vec<ToolCall>,     // empty on a final text response
    pub thinking: Option<String>,      // reasoning trace for display; set by Gemini (include_thoughts), DeepSeek (thinking mode) and Anthropic (summarized thinking)
    pub provider_metadata: Option<serde_json::Value>, // opaque replay state for the assistant message (DeepSeek reasoning_content, Anthropic content blocks)
    pub token_usage: Option<TokenUsage>, // per-call token counts; None when the provider did not report usage
}

pub struct TokenUsage {
    pub input_tokens: Option<u32>,            // prompt / input tokens
    pub output_tokens: Option<u32>,           // generated / output tokens
    pub cached_input_tokens: Option<u32>,     // subset of input_tokens served from cache
    pub thinking_tokens: Option<u32>,         // reasoning tokens billed separately
    pub tool_use_prompt_tokens: Option<u32>,  // tool-use prompt tokens billed separately (Gemini)
}
```

`Message` carries a `Role` (`User` | `Assistant`), a `content: MessageContent`, and an optional `provider_metadata: Option<serde_json::Value>` — opaque adapter state for that assistant turn, the message-level counterpart of `ToolCall::provider_metadata`. Adapters that need state replayed emit it as a `ModelStreamChunk::ProviderMetadata` chunk (or `ModelResponse::provider_metadata`); the runner attaches whatever it received to the assistant message it appends (text or tool calls) and never looks inside. Each adapter namespaces its value under its own key and reads only that key, so a thread moved across providers is ignored rather than misreplayed. `Message::with_provider_metadata(..)` sets it manually. It is `#[serde(default, skip_serializing_if = "Option::is_none")]`, so threads persisted before the field existed still load. Reasoning text for display is not stored in the thread; it reaches consumers only through `ThinkingDelta` events. `MessageContent` is an enum with three variants:
- `Text(String)` — a plain text turn
- `ToolCalls(Vec<ToolCall>)` — all tool calls from one model turn (one assistant message)
- `ToolResult { tool_call, content }` — the result of one tool execution (one user message), built with `Message::tool_result(tool_call, content)`. `content: Vec<ToolResultContent>` holds one or more content blocks, where each `ToolResultContent` is `Json(serde_json::Value)` or `Media(Media)`. `Media` is a `#[non_exhaustive]` enum, serialized with a `type` tag; its only variant today is `Inline { mime_type, data }` (`data` base64), built with `Media::inline(..)`. A URL variant is planned (#86). `Message::tool_result` accepts anything implementing `IntoToolResultContents` (a single `Value`, `Media`, `ToolResultContent`, `String`, `&str`, `bool`, `[ToolResultContent; N]`, `Vec<ToolResultContent>`, or `ToolResult`).

`output_schema`, when set, instructs the provider adapter to constrain the response to the supplied JSON Schema. Providers that do not support structured output ignore the field silently.

`text` and `tool_calls` on `ModelResponse` are mutually exclusive per turn.

Every adapter must return a non-empty `ToolCall::id` that is unique within a run, including across parallel calls to the same tool in one turn; consumers correlate tool-call lifecycle events by it. When a provider omits the ID, the adapter synthesizes a random one (`call_<16 hex digits>`, via the crate-internal `models::synthesize_tool_call_id`). Random IDs don't depend on the message history, so trimming or rebuilding a thread can't cause collisions.

`ToolCall::provider_metadata` is opaque metadata the runner round-trips back to the model on the next turn (used by Gemini to echo `thought_signature` on the replayed `FunctionCall` parts, and to mark adapter-generated call IDs with `"synthetic_id": true` so they are never sent back).

### `Agent` (`src/agent.rs`)

```rust
#[derive(Serialize, Deserialize)]
pub struct Agent {
    name: String,
    instructions: String,
    output_schema: Option<schemars::Schema>,
    tool_names: Vec<String>,
}
```

Constructed via `Agent::builder()`. A pure data blueprint: holds the system instructions used on every run, an optional JSON Schema for structured output, and the names of tools the agent is permitted to use. Carries no model or runtime state. Derives `Serialize`/`Deserialize` so agent configurations can be saved to and loaded from files. Tool definitions (description, parameters schema) are *not* serialized with the agent — they live in the `ToolRegistry` alongside their `Tool` implementation and are resolved at runtime.

`output_schema` is set via `AgentBuilder::output_schema(schema)`. The runner copies it into every `ModelRequest`, and each provider adapter applies it using provider-specific mechanisms.

### `ToolDefinition` / `Tool` / `ToolRegistry` (`src/tools/`)

```rust
// src/tools/tool.rs
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: schemars::Schema,    // JSON Schema, typed
}

// The object-safe trait the registry stores. Arguments and results are
// untyped JSON, so a single registry can hold tools of any shape behind
// `Box<dyn Tool>`.
//
// A call is a single phase: `call` receives the whole `ToolCall`, runs the
// tool, and returns its result.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Borrows the tool's definition; tools own a `ToolDefinition` and return
    /// a reference to it rather than rebuilding one per call.
    fn definition(&self) -> &ToolDefinition;
    /// Human-readable display label for a specific invocation. Defaults to the
    /// tool name; override to surface argument-dependent labels.
    fn title(&self, args: &serde_json::Value) -> String {
        self.definition().name.clone()
    }
    /// Executes the tool call and returns the result sent back to the model.
    /// `tool_call` carries the model-supplied `id`, `name`, and `args`;
    /// deserialize `tool_call.args` into the tool's expected parameters.
    async fn call(
        &self,
        tool_call: std::sync::Arc<crate::model::ToolCall>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> ToolResult;
}

// A tool outcome carrying content blocks (`ToolResultContent::Json` or `ToolResultContent::Media`)
// on success, or a JSON error value. Errors are *soft*: an `Err` is sent back
// to the model as data, not raised as a control-flow error. Converting to
// `Vec<ToolResultContent>` (before the result reaches the model) envelopes JSON
// payloads — `Ok` wraps `ToolResultContent::Json(v)` in `{"success": v}` and keeps
// `ToolResultContent::Media` blocks unchanged; `Err(v)` becomes `[ToolResultContent::Json({"error": v})]`.
pub enum ToolResult {
    Ok(Vec<ToolResultContent>),
    Err(serde_json::Value),
}

// src/tools/registry.rs
pub struct ToolRegistry {
    tools: HashMap<String, Box<dyn Tool>>,    // AgentTool is just another `Tool`
}

impl ToolRegistry {
    pub fn new() -> Self;
    pub fn register<T: Tool + 'static>(self, tool: T) -> Self;     // builder-style
    pub fn definitions(&self) -> Vec<ToolDefinition>;
}
```

`ToolDefinition` is the runtime-only contract between agent and model. It is never stored in `Agent` — it lives in the `ToolRegistry` alongside its implementation and is resolved at run time. `parameters` is a `schemars::Schema`, typically built with the `schemars::json_schema!` macro.

`Tool` is the object-safe trait the registry stores: its arguments and results are raw `serde_json::Value`s. A call is a single phase: `call` receives the whole `ToolCall` (its `id`, `name`, and `args`), runs the tool, and returns the result. A tool deserializes `tool_call.args` into whatever parameters it expects. Gating a call behind user approval is the consumer's concern, applied in the event loop before `call` is invoked (see [Client-Side Authorization Patterns](#client-side-authorization-patterns)); a tool that reaches `call` may assume it is authorized to run.

`call` returns a `ToolResult` — `Ok(Vec<ToolResultContent>)` on success (built with `ToolResult::ok(content)` where `content` can be a single `Value`, `Media`, `ToolResultContent`, `[ToolResultContent; N]`, or `Vec<ToolResultContent>`), `Err(value)` for a failure the model should see. Tool errors are *soft*: an `Err` is not a control-flow failure that aborts the run; converting the `ToolResult` into the `Vec<ToolResultContent>` the model receives envelopes JSON blocks as `{"success": …}` or `{"error": …}` so the model can tell them apart and react, while passing `ToolResultContent::Media` blocks through.

A single registry can hold tools of different shapes because everything is stored as `Box<dyn Tool>`. `register` accepts any `Tool` and boxes it directly — there is no separate wrapper type.

The registry holds two kinds of callables: plain [`Tool`] implementations and sub-agents wrapped in [`AgentTool`]. Since `AgentTool` implements `Tool`, both are registered and invoked identically — plain tools resolve to a `ToolResult` (JSON and/or media content blocks), while sub-agents drive their child run internally (executing the child's own tool calls) and return the child's final reply as a standard JSON string.

`ToolRegistry` is independent of any runner; share it across multiple runners via `Arc<ToolRegistry>`.

### `AgentRunner` (`src/runner/mod.rs`)

```rust
#[derive(Clone)]
pub struct AgentRunner {
    model: Arc<dyn LlmModel>,
    tools: Vec<ToolDefinition>,
}

impl AgentRunner {
    pub fn new(model: Arc<dyn LlmModel>) -> Self;
    pub fn with_tools(model: Arc<dyn LlmModel>, tools: Vec<ToolDefinition>) -> Self;

    pub fn run(
        &self,
        agent: &Agent,
        thread: Vec<Arc<Message>>,
    ) -> Pin<Box<dyn Stream<Item = RunEvent> + Send>>;

    pub fn run_with_cancellation(
        &self,
        agent: &Agent,
        thread: Vec<Arc<Message>>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Pin<Box<dyn Stream<Item = RunEvent> + Send>>;
}
```

Owns the LLM model and a list of tool definitions. The runner is `Clone` (internals are `Arc`) so it can be shared across tasks. The same runner can execute multiple agents; the same agent can be run by different runners backed by different models.

`run` is the simple entry point. It takes the agent by reference and the message thread by value, and returns a `Stream<Item = RunEvent>`. Internally, `run` clones the agent and `self` into an `async_stream::stream!` generator that runs the agentic loop and yields each event directly — the returned stream must be `'static`, so it cannot capture the `&Agent` or `&self` references. The stream is lazy: no model request is sent until it is first polled, and it does not require a tokio runtime to be constructed. There is no internal buffer between the loop and the consumer, so a slow consumer applies backpressure straight to the provider stream. The stream ends after the model produces a turn with no tool calls, or after a terminal `AgentEvent::Error` / `AgentEvent::Cancelled`.

`run_with_cancellation` is the same as `run` but also fires when the supplied `cancel` token fires. The runner derives a child token from `cancel` and moves a `DropGuard` for that child into the stream's state, so dropping the stream cancels the run without cancelling the caller's token (which may be shared with siblings). `run` is sugar for `run_with_cancellation(agent, thread, CancellationToken::new())`.

The caller is responsible for maintaining conversation history across turns: each `run` call starts a fresh loop with the supplied `thread`. For multi-turn dialogue, append the user input to the thread before calling `run`, drive the stream to completion, then continue from the thread returned in `TurnFinish { thread }`, which already holds the assistant reply and any provider metadata the adapter needs replayed. See `examples/multi_turn.rs` for a complete REPL.

**Agentic loop semantics:**

1. Build a `ModelRequest` from the current thread (typed as `Vec<Arc<Message>>`), agent instructions, output schema, and the runner's tool definitions.
2. Drive `model.generate_stream(request)` — forward `ThinkingDelta`/`TextDelta` events; collect any tool calls.
3. If no tool calls were issued, the loop ends.
4. Append the tool calls as a single assistant turn (`Message::tool_calls`), carrying any `ProviderMetadata` the adapter emitted for the turn in `Message::provider_metadata`. (A final text turn is likewise appended as `Message::assistant(reply)` with its metadata.)
5. For each tool call, in the order the model issued them, the runner packages the call and its cancel token into a `ToolCallRequest` and emits it via `AgentEvent::ToolCall(call)`. Only after every request of the turn has been emitted does it wait on the oneshot channels for the consumer to resolve them. Decoupled from the runner, the consumer is responsible for looking up the tool, orchestrating an optional approval workflow, invoking `Tool::call`, and calling `call.resolve(result)`.
6. The runner awaits all resolvers **concurrently** via `futures_util::future::join_all`, so the consumer may resolve them in any order. `join_all` preserves input order in its return value, so tool-result messages are appended in the same order the model issued them.
7. Repeat from step 1.

**Cancellation checkpoints.** The runner races against the cancel token at these points: (a) the top of the loop, before building the next `ModelRequest`; (b) `model_stream.next()` (a `tokio::select!` against `cancel.cancelled()` — winning the cancel arm drops the model stream, aborting the in-flight reqwest); and (c) during the wait for the turn's oneshot resolvers to fire. Dropping the stream drops the generator at whatever await point it is suspended on and fires the internal token, cancelling every `ToolCallRequest` still held by the consumer. On cancellation the runner emits a single terminal `AgentEvent::Cancelled` and exits. The `CancellationToken` is packed inside `ToolCallRequest`, allowing the client's tool execution to cooperatively select on it and abort cleanly.

### `AgentTool` (`src/tools/agent_tool/mod.rs`)

`AgentTool` wraps an `Agent` (plus its `AgentRunner` and, optionally, its own `ToolRegistry`) as a standard `Tool` so any agent can delegate to a child agent through the tool-call mechanism.

```rust
pub struct AgentTool {
    definition: ToolDefinition,   // name, description, parameters exposed to the parent model
    agent: Agent,
    runner: AgentRunner,
    tools: Arc<ToolRegistry>,     // the child's tools; empty for `new`
    on_usage: Option<Box<dyn Fn(&TokenUsage) + Send + Sync>>,
}

impl AgentTool {
    /// Child without tools; its tool calls resolve as `ToolCallResult::Unknown`.
    pub fn new(definition: ToolDefinition, agent: Agent, runner: AgentRunner) -> Self;
    /// Child with tools; builds the runner with `AgentRunner::with_tools(model, tools.definitions())`.
    pub fn with_tools(
        definition: ToolDefinition,
        agent: Agent,
        model: Arc<dyn LlmModel>,
        tools: Arc<ToolRegistry>,
    ) -> Self;
    /// Observer called with the `TokenUsage` of each of the child's model calls.
    pub fn on_usage(self, observer: impl Fn(&TokenUsage) + Send + Sync + 'static) -> Self;
    pub fn name(&self) -> &str;
}
```

Registered via the standard `ToolRegistry::register` method (since it implements the `Tool` trait). `with_tools` derives the child runner's tool definitions from the registry it executes, so the two cannot drift apart.

**How `call` works:**

1. Serializes the call's `args` to a JSON string and passes it as the user message of a fresh run on the inner `AgentRunner`.
2. Drives the child's event stream internally. It plays the consumer role for the child run:
   - `AgentEvent::ToolCall` — looks the tool up in the child's `ToolRegistry`, calls it with the request's `cancellation_token`, and resolves the request with the `ToolResult`. A tool that isn't registered resolves with `ToolCallResult::Unknown`, so the child never hangs. In-flight calls are kept in a `FuturesUnordered` polled in a `tokio::select!` alongside `stream.next()`, because the runner waits for all of a turn's calls before emitting more events; calls from one turn therefore run concurrently.
   - `AgentEvent::Usage` — passed to the `on_usage` observer, if set. This lets the caller count the child's tokens toward the parent run's usage, cost, or limits.
   - Other events (text and thinking deltas, `TurnStart`) are ignored. The child's events are **not** forwarded onto the parent runner's stream, keeping the parent stream clean and flat.
3. On `TurnFinish`, returns the text of the last assistant message in the child's thread as `ToolResult::ok(text)` — the parent model sees it (enveloped as `{"success": "..."}`) as the tool result on its next turn. Text the child wrote in earlier, tool-calling turns is not included.
4. On `Error`, on `Cancelled`, or if the stream ends without `TurnFinish`, returns `ToolResult::Err` (there is no final reply) rather than aborting the parent.

The `cancel` token is forwarded to the child via `run_with_cancellation`, so cancelling the parent (either by dropping its stream or by firing its external token) cancels every nested agent in the tree, including the child's in-flight tool calls.

**Design rationale:**

- `AgentTool` implements `Tool` directly, allowing it to be registered and invoked identically to custom code-based tools.
- `AgentTool` owns its `AgentRunner` (not a shared reference). Each sub-agent maintains its own model binding. The child's `ToolRegistry` is shared via `Arc`, so the same tools can back several sub-agents. Multiple concurrent `call` invocations are safe because `AgentRunner::run` takes `&self`.
- Child tool calls are dispatched by `AgentTool`, not surfaced to the parent's consumer, so they bypass the [client-side approval flow](#client-side-authorization-patterns). A child tool that needs gating is wrapped in a `Tool` that performs the check inside `call`.
- An empty final reply (the child's last turn produced no text) is `ToolResult::ok("")`, not an error: the run finished normally, and the parent model can react to the empty result.
- `AgentTool::new` takes a caller-built runner, which should come from `AgentRunner::new`; a runner built with `AgentRunner::with_tools` would advertise tools `AgentTool` can't execute. `with_tools` avoids this by building the runner itself.
- The caller supplies the `ToolDefinition` explicitly: the `name` is what the parent model uses to invoke the sub-agent, the `description` guides the parent model's routing decision, and `parameters` describes what args the parent model should pass.
- `AgentTool` lives in its own module (`src/tools/agent_tool/`) to avoid a circular dependency: `tool.rs` must not import the runner, and the runner must not import `agent_tool` directly (it imports it via `crate::tools`).

### Client-Side Authorization Patterns

Because tool execution has been inverted to a client-resolved model, the runner no longer executes tools or handles approval requests internally. Instead, when a tool is called, the runner emits an `AgentEvent::ToolCall(call)` event and blocks until the client resolves it.

Gating tool calls behind user approval is orchestrated entirely on the client side. Whether a call needs confirmation is the consumer's policy — there is no approval hook on the `Tool` trait. The consumer applies its policy (by tool name, argument inspection, a config allowlist, or any other rule) before invoking `Tool::call`:

- **`Tool::call(&self, tool_call: Arc<ToolCall>, cancel: CancellationToken) -> ToolResult`**
   - Executes the tool call once the consumer has authorized it (or immediately, when no approval is required), and returns the result for the model.

#### Example Client Authorization Flow

The client orchestrates approval and execution in the event loop:

```rust
// The consumer's own policy: which tools to gate behind a prompt.
const TOOLS_NEEDING_APPROVAL: &[&str] = &["send_email"];

while let Some(event) = stream.next().await {
    match event.agent_event {
        AgentEvent::ToolCall(tool_call) => {
            let Some(tool) = registry.get(&tool_call.details.name) else {
                tool_call.resolve(ToolResult::error("Unknown tool"));
                continue;
            };

            // 1. Apply the approval policy and prompt the user if needed
            if TOOLS_NEEDING_APPROVAL.contains(&tool_call.details.name.as_str()) {
                let approved = prompt_user(
                    &tool_call.details.name,
                    &tool_call.details.args,
                ).await;
                if !approved {
                    tool_call.resolve(ToolResult::error(
                        "User rejected approval of this tool call.",
                    ));
                    continue;
                }
            }

            // 2. Run the (authorized) tool and resolve the runner
            let result = tool.call(
                tool_call.details.clone(),
                tool_call.cancellation_token.clone(),
            ).await;
            tool_call.resolve(result);
        }
        // ...
    }
}
```

This design keeps the runner simple and stateless, giving the consumer absolute control over user prompting, concurrent approval requests, and execution side-effects. For a complete working CLI implementation, see [`examples/mpsc_auth_flow.rs`](examples/mpsc_auth_flow.rs).

### `Error` (`src/error.rs`)

```rust
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("LLM provider error: {0}")]
    Provider(String),
    #[error("LLM provider error: {message}")]
    ProviderTransient {
        message: String,
        retry_after: Option<Duration>,
    },
    #[error("Agent error: {0}")]
    Agent(String),
}

impl Error {
    pub fn is_transient(&self) -> bool;
    pub fn retry_after(&self) -> Option<Duration>;
}
```

Provider adapters wrap transport- and API-level failures into `Error::ProviderTransient` when sending the same request again may succeed, and into `Error::Provider` otherwise; agent-side failures (serialization, lock poisoning, user-defined tool errors) use `Error::Agent`. `Error` is `#[non_exhaustive]`, so downstream `match`es need a wildcard arm.

`Error::ProviderTransient` lets callers retry (`Error::is_transient`) without parsing messages. It covers rate limits and exhausted quotas (`429`, Gemini's `RESOURCE_EXHAUSTED`), server errors and overload (`5xx`, Claude's `529`), and failures to connect or timeouts. Every adapter classifies its client's typed errors this way (Anthropic through `AntropologiaError::is_retryable`). When the provider includes a retry delay — Anthropic's `retry-after` header (`AntropologiaError::Api { retry_after, .. }`) or Gemini's `google.rpc.RetryInfo` (`VertexApiError::retry_delay()`) — `retry_after` (and `Error::retry_after()`) carries it; DeepSeek and Ollama expose no hint and always set `None`. The adapters never retry or wait themselves: a retry policy (how many attempts, how long to wait, whether to give up on a stream that already produced output) belongs to the caller.

## Provider Adapters

### `GeminiModel` (`src/models/gemini/mod.rs`)

- Wraps the `geologia` crate (`GeminiClient`). Re-exports `geologia` from `agent_rig::models::gemini::geologia`.
- Exposes `.client()` (`&GeminiClient`) and `.model()` (`&str`) accessors.
- Translates `ModelRequest` → `GenerateContentRequest`, mapping `Role::User → Role::User` and `Role::Assistant → Role::Model`.
- System instructions become `system_instruction` on the Gemini request.
- Optional `GenerationConfig` (temperature, max_output_tokens, top_p, top_k, stop_sequences, thinking_config) configurable via `GeminiModel::builder(…)`.
- Structured output: when `ModelRequest::output_schema` is set, a `GenerationConfig` with `response_mime_type("application/json")` and the normalised schema is applied, overriding any model-level config (with `thinking_config` carried over). Schema normalisation (stripping `$schema`/`$defs`, inlining `$ref`) is performed internally.
- Response parts are split by `thought` flag: parts where `thought == Some(true)` are concatenated into `ModelResponse::thinking`; remaining text parts form `ModelResponse::text`. This surfaces reasoning tokens as `AgentEvent::ThinkingDelta` via the runner.
- `provider_metadata` carries Gemini's `thought_signature`, which the adapter echoes back on the replayed `FunctionCall` parts only; `FunctionResponse` parts never carry a signature.
- Tool-call IDs: Gemini usually omits `functionCall.id`. When it is missing or empty, the adapter synthesizes one and records `"synthetic_id": true` in `ToolCall::provider_metadata`. `build_gemini_request` sends `id: None` on the replayed `FunctionCall` and `FunctionResponse` for marked calls, so a synthetic ID never reaches Gemini; real IDs are sent back unchanged.
- Consecutive messages with the same role are merged into a single `Content`, with parts concatenated in order. In particular, the per-call tool-result messages the runner appends after a parallel function-call turn become one `Role::User` content with one `FunctionResponse` part per call, as Gemini expects.
- Tool-result media is sent as the function response's `parts` (`FunctionResponsePart::InlineData`), Gemini's multimodal function responses.
- Token usage: `usage_metadata` is mapped via `From<&UsageMetadata> for TokenUsage` — `prompt_token_count` → `input_tokens`, `candidates_token_count` → `output_tokens`, `cached_content_token_count` → `cached_input_tokens`, `thoughts_token_count` → `thinking_tokens`, `tool_use_prompt_token_count` → `tool_use_prompt_tokens`. Per-modality breakdowns (`*_tokens_details`) and `service_tier` are not propagated.
- Implements `generate_stream` natively on top of `GeminiClient::stream_generate_content`. Each streamed `Candidate` part is converted to a chunk in order: thought `Text` parts become `Thinking`, regular `Text` parts become `TextDelta`, and `FunctionCall` parts become `ToolCall` (with `thought_signature` preserved in `provider_metadata`). The final `UsageMetadata` reported by the provider is emitted as a trailing `Usage` chunk.

### `OllamaModel` (`src/models/ollama/mod.rs`)

- Wraps the `ollama-rs` crate (`OllamaClient`). Re-exports `ollama_rs` from `agent_rig::models::ollama::ollama_rs`.
- Exposes `.client()` (`&OllamaClient`) and `.model()` (`&str`) accessors.
- System prompt becomes a synthetic `OllamaMessage::system(…)` prepended to the message list.
- Optional `Options` (temperature, seed, top_k, top_p, num_ctx, num_predict, stop) and extended-thinking config (`think`, accepting a boolean toggle or a `ThinkLevel`) configurable via `OllamaModel::builder(…)`.
- Structured output: when `ModelRequest::output_schema` is set, the schema is passed to the Ollama `format` field (requires Ollama ≥ 0.5 and a model that supports structured output).
- Implements `generate_stream` natively: emits `TextDelta` chunks as they arrive (no-tools path); emits `ToolCall` chunks from the single-shot response when tools are present (Ollama requires `stream(false)` for tool calls).
- Ollama has no call ID; the adapter synthesizes a random `ToolCall::id` for every call (streaming and non-streaming). The ID is never sent back to Ollama.
- Tool-result media: when a tool result carries [`Media`](crate::model::Media), validated images (`image/jpeg`, `image/png`, `image/gif`, `image/webp`) are sent in `images` on the `role: "tool"` message (raw base64 without a `data:` prefix); unsupported MIME types fail with `Error::Provider`. On the first request carrying tool-result media, the adapter queries `POST /api/show` and caches whether `"vision"` is present in `capabilities` on the `OllamaModel` instance, failing with `Error::Provider` when `"vision"` is absent or `capabilities` is omitted (transient `/api/show` errors are not cached).
- Token usage: `prompt_eval_count` → `input_tokens`, `eval_count` → `output_tokens` (saturating `u64` → `u32` cast). The Ollama API reports these on the final chunk (`done: true`) only — non-final chunks carry no usage. When neither field is populated the adapter emits `token_usage: None` rather than an all-`None` [`TokenUsage`]. Ollama does not report cache, thinking, or tool-use prompt tokens.

### `DeepSeekModel` (`src/models/deepseek/mod.rs`)

- Wraps the `cetologia` crate (`CetologiaClient`). Re-exports `cetologia` from `agent_rig::models::deepseek::cetologia`.
- Exposes `.client()` (`&CetologiaClient`) and `.model()` (`&str`) accessors.
- Supports `deepseek-chat`, `deepseek-reasoner`, `deepseek-flash` (DeepSeek-V4.1-Flash, which `deepseek-chat` and `deepseek-reasoner` alias on the DeepSeek API and which supports image input), and `deepseek-v4-pro` (DeepSeek-V4-Pro, text-only).
- System instructions become a `system` role `ChatMessage` prepended to the conversation messages.
- Optional parameters (`temperature`, `max_tokens`, `top_p`, `base_url`, `reasoning_effort`) configurable via `DeepSeekModel::builder(…)`. `reasoning_effort` takes `ReasoningEffort` (re-exported from `cetologia`): `Low`, `High`, `Max`, or `None` to disable thinking; omitted from the request when unset.
- Structured output: when `ModelRequest::output_schema` is set, `response_format` is set to `json_object` and schema constraints are injected into the system prompt.
- Extended thinking: reasoning tokens emitted in stream chunks under `reasoning_content` are forwarded as `ModelStreamChunk::Thinking` and `AgentEvent::ThinkingDelta`.
- Reasoning replay: the adapter buffers each turn's `reasoning_content` and emits it as provider metadata `{"deepseek": {"reasoning_content": "..."}}` (a `ProviderMetadata` chunk at the end of the stream, or `ModelResponse::provider_metadata`). Every assistant message in the thread (tool-call and text turns) is sent back with `reasoning_content` read from that key, as DeepSeek's thinking mode requires for requests carrying `tools`.
- Tool calling: multi-turn assistant tool calls and corresponding `tool` role messages are accurately mapped. Streaming tool calls are accumulated via `ToolCallAccumulator`.
- Tool-result media: when a tool result carries [`Media`](crate::model::Media), the `role: "tool"` message's `content` is sent as an array of `text` and/or `image_url` (`data:<mime>;base64,<data>`, supporting `image/jpeg`, `image/png`, `image/gif`, `image/webp`) parts — so a media-only tool result sends an array containing only the `image_url` part(s), while a JSON-only tool result remains a JSON string. Known text-only models (`deepseek-v4-pro*`) and unsupported media types fail with `Error::Provider`.
- Token usage: mapped from `Usage`, reporting `input_tokens`, `output_tokens`, and `cached_input_tokens` (via `prompt_cache_hit_tokens` or `prompt_tokens_details.cached_tokens`).

### `AnthropicModel` (`src/models/anthropic/mod.rs`)

- Wraps the `antropologia` crate (`AntropologiaClient`). Re-exports `antropologia` from `agent_rig::models::anthropic::antropologia`, and `Effort`, `ThinkingConfig` and `ThinkingDisplay` from `agent_rig::models::anthropic`.
- Exposes `.client()` (`&AntropologiaClient`) and `.model()` (`&str`) accessors.
- System instructions become the request's top-level `system` field.
- Optional parameters (`max_tokens`, `effort`, `thinking`, `temperature`, `top_p`, `base_url`) configurable via `AnthropicModel::builder(…)`. `max_tokens` defaults to `antropologia::DEFAULT_MAX_TOKENS` (16,000); unset `effort` and `thinking` are omitted so the model's defaults apply.
- Messages: consecutive same-role agent-rig messages are merged into one Claude message, since Claude requires alternating roles (the runner appends one `ToolResult` message per call). Tool results are sent as `tool_result` blocks; a `{"error": …}` envelope sets `is_error: true`. When a tool result carries [`Media`](crate::model::Media), `content` is sent as an array of `text` and `image` (`image/jpeg`, `image/png`, `image/gif`, `image/webp`) or `document` (`application/pdf`) blocks (`source: {"type": "base64", "media_type": ..., "data": ...}`), failing with `Error::Provider` for unsupported media types; otherwise `content` is sent as a single string.
- Structured output: when `ModelRequest::output_schema` is set, it is sent as `output_config.format` (`json_schema`). `antropologia` removes `$schema` and adds `additionalProperties: false` to object schemas, as the API requires; callers keep schemas provider-neutral.
- Content-block replay: each turn's content blocks (thinking blocks with signatures, text, tool calls, and block types `antropologia` does not model) are emitted as provider metadata `{"anthropic": {"content": [...]}}`. Assistant messages carrying that key are sent back with exactly those blocks, as Claude requires when thinking precedes tool calls; other assistant messages are rebuilt from their `MessageContent`.
- Extended thinking: non-empty thinking text (returned when `display` is `summarized`) is forwarded as `ModelStreamChunk::Thinking` / `ModelResponse::thinking`.
- Streaming: `generate_stream` forwards thinking and text deltas as they arrive, rebuilds the message with `MessageAccumulator`, then emits tool calls, provider metadata and usage.
- Refusals: `stop_reason: "refusal"` is returned as `Error::Provider`, with `stop_details` in the message.
- Token usage: `input_tokens` is the sum of uncached input, cache writes and cache reads (Claude reports them separately); `cached_input_tokens` is `cache_read_input_tokens`.

## Cargo Features

Provider adapters are opt-in via Cargo features. The core types (`LlmModel`, `Agent`, `AgentRunner`, `Tool`, `ToolRegistry`, `Error`, etc.) are always available regardless of which features are enabled.

| Feature    | Enables                          |
|------------|----------------------------------|
| `gemini`   | `GeminiModel` (`geologia`)       |
| `ollama`   | `OllamaModel` (`ollama-rs`)      |
| `deepseek` | `DeepSeekModel` (`cetologia`)    |
| `anthropic` | `AnthropicModel` (`antropologia`) |
| `full`     | All providers (`gemini`, `ollama`, `deepseek`, `anthropic`) |

The `default` feature set is empty — no provider is compiled unless explicitly requested.

**Usage in `Cargo.toml`:**

```toml
# Only Gemini
agent-rig = { version = "...", features = ["gemini"] }

# All providers
agent-rig = { version = "...", features = ["full"] }
```

New provider adapters must follow the same pattern: add an `optional` dependency and a feature flag; gate the module and its re-exports with `#[cfg(feature = "...")]`.

## Module Layout

```
src/
  lib.rs              — crate root, public re-exports
  error.rs            — Error enum
  model.rs            — LlmModel trait, ModelStreamChunk, Message, MessageContent,
                        Media, ToolResultContent, ModelRequest, ModelResponse, TokenUsage, ToolCall, Role
  agent.rs            — Agent, AgentBuilder
  runner/
    mod.rs            — AgentRunner, agentic loop (async_stream generator)
    events.rs         — AgentEvent, RunEvent, ToolCallResult
    tests.rs          — runner unit tests (with scripted LlmModel)
  tools/
    mod.rs            — re-exports Tool, ToolDefinition, ToolResult, ToolResultContent, ToolCallRequest, ToolRegistry, AgentTool
    tool.rs           — Tool trait, ToolDefinition, ToolResult
    registry.rs       — ToolRegistry, ToolRegistryEntry
    request.rs        — ToolCallRequest
    agent_tool/
      mod.rs          — AgentTool (wraps AgentRunner + Agent as a tool)
      tests.rs        — AgentTool unit tests
  models/
    mod.rs            — feature-gated: #[cfg(feature="gemini")] pub mod gemini; etc.
    gemini/           — GeminiModel, GeminiModelBuilder, re-exports geologia     (feature: gemini)
    ollama/           — OllamaModel, OllamaModelBuilder, re-exports ollama_rs    (feature: ollama)
    deepseek/         — DeepSeekModel, DeepSeekModelBuilder, re-exports cetologia (feature: deepseek)
    anthropic/        — AnthropicModel, AnthropicModelBuilder, re-exports antropologia (feature: anthropic)
examples/
  anthropic/
    chat.rs               — streaming chat with claude-haiku-5-5
    tool_calling.rs       — tool execution and synthesis
    tool_result_image.rs  — image returned in a tool result, checked against the live API
  deepseek/
    chat.rs               — streaming chat with deepseek-chat (V3)
    reasoner.rs           — thinking trace with deepseek-reasoner (R1)
    tool_calling.rs       — tool execution and synthesis
    structured_output.rs  — JSON schema output
    tool_result_image.rs  — image returned in a tool result, checked against the live API
  gemini/
    simple_agent.rs       — single-turn Gemini example
    tool_calling.rs       — Tool trait + ToolRegistry
    structured_output.rs  — output_schema + schemars
    streaming_agent.rs    — thinking deltas + tool calls
    streaming_structured.rs — streaming with structured output
    multi_turn.rs         — manual history multi-turn REPL
    parallel_tool_calls.rs — concurrent tool execution
    agent_as_tool.rs      — AgentTool composition
    long_term_memory.rs   — memory via tools
    mpsc_auth_flow.rs     — client-side per-tool approval orchestration, stdin y/N prompt
    mpsc_runner.rs        — runner basics
    cancellation.rs       — drop-the-stream, external CancellationToken, deadline
    tool_result_image.rs  — image returned in a tool result, checked against the live API
  ollama/
    simple_agent.rs       — local Ollama assistant
    tool_result_image.rs  — image returned in a tool result, checked against a local vision model
tests/
  integration_gemini.rs   — live Gemini integration tests
  integration_ollama.rs   — live Ollama integration tests
  integration_deepseek.rs — live DeepSeek integration tests
  integration_anthropic.rs — live Anthropic integration tests
docs/
  PRD.md                  — product requirements
  SPEC.md                 — this document
  PLAN-*.md               — historical implementation plans (kept for design context)
skills/
  agent-rig.md            — Claude skill: how to write code against this crate
```

## Testing Strategy

- **Unit tests** live in `#[cfg(test)]` modules inside each source file (and in dedicated `tests.rs` siblings under `src/runner/` and `src/tools/agent_tool/`). Provider calls are replaced with stub/echo `LlmModel` implementations in those test modules.
- **Integration tests** in `tests/` hit real provider endpoints. They require environment variables (`GEMINI_API_KEY`, running Ollama server) and short-circuit to a no-op return when the required environment is unavailable. Each test target is gated behind the matching Cargo feature.
- All public items must have rustdoc comments; examples in doc comments are compiled as `no_run` doctests.

## Roadmap

The following capabilities are planned but not yet implemented:

1. **Additional providers.** OpenAI-compatible endpoints are a natural next target given the trait abstraction.
2. **Automatic conversation history.** All multi-turn flows today require the caller to maintain `Vec<Message>` and pass it on each `run`. A higher-level `Conversation` wrapper that records the thread automatically (with explicit access for trimming/compression) is sketched in `docs/PLAN-conversation.md` but not yet implemented.
