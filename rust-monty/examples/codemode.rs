//! A complete lockstep investigation using the Monty code-mode tool.
//! Default: scripted model + real sandbox, with replay/divergence assertions.
//! --live: real OpenRouter model, explicitly opted in; requests may cost money.
use lockstep_loop::{
    Agent, AgentConfig, Budget, Completion, FunctionTool, LlmCompletion, LlmRequest,
    MessageEnvelope, Request, RequestKind, Role, RunOptions, Tool, ToolCall, ToolCompletion,
    ToolSpec,
};
use lockstep_loop_monty::{CodeModeFactory, CodeModeTool, Limits};
use reqwest::{
    Client,
    header::{AUTHORIZATION, HeaderValue},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PROMPT: &str = "Inspect this frozen demonstration codebase. Use codemode to list files and \
    count the lines containing the literal text TODO in each .rs file. The Python program should \
    return a compact mapping from file path to count, not the full files. Then give a brief \
    natural-language summary. The only outer tool is codemode({code: string}); its description \
    lists the inner Python functions. They are direct globals, not tools.name methods. Use value \
    comparisons, not object identity or process-dependent hashes. Do not request shell commands \
    or edit files. Finish with ordinary assistant text and no tool calls.";
const SCRIPT: &str = "counts = {}\nfor path in list_files():\n    if path.endswith('.rs'):\n        content = read_file(path=path)\n        counts[path] = sum(1 for line in content.splitlines() if 'TODO' in line)\ncounts";

fn files(changed: bool) -> BTreeMap<String, String> {
    BTreeMap::from([
        (
            "README.md".into(),
            "A tiny frozen demo, not the host filesystem.".into(),
        ),
        (
            "src/lib.rs".into(),
            if changed {
                "// TODO: handle overflow\n// TODO: handle cancellation\npub fn run() {}".into()
            } else {
                "// TODO: handle overflow\npub fn run() {}".into()
            },
        ),
        (
            "src/cache.rs".into(),
            "// TODO: test replay\nfn lookup() {}".into(),
        ),
    ])
}
fn tools(files: BTreeMap<String, String>, calls: Arc<AtomicUsize>) -> Vec<Arc<dyn Tool<Value>>> {
    let files = Arc::new(files);
    let listed = files.clone();
    let listed_calls = calls.clone();
    vec![
        Arc::new(FunctionTool::new(
            ToolSpec::new(
                "list_files",
                "List frozen relative file paths",
                json!({"type":"object","additionalProperties":false}),
            ),
            move |_| {
                listed_calls.fetch_add(1, Ordering::SeqCst);
                json!(listed.keys().collect::<Vec<_>>())
            },
        )),
        Arc::new(FunctionTool::new(
            ToolSpec::new(
                "read_file",
                "Read one frozen file as text; missing paths return an error object",
                json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}),
            ),
            move |args| {
                calls.fetch_add(1, Ordering::SeqCst);
                files
                    .get(args["path"].as_str().unwrap())
                    .map_or_else(|| json!({"error":"file not found"}), |text| json!(text))
            },
        )),
    ]
}

enum Model {
    Scripted,
    Live(OpenRouter),
}
impl Model {
    async fn complete(&self, request: &LlmRequest<Value>) -> Result<LlmCompletion<Value>> {
        match self {
            Self::Live(provider) => provider.complete(request).await,
            Self::Scripted => {
                let message = if let Some(result) =
                    request.messages.iter().rev().find(|m| m.role == Role::Tool)
                {
                    if result.content["ok"] != true {
                        return Err("scripted Python unexpectedly failed".into());
                    }
                    json!({"role":"assistant","content":format!("TODO lines per Rust file: {}", result.content["value"])})
                } else {
                    json!({"role":"assistant","content":null,"tool_calls":[{
                        "id":"inspect", "type":"function", "function":{"name":"codemode","arguments":json!({"code":SCRIPT}).to_string()}
                    }]})
                };
                decode(request, message)
            }
        }
    }
}

// Example-local provider client; the loop and adapter remain provider-neutral.
// Preserve complete assistant messages for continuation, but never attach raw
// reqwest/JSON errors or provider error bodies (which may expose credentials).
pub(crate) struct OpenRouter {
    client: Client,
    authorization: HeaderValue,
    model: String,
}
impl OpenRouter {
    pub(crate) fn new() -> Result<Self> {
        let key = match std::env::var("AGENT_API_KEY") {
            Ok(key) => key,
            Err(std::env::VarError::NotPresent) => {
                let home = std::env::var_os("HOME").ok_or("HOME is missing; set AGENT_API_KEY")?;
                std::fs::read_to_string(
                    PathBuf::from(home).join("secret/lockstep-loop.openrouter.key"),
                )
                .map_err(|_| "set AGENT_API_KEY or provide ~/secret/lockstep-loop.openrouter.key")?
            }
            Err(_) => return Err("AGENT_API_KEY is not valid text".into()),
        };
        if key.trim().is_empty() {
            return Err("API key is empty".into());
        }
        let mut authorization = HeaderValue::from_str(&format!("Bearer {}", key.trim()))
            .map_err(|_| "invalid API key header")?;
        authorization.set_sensitive(true);
        let client = Client::builder()
            .timeout(Duration::from_secs(300))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| "could not build provider client")?;
        Ok(Self {
            client,
            authorization,
            model: std::env::var("AGENT_MODEL")
                .unwrap_or_else(|_| "deepseek/deepseek-v4.1-flash".into()),
        })
    }
    pub(crate) async fn complete(
        &self,
        request: &LlmRequest<Value>,
    ) -> Result<LlmCompletion<Value>> {
        let response = self
            .client
            .post("https://openrouter.ai/api/v1/chat/completions")
            .header(AUTHORIZATION, self.authorization.clone())
            .json(&wire_request(request, &self.model)?)
            .send()
            .await
            .map_err(|_| "provider request failed or timed out")?;
        if !response.status().is_success() {
            return Err(format!("provider HTTP status {}", response.status().as_u16()).into());
        }
        let bytes = response
            .bytes()
            .await
            .map_err(|_| "provider body read failed or timed out")?;
        let body: Value =
            serde_json::from_slice(&bytes).map_err(|_| "provider returned invalid JSON")?;
        if !body["error"].is_null() {
            return Err("provider returned an error response".into());
        }
        let choices = body["choices"]
            .as_array()
            .filter(|v| v.len() == 1)
            .ok_or("provider must return one choice")?;
        let choice = &choices[0];
        if choice["index"] != 0 {
            return Err("invalid choice index".into());
        }
        let completion = decode(request, choice["message"].clone())?;
        let expected_finish = if completion.tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        if choice["finish_reason"] != expected_finish {
            return Err("provider response was incomplete or inconsistent".into());
        }
        Ok(completion)
    }
}
fn wire_request(request: &LlmRequest<Value>, model: &str) -> Result<Value> {
    let messages: Vec<_> = request.messages.iter().map(|message| -> Result<Value> {
        let text = || message.content.as_str().map(str::to_owned).unwrap_or_else(|| message.content.to_string());
        Ok(match message.role {
            Role::System => json!({"role":"system","content":text()}),
            Role::User => json!({"role":"user","content":text()}),
            Role::Assistant => message.content.clone(), // Includes provider reasoning/signatures.
            Role::Tool => json!({"role":"tool","tool_call_id":message.tool_call_id.as_deref().ok_or("tool message has no call ID")?,"content":text()}),
        })
    }).collect::<Result<_>>()?;
    let tools: Vec<_> = request
        .tools
        .iter()
        .map(|tool| {
            json!({"type":"function", "function":{
                "name":tool.name,"description":tool.description,"parameters":tool.parameters
            }})
        })
        .collect();
    Ok(json!({"model":model,"stream":false,"messages":messages,"tools":tools}))
}
fn decode(request: &LlmRequest<Value>, message: Value) -> Result<LlmCompletion<Value>> {
    if message["role"] != "assistant"
        || !message["refusal"].is_null()
        || !message["function_call"].is_null()
        || !(message["content"].is_string() || message["content"].is_null())
    {
        return Err("unsupported provider assistant message".into());
    }
    let mut calls = vec![];
    let mut ids = std::collections::HashSet::new();
    if !message["tool_calls"].is_null() {
        for call in message["tool_calls"]
            .as_array()
            .ok_or("invalid tool calls")?
        {
            let id = call["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("missing call ID")?;
            let name = call["function"]["name"]
                .as_str()
                .ok_or("missing tool name")?;
            if call["type"] != "function"
                || !ids.insert(id)
                || !request.tools.iter().any(|tool| tool.name == name)
            {
                return Err("invalid or unadvertised tool call".into());
            }
            let args: Value = serde_json::from_str(
                call["function"]["arguments"]
                    .as_str()
                    .ok_or("tool arguments must be JSON text")?,
            )
            .map_err(|_| "invalid tool argument JSON")?;
            if !args.is_object() {
                return Err("tool arguments must be an object".into());
            }
            calls.push(ToolCall::new(id, name, args));
        }
    }
    if calls.is_empty() && !message["content"].is_string() {
        return Err("empty assistant response".into());
    }
    Ok(LlmCompletion {
        request_id: request.request_id.clone(),
        content: message,
        tool_calls: calls,
    })
}

struct Summary {
    answer: String,
    fresh_model_calls: usize,
    code_executions: usize,
}
async fn investigate(
    agent: &Agent<Value, String>,
    model: &Model,
    tool: &CodeModeTool,
    environment: &str,
    verbose: bool,
) -> Result<Summary> {
    let mut run = agent.start(
        vec![environment.into()],
        RunOptions {
            feedback: None,
            budget: Some(Budget::new(20, |_| json!({"budget_exhausted":true}))),
        },
    )?;
    let mut fresh_model_calls = 0;
    let mut code_executions = 0;
    while !run.is_done() {
        match run.next_request(RequestKind::Any).ok_or("loop stalled")? {
            Request::Llm(request) => {
                fresh_model_calls += 1;
                run.complete(Completion::Llm(model.complete(&request).await?))?;
            }
            Request::Tool(request) => {
                if request.tool_call.name != "codemode" || request.env_ids != [environment] {
                    return Err("unexpected tool routing".into());
                }
                code_executions += 1;
                if verbose {
                    println!("  codemode arguments: {}", request.tool_call.args);
                }
                let output = tool.execute(&request.tool_call.args).await?;
                if verbose {
                    println!("  codemode result: {output}");
                }
                run.complete(Completion::Tool(ToolCompletion {
                    request_id: request.request_id,
                    results: vec![(environment.into(), output)],
                }))?;
            }
        }
    }
    let result = run.result()?;
    let answer = result.results[environment]["content"]
        .as_str()
        .ok_or("no completed answer (possibly turn budget exhausted)")?
        .to_owned();
    Ok(Summary {
        answer,
        fresh_model_calls,
        code_executions,
    })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let mut live = false;
    let mut worker = std::env::var_os("MONTY_BIN").map(PathBuf::from);
    let mut positional = false;
    for arg in std::env::args_os().skip(1) {
        if arg == "--help" {
            println!(
                "Usage: cargo run --example codemode -- [/absolute/path/to/monty] [--live]\nMONTY_BIN may supply the worker path. Default: scripted model, real sandbox, no credentials.\n--live: paid OpenRouter requests using AGENT_API_KEY or ~/secret/lockstep-loop.openrouter.key; AGENT_MODEL selects the model."
            );
            return Ok(());
        } else if arg == "--live" {
            live = true;
        } else if arg.to_string_lossy().starts_with('-') || positional {
            return Err("unknown argument; use --help".into());
        } else {
            worker = Some(arg.into());
            positional = true;
        }
    }
    let worker = worker.ok_or("provide an absolute worker path or set MONTY_BIN")?;
    let model = if live {
        Model::Live(OpenRouter::new()?)
    } else {
        Model::Scripted
    };
    match &model {
        Model::Live(provider) => {
            println!("Live OpenRouter model: {} (paid requests)", provider.model)
        }
        Model::Scripted => println!("Scripted model + real Monty sandbox (no API requests)"),
    }
    let factory = CodeModeFactory::new(worker, Limits::default()).await?;
    let spec = factory
        .tool(tools(files(false), Arc::new(AtomicUsize::new(0))))?
        .spec();
    let agent = Agent::with_comparison_key(
        AgentConfig::new(vec![MessageEnvelope::user(json!(PROMPT))], vec![spec]),
        |v: &Value| v.to_string(),
    )?;
    for (environment, changed, expected_calls) in [
        ("initial", false, 2),
        ("identical", false, 0),
        ("changed", true, 1),
    ] {
        println!("\n== {environment} ==");
        let calls = Arc::new(AtomicUsize::new(0));
        let tool = factory.tool(tools(files(changed), calls.clone()))?;
        let result = investigate(&agent, &model, &tool, environment, true).await?;
        println!(
            "{}\n  fresh model calls={}, code executions={}, inner host calls={}",
            result.answer,
            result.fresh_model_calls,
            result.code_executions,
            calls.load(Ordering::SeqCst)
        );
        if !live {
            assert_eq!(result.fresh_model_calls, expected_calls);
        }
    }
    factory.close().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> LlmRequest<Value> {
        LlmRequest {
            request_id: "request".into(),
            branch_id: "private-branch".into(),
            env_ids: vec!["private-environment".into()],
            messages: vec![MessageEnvelope::user(json!(PROMPT))],
            tools: vec![ToolSpec::new(
                "codemode",
                "Python",
                json!({"type":"object"}),
            )],
            metadata: Default::default(),
            stats: lockstep_loop::RequestStats {
                depth: 0,
                split_depth: 0,
                seq: 0,
            },
        }
    }
    #[test]
    fn provider_messages_keep_assistant_metadata_and_hide_routing_context() -> Result<()> {
        let mut request = request();
        let raw = json!({"role":"assistant","content":null,"reasoning_details":[{"type":"reasoning.encrypted","data":"signature"}],
            "tool_calls":[{"id":"c","type":"function","function":{"name":"codemode","arguments":"{\"code\":\"1+1\"}"}}]});
        let completion = decode(&request, raw.clone())?;
        request.messages.push(MessageEnvelope::assistant(
            completion.content,
            completion.tool_calls,
        ));
        request
            .messages
            .push(MessageEnvelope::tool(json!({"ok":true,"value":2}), "c"));
        let body = wire_request(&request, "test-model")?;
        assert_eq!(body["messages"][1], raw);
        assert_eq!(body["messages"][2]["content"], "{\"ok\":true,\"value\":2}");
        assert!(!body.to_string().contains("private-"));
        for message in [
            json!({"role":"assistant","content":null}),
            json!({"role":"user","content":"secret"}),
            json!({"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"codemode","arguments":"secret malformed JSON"}}]}),
        ] {
            assert!(
                !decode(&request, message)
                    .unwrap_err()
                    .to_string()
                    .contains("secret")
            );
        }
        Ok(())
    }
    #[tokio::test]
    #[ignore = "requires MONTY_BIN pointing to a native Monty 1.7.0 worker; no API calls"]
    async fn scripted_investigation_replays_and_detects_changed_files() -> Result<()> {
        let factory = CodeModeFactory::new(
            std::env::var_os("MONTY_BIN").ok_or("set MONTY_BIN")?,
            Limits::default(),
        )
        .await?;
        let spec = factory
            .tool(tools(files(false), Arc::new(AtomicUsize::new(0))))?
            .spec();
        let agent = Agent::with_comparison_key(
            AgentConfig::new(vec![MessageEnvelope::user(json!(PROMPT))], vec![spec]),
            |v: &Value| v.to_string(),
        )?;
        for (id, changed, fresh) in [
            ("initial", false, 2),
            ("same", false, 0),
            ("changed", true, 1),
        ] {
            let calls = Arc::new(AtomicUsize::new(0));
            let tool = factory.tool(tools(files(changed), calls.clone()))?;
            let result = investigate(&agent, &Model::Scripted, &tool, id, false).await?;
            assert_eq!(result.fresh_model_calls, fresh);
            assert_eq!(result.code_executions, 1);
            assert_eq!(calls.load(Ordering::SeqCst), 3);
            assert!(result.answer.contains(if changed {
                "\"src/lib.rs\":2"
            } else {
                "\"src/lib.rs\":1"
            }));
        }
        factory.close().await;
        Ok(())
    }
}
