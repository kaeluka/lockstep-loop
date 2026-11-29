//! Paid OpenRouter prompt-compatibility probe, NOT a framework runtime migration.
//! Reads original prompt constants from agent-framework/examples/research.rs.
//! cargo run --example prompt_probe -- /path/to/agent-framework/examples/research.rs
//! Requires MONTY_BIN; credentials/model selection match the codemode example.
//!
//! Only codemode is advertised. The native callback validates/captures final_answer;
//! this probe stops after that program completes. It does not implement framework
//! termination, persistence, replay, or native dynamic-child provenance.
#[allow(dead_code)]
#[path = "codemode.rs"]
mod demo;

use lockstep_loop::{FunctionTool, LlmRequest, MessageEnvelope, RequestStats, Tool, ToolSpec};
use lockstep_loop_monty::{CodeModeFactory, Limits};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const DOCUMENT: &str = "The study reports a measurable benefit, with a small sample size.";

// These existing constants are single-line, JSON-compatible Rust string literals.
// Read the source rather than silently replacing their text with probe prompts.
fn original_prompt(source: &str, name: &str) -> Result<String> {
    let prefix = format!("const {name}: &str = ");
    let literal = source
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .and_then(|line| line.strip_suffix(';'))
        .ok_or("original prompt constant not found")?;
    Ok(serde_json::from_str(literal)?)
}
fn final_schema(pending: bool) -> Value {
    let evidence = json!({"type":"object", "properties":{
        "summary":{"type":"string"}, "sources":{"type":"array","items":{"type":"string"}}
    }, "required":["summary","sources"]});
    let judgment = json!({"oneOf":[
        {"type":"object", "properties":{"status":{"const":"pending"}}, "required":["status"]},
        {"type":"object", "properties":{
            "status":{"const":"compared"}, "preferred":{"enum":["production","candidate","tie"]},
            "candidate_is_acceptable":{"type":"boolean"}, "rationale":{"type":"string"},
            "production_issues":{"type":"array","items":{"type":"string"}},
            "candidate_issues":{"type":"array","items":{"type":"string"}}
        }, "required":["status","preferred","candidate_is_acceptable","rationale","production_issues","candidate_issues"]}
    ]});
    json!({"type":"object","properties":{"value":if pending {judgment} else {evidence}},"required":["value"],"additionalProperties":false})
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let source_path = std::env::args_os()
        .nth(1)
        .ok_or("pass the original examples/research.rs source path; this probe incurs API usage")?;
    let source = std::fs::read_to_string(source_path)?;
    let worker =
        std::env::var_os("MONTY_BIN").ok_or("set MONTY_BIN to the absolute worker path")?;
    let provider = demo::OpenRouter::new()?;
    let factory = CodeModeFactory::new(worker, Limits::default()).await?;
    for (name, pending) in [("EVIDENCE_PROMPT", false), ("PENDING_JUDGMENT", true)] {
        let prompt = original_prompt(&source, name)?;
        println!("\n{name}, original text: {prompt}");
        let submitted = Arc::new(Mutex::new(Vec::new()));
        let captured = submitted.clone();
        let reads = Arc::new(AtomicUsize::new(0));
        let read_calls = reads.clone();
        let read: Arc<dyn Tool<Value>> = Arc::new(FunctionTool::new(
            ToolSpec::new(
                "read_document",
                "Read an archived document by name",
                json!({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}),
            ),
            move |args| {
                read_calls.fetch_add(1, Ordering::SeqCst);
                if args["name"] == "study.txt" {
                    json!({"status":"found","text":DOCUMENT})
                } else {
                    json!({"status":"not_found"})
                }
            },
        ));
        let submit: Arc<dyn Tool<Value>> = Arc::new(FunctionTool::new(
            ToolSpec::new(
                "final_answer",
                "Submit the final typed asset. This function is called inside Python: final_answer(value=...). Use its own codemode call, with no other host functions in that program. Its successful invocation finishes the task; do not invoke it as a separate model tool.",
                final_schema(pending),
            ),
            move |args| {
                captured.lock().unwrap().push(args["value"].clone());
                json!({"submitted":true})
            },
        ));
        let tool = factory.tool([read, submit])?;
        let mut messages = vec![MessageEnvelope::user(json!(prompt))];
        let mut completed = false;
        for turn in 1..=8 {
            let request = LlmRequest {
                request_id: turn.to_string(),
                branch_id: "probe".into(),
                env_ids: vec!["frozen-study".into()],
                messages: messages.clone(),
                tools: vec![tool.spec()],
                metadata: Default::default(),
                stats: RequestStats {
                    depth: 0,
                    split_depth: 0,
                    seq: turn,
                },
            };
            let response = provider.complete(&request).await?;
            if response.tool_calls.is_empty() {
                return Err("model ended without using final_answer inside codemode".into());
            }
            if response
                .tool_calls
                .iter()
                .any(|call| call.name != "codemode")
            {
                return Err("model attempted a direct tool call".into());
            }
            messages.push(MessageEnvelope::assistant(
                response.content,
                response.tool_calls.clone(),
            ));
            let outer_calls = response.tool_calls.len();
            for call in response.tool_calls {
                println!("  turn {turn}, {}: {}", call.name, call.args);
                let reads_before = reads.load(Ordering::SeqCst);
                let output = tool.execute(&call.args).await?;
                println!("  result: {output}");
                messages.push(MessageEnvelope::tool(output.clone(), call.id));
                let values = submitted.lock().unwrap();
                if !values.is_empty() {
                    if values.len() != 1
                        || outer_calls != 1
                        || reads.load(Ordering::SeqCst) != reads_before
                        || output["ok"] != true
                    {
                        return Err("submission was not a sole successful final program".into());
                    }
                    let value = &values[0];
                    let read_count = reads.load(Ordering::SeqCst);
                    if pending {
                        if value != &json!({"status":"pending"}) || read_count != 0 {
                            return Err("pending prompt was not respected".into());
                        }
                    } else if read_count == 0
                        || value["sources"] != json!(["study.txt"])
                        || value["summary"].as_str().is_none_or(str::is_empty)
                    {
                        return Err("missing evidence read, citation or summary".into());
                    }
                    println!(
                        "  PASS: {turn} model calls, {read_count} document reads; submitted {value}"
                    );
                    completed = true;
                }
            }
            if completed {
                break;
            }
        }
        if !completed {
            return Err("probe exceeded eight model calls".into());
        }
    }
    factory.close().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_prompt_is_not_rewritten() -> Result<()> {
        let source = "const PENDING_JUDGMENT: &str = \"Submit final_answer with value {\\\"status\\\":\\\"pending\\\"}.\";";
        assert_eq!(
            original_prompt(source, "PENDING_JUDGMENT")?,
            "Submit final_answer with value {\"status\":\"pending\"}."
        );
        assert!(original_prompt(source, "MISSING").is_err());
        Ok(())
    }
}
