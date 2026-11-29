//! Provider-free demo: cargo run --example sandbox -- /absolute/path/to/monty
use lockstep_loop::{FunctionTool, Tool, ToolSpec};
use lockstep_loop_monty::{CodeModeFactory, Limits};
use serde_json::{Value, json};
use std::sync::Arc;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let worker = std::env::args_os()
        .nth(1)
        .ok_or("pass an absolute path to a Monty 1.7.0 executable")?;
    let factory = CodeModeFactory::new(worker, Limits::default()).await?;
    for (environment, ratings) in [
        ("first", vec![4, 7, 9]),
        ("same", vec![4, 7, 9]),
        ("changed", vec![2, 3, 4]),
    ] {
        // The environment is captured by the host, never selected by Python.
        let read: Arc<dyn Tool<Value>> = Arc::new(FunctionTool::new(
            ToolSpec::new(
                "read_ratings",
                "Read this environment's frozen ratings",
                json!({"type":"object", "additionalProperties":false}),
            ),
            move |_| json!(ratings),
        ));
        let codemode = factory.tool([read])?;
        let result = codemode.execute(&json!({"code":
            "ratings = read_ratings()\n{'count': len(ratings), 'passing': sum(1 for rating in ratings if rating >= 5)}"
        })).await?;
        println!("{environment}: {result}");
    }
    factory.close().await;
    Ok(())
}
