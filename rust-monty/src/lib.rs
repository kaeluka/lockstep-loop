#![doc = include_str!("../README.md")]
//! Optional Monty-backed code-mode tool execution.
//!
//! The caller still executes lockstep's tool requests. This crate does not modify
//! conversation semantics, group interpreters, or add a persistent REPL.
mod codec;
mod host;
mod typed;

pub use host::{HostFuture, HostLimits, TypedHostFuture};
pub use typed::{HostReference, HostValue};

/// Stable wire-value semantics for capability documentation and cache compatibility.
/// Tuples become arrays; signed-i64 dictionary keys become collision-checked strings.
pub const JSON_ENCODING: &str = "python-json-v2";

use lockstep_loop::{Tool, ToolSpec};
use monty_pool::{
    Checkout, Pool, PoolConfig, PoolError, ReplConfig, ResumeValue, TurnEvent, on_print_sync,
};
use monty_types::{
    DateTimeSource, ExcType, MontyException, MontyObject, OsPolicy, RandomSeed, RandomStart,
    ResourceLimits, SleepMode,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    panic::AssertUnwindSafe,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

/// Independent of the loop's assistant-turn budget. Host callbacks remain trusted
/// Rust: a blocking synchronous callback or future poll cannot be preempted by
/// these deadlines.
#[derive(Clone, Debug)]
pub struct Limits {
    pub memory_bytes: usize,
    pub source_bytes: usize,
    /// Maximum encoded JSON size for a callback argument/result or final value.
    /// Typed host values charge 96 bytes per reference leaf; all named inputs
    /// share one budget. A typed run's reference registry has a separate allowance
    /// of this size, reserved from shared retained-state capacity while live.
    pub value_bytes: usize,
    /// Counts every suspension, including denied calls and unresolved names.
    pub suspensions: usize,
    pub execution_time: Duration,
    /// Whole invocation deadline, including pool checkout and host round trips.
    /// All host entrypoints exclude time inside the async host callback, but charge
    /// all active segments (including checkout, dump, terminate and restore).
    /// Checked between synchronous host callbacks, not inside them.
    pub wall_time: Duration,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            memory_bytes: 64 * 1024 * 1024,
            source_bytes: 64 * 1024,
            value_bytes: 256 * 1024,
            suspensions: 100,
            execution_time: Duration::from_secs(2),
            wall_time: Duration::from_secs(10),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid code-mode configuration: {0}")]
    Configuration(String),
    #[error("sandbox transport/execution failed: {0}")]
    Sandbox(#[from] PoolError),
    #[error("code-mode wall deadline exceeded")]
    Deadline,
    #[error("code-mode limit exceeded: {0}")]
    Limit(&'static str),
    #[error("host callback failed: {0}")]
    Host(String),
    /// A caller-identified invalid request, not an unforeseen callback failure.
    #[error("invalid host request: {0}")]
    HostRequest(String),
    /// Only the direct reference callback of `run_with_callable_host` can raise
    /// a catchable Python `ValueError` this way. The message is script-visible.
    #[error("host reference call rejected: {0}")]
    CallRejected(String),
    #[error("host tool {0:?} panicked")]
    HostPanic(String),
    #[error("host tool returned an unsupported JSON value: {0}")]
    HostValue(String),
    /// The callback succeeded, but its result exceeds JSON byte/depth admission.
    #[error("host tool result exceeds JSON value limit: {0}")]
    HostValueLimit(String),
    #[error("unsupported program input: {0}")]
    InputValue(String),
    #[error("Python program failed: {0}")]
    Python(String),
    #[error("Monty execution pool is closed")]
    Closed,
}

impl Error {
    /// Whether a caller may expose this failure as feedback for a newly authored
    /// program. This does not retry/resume the failed program or roll back host
    /// effects. Unknown native errors, panics, input/configuration failures and
    /// worker/shared-resource failures remain fatal. Callers must still respect
    /// owned child failure scopes and their normal model-request budgets.
    pub fn is_correctable(&self) -> bool {
        matches!(
            self,
            Self::Python(_) | Self::HostRequest(_) | Self::HostValueLimit(_)
        )
    }

    fn host_value(error: codec::EncodingError) -> Self {
        match error {
            codec::EncodingError::Limit(message) => Self::HostValueLimit(message),
            codec::EncodingError::Unsupported(message) => Self::HostValue(message),
        }
    }
}

/// Shared local worker pool. Tools made by it bind their own environment-local
/// callbacks. Every invocation gets a new session and a fresh worker process.
#[derive(Clone)]
pub struct CodeModeFactory {
    pool: Arc<Pool>,
    limits: Limits,
    closed: Arc<AtomicBool>,
    host_retained_state: Arc<tokio::sync::Semaphore>,
    host_limits: HostLimits,
}
impl CodeModeFactory {
    /// `worker` must be an explicitly selected, trusted Monty 1.7.0 executable.
    /// No PATH lookup, remote execution, filesystem mounts, or host OS handlers.
    pub async fn new(worker: impl AsRef<Path>, limits: Limits) -> Result<Self, Error> {
        Self::new_with_host_limits(worker, limits, HostLimits::default()).await
    }

    /// Configure worker capacity and temporary suspended-state admission
    /// independently of interpreter limits. The immutable policy and its
    /// capacities are shared by all clones. Workers are always created lazily.
    pub async fn new_with_host_limits(
        worker: impl AsRef<Path>,
        limits: Limits,
        host_limits: HostLimits,
    ) -> Result<Self, Error> {
        host_limits.validate()?;
        let worker = worker.as_ref();
        if !worker.is_absolute() || !worker.is_file() {
            return Err(Error::Configuration(
                "supply an absolute path to a trusted Monty worker".into(),
            ));
        }
        if limits.memory_bytes == 0
            || limits.source_bytes == 0
            || limits.value_bytes == 0
            || limits.suspensions == 0
            || limits.execution_time.is_zero()
            || limits.wall_time.is_zero()
        {
            return Err(Error::Configuration("all limits must be nonzero".into()));
        }
        let mut config = PoolConfig::subprocess(worker);
        config.min_processes = 0;
        config.max_processes = host_limits.max_processes;
        config.max_checkouts_per_worker = Some(1);
        config.checkout_timeout = Some(limits.wall_time);
        config.request_timeout = Some(limits.wall_time);
        config.max_decode_bytes = 8 * 1024 * 1024;
        config.stream_async_calls = false;
        config.auto_resume = false;
        Ok(Self {
            pool: Arc::new(Pool::new(config).await?),
            limits,
            closed: Arc::new(AtomicBool::new(false)),
            host_retained_state: Arc::new(tokio::sync::Semaphore::new(
                host_limits.retained_state_bytes,
            )),
            host_limits,
        })
    }

    /// Worker and temporary-state policy. Capacities are shared across clones;
    /// this accessor does not report current usage.
    pub fn host_limits(&self) -> &HostLimits {
        &self.host_limits
    }

    /// Wrap an explicit allowlist of ordinary, environment-bound JSON tools.
    /// Native `SubagentTool`s are deliberately not accepted. Use identical specs
    /// across environments, and keep observations stable and read-only.
    pub fn tool(
        &self,
        tools: impl IntoIterator<Item = Arc<dyn Tool<Value>>>,
    ) -> Result<CodeModeTool, Error> {
        let mut bindings = BTreeMap::new();
        let mut manifest = Vec::new();
        for tool in tools {
            let spec = tool.spec();
            if !python_name(&spec.name) || spec.name == "codemode" {
                return Err(Error::Configuration(format!(
                    "invalid Python tool name {:?}",
                    spec.name
                )));
            }
            let validator = jsonschema::validator_for(&spec.parameters).map_err(|_| {
                Error::Configuration(format!("invalid argument schema for {:?}", spec.name))
            })?;
            let name = spec.name.clone();
            if bindings
                .insert(name.clone(), Binding { tool, validator })
                .is_some()
            {
                return Err(Error::Configuration(format!(
                    "duplicate tool name {name:?}"
                )));
            }
            manifest.push(spec);
        }
        // The actual embedded API is structural configuration, not a manual cache
        // namespace. Keep it in the advertised spec so different allowlists cannot
        // silently reuse the same tool descriptor.
        let signatures = manifest
            .iter()
            .map(|spec| {
                let fields = spec
                    .parameters
                    .get("properties")
                    .and_then(Value::as_object)
                    .filter(|fields| fields.keys().all(|name| python_name(name)))
                    .map(|fields| {
                        fields
                            .keys()
                            .map(|name| format!("{name}=..."))
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_else(|| "**arguments".into());
                format!("- {}({fields})", spec.name)
            })
            .collect::<Vec<_>>()
            .join("\n");
        let description = format!(
            "PYTHON CODE EXECUTION (not JavaScript). Send exactly {{\"code\": \"Python source\"}}.\n\n\
             HOW TO CALL FUNCTIONS:\n\
             All functions listed below are Python globals, NOT separate model-facing tools. \
             When your task names one, invoke it inside the code string, including any listed \
             submission or delegation function. Prefer keyword arguments: a function f with \
             argument x is called as f(x=1), NOT await functions.f({{x:1}}). \
             There is no functions namespace, tools namespace, require(), const, let or await. \
             Do not import the provided functions. Use Python True, False and None. \
             A single dict argument also works, but positional field ordering is not inferred.\n\n\
             HOW TO RETURN RESULTS:\n\
             Leave the desired value or function call as the LAST EXPRESSION. Do NOT print it: \
             stdout is discarded. An assignment alone returns None; follow it with the variable \
             name as a final expression. Inner functions return their actual JSON data as \
             Python dicts/lists/scalars: use result['key'], not result.key. Only the OUTER \
             codemode response wraps that final expression in {{ok:true,value:...}}.\n\n\
             PYTHON SIGNATURES (replace ... with values matching the schemas below):\n{signatures}\n\n\
             SANDBOX:\n\
             Every invocation is fresh. No ambient files, environment variables, network, dynamic imports \
             from the host, or subprocesses are granted. Clock is fixed at Unix epoch; \
             random is seeded with zero; OS calls and sleeps are denied. Programs must depend \
             only on their inputs and tool results. Avoid hash(), id(), identity-sensitive \
             operations or other process-dependent behavior: this sandbox does not prove purity. No persistent \
             variables or asynchronous host functions. Integers must fit signed 64 bits; \
             floats must be finite; lists/tuples serialize as JSON arrays, and dictionary \
             integer keys serialize as decimal strings (collisions are errors). Other \
             dictionary key types are unsupported; keyword names remain strings. Nested \
             values are capped at depth 32. Results are {{ok:true,value:...}} or {{ok:false,error:...}} for Python \
             errors. Limits: source {} bytes, each JSON value {} bytes, {} suspensions, \
             {} ms sandbox execution, {} ms total wall time, {} bytes sandbox memory. \
             Tool API (names, descriptions, JSON argument schemas): {}",
            self.limits.source_bytes,
            self.limits.value_bytes,
            self.limits.suspensions,
            self.limits.execution_time.as_millis(),
            self.limits.wall_time.as_millis(),
            self.limits.memory_bytes,
            serde_json::to_string(&manifest).expect("tool specs serialize")
        );
        Ok(CodeModeTool {
            factory: self.clone(),
            bindings,
            spec: ToolSpec::new(
                "codemode",
                description,
                json!({"type":"object", "properties":{"code":{"type":"string", "description":"Python source, NOT JavaScript. Call the documented Python globals directly using keyword arguments. No functions/tools namespace, require, or await. Return a value with the last expression, not print()."}}, "required":["code"], "additionalProperties":false}),
            ),
        })
    }

    /// Execute a tool-free program with JSON data injected as the Python global
    /// `input`. Return its JSON-compatible last expression directly, not a tool
    /// result envelope. No host functions or ambient capabilities are supplied.
    /// Syntax/runtime errors and unsupported return values are failures here.
    /// Input is transferred as data, never interpolated into Python source.
    ///
    /// This isolates effects, not arbitrary Python nondeterminism: the caller
    /// must still avoid process-dependent hashing/identity (see the README).
    pub async fn run_pure(&self, source: &str, input: &Value) -> Result<Value, Error> {
        let input = codec::from_json(input, self.limits.value_bytes).map_err(Error::InputValue)?;
        let result = self
            .tool([])?
            .execute_source(source, vec![("input".into(), input)])
            .await?;
        if result["ok"] == true {
            Ok(result["value"].clone())
        } else {
            Err(Error::Python(
                result["error"]
                    .as_str()
                    .unwrap_or("unsupported Python result")
                    .into(),
            ))
        }
    }

    /// Close the pool after all executions finish. Future executions through any
    /// clone fail. Dropped executions discard their checkout; this is not rollback
    /// of arbitrary host callback effects.
    pub async fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.pool.close().await;
    }
}

struct Binding {
    tool: Arc<dyn Tool<Value>>,
    validator: jsonschema::Validator,
}

/// Async, fallible executor with a normal lockstep `ToolSpec`. It intentionally
/// does not implement the synchronous, infallible `Tool<Value>` convenience trait:
/// infrastructure failures must not silently become cached tool observations.
pub struct CodeModeTool {
    factory: CodeModeFactory,
    bindings: BTreeMap<String, Binding>,
    spec: ToolSpec,
}
impl CodeModeTool {
    pub fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    /// Execute once for the environment captured by this tool's callbacks.
    /// The caller submits the returned JSON in `ToolCompletion`. Propagate `Err`
    /// rather than publishing it as evidence; syntax/runtime Python errors alone
    /// are ordinary `{ok:false,error:...}` results the model can correct.
    pub async fn execute(&self, args: &Value) -> Result<Value, Error> {
        let code = args
            .as_object()
            .filter(|object| object.len() == 1)
            .and_then(|object| object.get("code"))
            .and_then(Value::as_str);
        let Some(code) = code else {
            return Ok(script_error(
                "expected exactly {code: string}",
                self.factory.limits.value_bytes,
            ));
        };
        self.execute_source(code, vec![]).await
    }

    async fn execute_source(
        &self,
        code: &str,
        inputs: Vec<(String, MontyObject)>,
    ) -> Result<Value, Error> {
        if self.factory.closed.load(Ordering::Acquire) {
            return Err(Error::Closed);
        }
        if code.len() > self.factory.limits.source_bytes {
            return Err(Error::Limit("source bytes"));
        }
        tokio::time::timeout(
            self.factory.limits.wall_time,
            self.run(code.to_owned(), inputs),
        )
        .await
        .map_err(|_| Error::Deadline)?
    }

    async fn run(&self, code: String, inputs: Vec<(String, MontyObject)>) -> Result<Value, Error> {
        let limits = &self.factory.limits;
        let config = ReplConfig {
            script_name: "codemode.py".into(),
            limits: Some(ResourceLimits {
                max_memory: Some(limits.memory_bytes),
                max_feed_duration: Some(limits.execution_time),
                max_turn_duration: Some(limits.execution_time),
                max_recursion_depth: 100,
                max_suspensions: limits.suspensions,
                ..Default::default()
            }),
            os_policy: OsPolicy {
                datetime: DateTimeSource::Fixed {
                    unix_seconds: 0,
                    microsecond: 0,
                },
                random_start: RandomStart::Seed(RandomSeed::Int(0.into())),
                sleep: SleepMode::CallHost,
                ..Default::default()
            },
            stream_async_calls: false,
            ..Default::default()
        };
        let mut session = self.factory.pool.checkout(&config).await?;
        let result = self.drive(&mut session, code, inputs).await;
        // Never reuse interpreter state, including after exceptions/resource limits.
        // On cancellation Drop requests worker termination; on normal paths await it.
        let _ = session.terminate().await;
        match result {
            Err(Error::Sandbox(PoolError::Runtime(error))) if is_python_exception(&error) => {
                Ok(script_error(&error.to_string(), limits.value_bytes))
            }
            other => other,
        }
    }

    async fn drive(
        &self,
        session: &mut Checkout,
        code: String,
        mut inputs: Vec<(String, MontyObject)>,
    ) -> Result<Value, Error> {
        inputs.extend(
            self.bindings
                .keys()
                .map(|name| (name.clone(), MontyObject::function(name.clone(), None))),
        );
        let mut discard_print = on_print_sync(|_, _| {});
        let mut event = session
            .feed(code, inputs, vec![], true, &mut discard_print)
            .await?;
        let mut suspensions = 0;
        loop {
            if let TurnEvent::Complete(value) = event {
                return Ok(
                    match codec::to_json(value.as_ref(), self.factory.limits.value_bytes) {
                        Ok(value) => json!({"ok":true,"value":value}),
                        Err(error) => script_error(&error, self.factory.limits.value_bytes),
                    },
                );
            }
            suspensions += 1;
            if suspensions > self.factory.limits.suspensions {
                return Err(Error::Limit("suspensions"));
            }
            event = match event {
                TurnEvent::FunctionCall {
                    function_name,
                    args,
                    object_id,
                    ..
                } => {
                    let value = if object_id.is_some() {
                        ResumeValue::NotFound
                    } else if let Some(binding) = self.bindings.get(&function_name) {
                        match codec::arguments(&args, self.factory.limits.value_bytes) {
                            Ok(args) if binding.validator.is_valid(&args) => {
                                let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                                    binding.tool.call(&args)
                                }))
                                .map_err(|_| Error::HostPanic(function_name))?;
                                ResumeValue::Return(
                                    codec::from_json_classified(
                                        &result,
                                        self.factory.limits.value_bytes,
                                    )
                                    .map_err(Error::host_value)?,
                                )
                            }
                            Ok(_) => ResumeValue::Error(MontyException::new(
                                ExcType::TypeError,
                                Some("arguments do not match the advertised tool schema".into()),
                            )),
                            Err(error) => ResumeValue::Error(MontyException::new(
                                ExcType::TypeError,
                                Some(error),
                            )),
                        }
                    } else {
                        ResumeValue::NotFound
                    };
                    session.resume(value, &mut discard_print).await?
                }
                TurnEvent::NameLookup { .. } => {
                    session.resume_name_lookup(None, &mut discard_print).await?
                }
                TurnEvent::OsCall { .. } => {
                    session
                        .resume(ResumeValue::NotHandled, &mut discard_print)
                        .await?
                }
                TurnEvent::ResolveFutures { .. } => {
                    return Err(Error::Configuration(
                        "asynchronous host calls are not supported".into(),
                    ));
                }
                TurnEvent::Complete(_) => unreachable!(),
            };
        }
    }
}

fn script_error(message: &str, max_bytes: usize) -> Value {
    // Error text may contain arbitrarily long Python values. Keep a bounded UTF-8
    // prefix and make truncation explicit; never return an unbounded traceback.
    let mut end = message.len().min(max_bytes);
    while !message.is_char_boundary(end) {
        end -= 1;
    }
    json!({"ok":false, "error":&message[..end], "truncated":end < message.len()})
}

/// Monty 1.7 also uses RuntimeError for protocol/frame failures and forced
/// suspension-budget aborts. The latter even has Python frames. Its public error
/// does not carry a reliable origin discriminator, so keep this ambiguous class
/// fatal rather than parsing diagnostic text or weakening upstream resource limits.
fn is_python_exception(exception: &MontyException) -> bool {
    !matches!(
        exception.exc_type(),
        ExcType::MemoryError | ExcType::TimeoutError | ExcType::RuntimeError
    )
}

fn python_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && ![
            "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
            "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
            "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
            "return", "try", "while", "with", "yield",
        ]
        .contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn factory_validates_names_schemas_and_advertises_the_allowlist() {
        use lockstep_loop::FunctionTool;
        // min_processes=0: the placeholder executable is never launched here.
        let factory = CodeModeFactory::new(std::env::current_exe().unwrap(), Limits::default())
            .await
            .unwrap();
        let make = |name: &str, schema: Value| -> Arc<dyn Tool<Value>> {
            Arc::new(FunctionTool::new(
                ToolSpec::new(name, "test", schema),
                |_| Value::Null,
            ))
        };
        for name in ["codemode", "for", "a-b", "__import__"] {
            assert!(
                factory
                    .tool([make(name, json!({"type":"object"}))])
                    .is_err()
            );
        }
        assert!(
            factory
                .tool([make("read", json!({"type":"invalid"}))])
                .is_err()
        );
        assert!(
            factory
                .tool([make("read", json!({"$ref":"file:///not-a-schema"}))])
                .is_err()
        );
        assert!(
            factory
                .tool([make("read", json!({})), make("read", json!({}))])
                .is_err()
        );
        let a = factory
            .tool([make("read", json!({"type":"object"}))])
            .unwrap()
            .spec();
        let b = factory
            .tool([make("other", json!({"type":"object"}))])
            .unwrap()
            .spec();
        let c = factory
            .tool([make("read", json!({"type":"object","required":["path"]}))])
            .unwrap()
            .spec();
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert!(a.description.contains("read(**arguments)"));
        assert!(a.description.contains("NOT separate model-facing tools"));
        assert!(a.description.contains("result['key'], not result.key"));
        assert!(
            a.parameters["properties"]["code"]["description"]
                .as_str()
                .unwrap()
                .contains("NOT JavaScript")
        );
        let signature = factory
            .tool([make(
                "read_document",
                json!({"type":"object","properties":{"name":{"type":"string"}}}),
            )])
            .unwrap()
            .spec();
        assert!(signature.description.contains("read_document(name=...)"));
        let dictionary = factory
            .tool([make(
                "read_document",
                json!({"type":"object","properties":{"not-python":{"type":"string"}}}),
            )])
            .unwrap()
            .spec();
        assert!(
            dictionary
                .description
                .contains("read_document(**arguments)")
        );
        assert!(!dictionary.description.contains("read_document(not-python="));
        assert_eq!(a.parameters["required"], json!(["code"]));
        assert_eq!(a.parameters["additionalProperties"], false);
        factory.close().await;
    }

    #[test]
    fn ambiguous_runtime_errors_from_transport_and_protocol_stay_fatal() {
        // Same typed form used by monty-pool for oversized request frames and
        // monty-proto::worker::protocol_violation. Text cannot grant recovery.
        for message in [
            "request frame is too large",
            "protocol violation",
            "ordinary-looking error",
        ] {
            let error = MontyException::new(ExcType::RuntimeError, Some(message.into()));
            assert!(error.traceback().is_empty());
            assert!(!is_python_exception(&error));
        }
        assert!(is_python_exception(&MontyException::new(
            ExcType::SyntaxError,
            None
        )));
    }

    #[test]
    fn correction_classification_uses_variants_not_error_text() {
        for error in [
            Error::Python("NameError: missing".into()),
            Error::HostRequest("invalid argument shape".into()),
            Error::HostValueLimit("encoded JSON exceeds byte limit".into()),
        ] {
            assert!(error.is_correctable(), "{error:?}");
        }
        for error in [
            Error::Host("Python program failed: invalid argument shape".into()),
            Error::HostPanic("host".into()),
            Error::HostValue("encoded JSON exceeds byte limit".into()),
            Error::InputValue("encoded JSON exceeds byte limit".into()),
            Error::Configuration("invalid argument shape".into()),
            Error::Limit("source bytes"),
            Error::Limit("retained state bytes"),
            Error::Deadline,
            Error::Closed,
            Error::Sandbox(PoolError::Runtime(MontyException::new(
                ExcType::MemoryError,
                None,
            ))),
            Error::Sandbox(PoolError::Runtime(MontyException::new(
                ExcType::TimeoutError,
                None,
            ))),
        ] {
            assert!(!error.is_correctable(), "{error:?}");
        }
    }

    #[test]
    fn encoded_host_value_limits_are_distinct_from_unsupported_values() {
        for (value, bytes) in [
            (json!("large"), 4),
            (json!("\n"), 3),
            (json!("界"), 4),
            (json!([null]), 5),
            (json!({}), 1),
        ] {
            let error =
                Error::host_value(codec::from_json_classified(&value, bytes).err().unwrap());
            assert!(matches!(error, Error::HostValueLimit(_)), "{error:?}");
            assert!(error.is_correctable());
        }
        let mut deep = Value::Null;
        for _ in 0..33 {
            deep = json!([deep]);
        }
        let error = Error::host_value(
            codec::from_json_classified(&deep, usize::MAX)
                .err()
                .unwrap(),
        );
        assert!(matches!(error, Error::HostValueLimit(_)), "{error:?}");
        let error = Error::host_value(
            codec::from_json_classified(&json!(u64::MAX), 1024)
                .err()
                .unwrap(),
        );
        assert!(matches!(error, Error::HostValue(_)), "{error:?}");
        assert!(!error.is_correctable());
    }

    #[test]
    fn python_names_and_bounded_errors() {
        assert!(python_name("read_document"));
        for name in ["", "for", "__import__", "1read", "a/b", "a.b", "ümlaut"] {
            assert!(!python_name(name));
        }
        assert_eq!(
            script_error("ééé", 3),
            json!({"ok":false,"error":"é","truncated":true})
        );
    }
}
