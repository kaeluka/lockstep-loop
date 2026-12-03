//! Invocation-local suspension scheduling. No dump can enter through the public
//! API: only bytes just produced by our trusted worker are ever restored.
use std::{
    collections::BTreeSet,
    future::{Future, poll_fn},
    panic::AssertUnwindSafe,
    pin::Pin,
    sync::atomic::Ordering,
};

use monty_pool::{Checkout, PoolError, ReplConfig, ResumeValue, TurnEvent, on_print_sync};
use monty_types::{
    DateTimeSource, ExcType, MontyException, MontyObject, OsPolicy, RandomSeed, RandomStart,
    ResourceLimits, SleepMode,
};
use serde_json::Value;
use tokio::{sync::OwnedSemaphorePermit, time::Instant};

use crate::{CodeModeFactory, Error, codec, is_python_exception, python_name, script_error};

/// An owned callback future. Clone/copy any borrowed function name or host state
/// into the future. JSON arguments are owned; no borrowed VM objects escape.
pub type HostFuture = Pin<Box<dyn Future<Output = Result<Value, Error>> + Send + 'static>>;

/// Shared worker capacity and temporary VM-state policy. The encoded-byte
/// allowances are not exact heap/OS bounds: callback-owned state and transient
/// transport/codec allocations are excluded. Dumps are never persisted/exported.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct HostLimits {
    /// Maximum concurrent worker processes, shared across all factory clones.
    /// Workers are created lazily; suspended host calls release their worker.
    pub max_processes: usize,
    /// Maximum retained dump per suspension. Worker-frame decoding has its own
    /// independent limit; raising this value does not raise the transport limit.
    pub snapshot_bytes: usize,
    /// Factory-wide capacity shared across clones. Each suspension reserves its
    /// dump plus `2 * Limits::value_bytes` for arguments/results. Admission never
    /// waits, because waiting could deadlock a parent with its nested child.
    pub retained_state_bytes: usize,
}
impl Default for HostLimits {
    fn default() -> Self {
        Self {
            max_processes: 4,
            snapshot_bytes: 4 * 1024 * 1024,
            retained_state_bytes: 64 * 1024 * 1024,
        }
    }
}
impl HostLimits {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.max_processes == 0 || self.snapshot_bytes == 0 || self.retained_state_bytes == 0 {
            return Err(Error::Configuration("host limits must be nonzero".into()));
        }
        if self.retained_state_bytes > tokio::sync::Semaphore::MAX_PERMITS
            || u32::try_from(self.retained_state_bytes).is_err()
        {
            return Err(Error::Configuration(
                "host retained-state capacity exceeds semaphore representation".into(),
            ));
        }
        Ok(())
    }
}

struct Suspended {
    snapshot: Vec<u8>,
    name: String,
    args: Value,
    // Held through the callback, result validation, checkout and restore/resume.
    // Owned RAII also releases on every error, panic or cancellation path.
    _reservation: OwnedSemaphorePermit,
}

enum Segment {
    Complete(Value),
    Call(Suspended),
}

impl CodeModeFactory {
    /// Run a fresh program with JSON `input` and only the named host functions.
    /// Functions are ordinary Python calls (no Python `await`): Rust awaits the
    /// callback while the VM is dumped and its worker has been terminated and
    /// released. Recursive calls through the same capacity-limited pool are safe.
    ///
    /// Names must be unique ASCII Python identifiers beginning with a letter,
    /// excluding keywords and `input`. Arguments use kwargs or one dict. No
    /// schemas are inferred; the host validates its own argument contracts.
    /// Returns the last expression as raw JSON; host/infrastructure/Python errors
    /// propagate, without a tool envelope or automatic retry. `Error::is_correctable`
    /// identifies coding/request/value-volume failures that a caller may show to
    /// its model. It does not convert native or infrastructure failures into data.
    ///
    /// `wall_time` is cumulative active time, including transport, checkout and
    /// snapshot work, excluding only callback construction/polling/waiting.
    /// Execution/memory limits survive restores; suspensions are also counted
    /// outside the VM. Each dump is bounded by `HostLimits::snapshot_bytes`. Factory
    /// clones share `HostLimits::retained_state_bytes` of encoded-state reservations:
    /// dump bytes plus two `value_bytes` allowances per pending callback. If no
    /// room remains, fail immediately with `Error::Limit("retained state bytes")`
    /// before dispatching the callback; waiting could deadlock nested programs.
    /// This is not an exact heap/OS bound or callback-state accounting.
    /// Dropping this future drops the callback, dump and reservation and discards
    /// any checkout. Successful resume also releases the reservation.
    /// No execution or callback tasks are spawned. Callbacks remain trusted Rust
    /// code: cancellation cannot undo effects or preempt a blocking poll.
    pub async fn run_with_host(
        &self,
        source: &str,
        input: &Value,
        functions: &[String],
        mut host: impl FnMut(&str, Value) -> HostFuture + Send,
    ) -> Result<Value, Error> {
        let mut remaining = self.limits.wall_time;
        let started = Instant::now();
        if self.closed.load(Ordering::Acquire) {
            return Err(Error::Closed);
        }
        if source.len() > self.limits.source_bytes {
            return Err(Error::Limit("source bytes"));
        }
        let mut names = BTreeSet::new();
        for name in functions {
            if !python_name(name) || name == "input" || !names.insert(name.as_str()) {
                return Err(Error::Configuration(format!(
                    "invalid or duplicate host function name {name:?}"
                )));
            }
        }
        let mut inputs = vec![(
            "input".into(),
            codec::from_json(input, self.limits.value_bytes).map_err(Error::InputValue)?,
        )];
        inputs.extend(
            names
                .iter()
                .map(|name| ((*name).into(), MontyObject::function(*name, None))),
        );
        let config = ReplConfig {
            script_name: "program.py".into(),
            limits: Some(ResourceLimits {
                max_memory: Some(self.limits.memory_bytes),
                max_feed_duration: Some(self.limits.execution_time),
                max_turn_duration: Some(self.limits.execution_time),
                max_recursion_depth: 100,
                max_suspensions: self.limits.suspensions,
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
        remaining = remaining
            .checked_sub(started.elapsed())
            .ok_or(Error::Deadline)?;
        let mut restore: Option<(Suspended, Value)> = None;
        let mut suspensions = 0usize;
        loop {
            let started = Instant::now();
            let segment = tokio::time::timeout(remaining, async {
                if self.closed.load(Ordering::Acquire) {
                    return Err(Error::Closed);
                }
                // Validate callback results before acquiring a worker.
                let restore = restore
                    .take()
                    .map(|(state, value)| {
                        codec::from_json_classified(&value, self.limits.value_bytes)
                            .map(|value| (state, value))
                            .map_err(Error::host_value)
                    })
                    .transpose()?;
                let mut session = self.pool.checkout(&config).await?;
                let result = async {
                    let mut discard_print = on_print_sync(|_, _| {});
                    let event = if let Some((state, value)) = restore {
                        let (event, _) = session
                            .restore(state.snapshot, vec![], &mut discard_print)
                            .await?;
                        // Restore only re-announces the pending call. Never dispatch
                        // that event again: deliver this call's result exactly once.
                        match event {
                            Some(TurnEvent::FunctionCall {
                                function_name,
                                args,
                                object_id: None,
                                ..
                            }) if function_name == state.name
                                && codec::arguments(&args, self.limits.value_bytes)
                                    .ok()
                                    .as_ref()
                                    == Some(&state.args) => {}
                            _ => return Err(Error::Host("restored VM suspension mismatch".into())),
                        }
                        session
                            .resume(ResumeValue::Return(value), &mut discard_print)
                            .await?
                    } else {
                        session
                            .feed(
                                source.to_owned(),
                                std::mem::take(&mut inputs),
                                vec![],
                                true,
                                &mut discard_print,
                            )
                            .await?
                    };
                    self.host_segment(&mut session, event, &names, &mut suspensions)
                        .await
                }
                .await;
                // No worker/permit survives into callback construction or await.
                // Drop also discards the checkout if any active operation is cancelled.
                let _ = session.terminate().await;
                result
            })
            .await
            .map_err(|_| Error::Deadline)?;
            remaining = remaining
                .checked_sub(started.elapsed())
                .ok_or(Error::Deadline)?;
            let segment = segment.map_err(|error| match error {
                Error::Sandbox(PoolError::Runtime(ref exception))
                    if is_python_exception(exception) =>
                {
                    Error::Python(
                        script_error(&exception.to_string(), self.limits.value_bytes)["error"]
                            .as_str()
                            .unwrap()
                            .into(),
                    )
                }
                other => other,
            })?;
            match segment {
                Segment::Complete(value) => return Ok(value),
                Segment::Call(state) => {
                    let mut future = std::panic::catch_unwind(AssertUnwindSafe(|| {
                        host(&state.name, state.args.clone())
                    }))
                    .map_err(|_| Error::HostPanic(state.name.clone()))?;
                    // Catch both synchronous construction and asynchronous poll panics.
                    // Poll inline: cancellation owns and drops the actual host future.
                    let value = poll_fn(|cx| {
                        match std::panic::catch_unwind(AssertUnwindSafe(|| {
                            future.as_mut().poll(cx)
                        })) {
                            Ok(poll) => poll,
                            Err(_) => {
                                std::task::Poll::Ready(Err(Error::HostPanic(state.name.clone())))
                            }
                        }
                    })
                    .await?;
                    restore = Some((state, value));
                }
            }
        }
    }

    fn reserve_host_state(&self, snapshot_bytes: usize) -> Result<OwnedSemaphorePermit, Error> {
        let bytes = self
            .limits
            .value_bytes
            .checked_mul(2)
            .and_then(|values| values.checked_add(snapshot_bytes))
            .filter(|bytes| *bytes <= self.host_limits.retained_state_bytes)
            .ok_or(Error::Limit("retained state bytes"))?;
        // Never queue for capacity: a suspended parent may own the capacity its
        // child would wait for. Semaphore admission is atomic across all clones.
        self.host_retained_state
            .clone()
            .try_acquire_many_owned(
                u32::try_from(bytes).map_err(|_| Error::Limit("retained state bytes"))?,
            )
            .map_err(|_| Error::Limit("retained state bytes"))
    }

    async fn host_segment(
        &self,
        session: &mut Checkout,
        mut event: TurnEvent,
        names: &BTreeSet<&str>,
        suspensions: &mut usize,
    ) -> Result<Segment, Error> {
        let mut discard_print = on_print_sync(|_, _| {});
        loop {
            if let TurnEvent::Complete(value) = event {
                return codec::to_json(value.as_ref(), self.limits.value_bytes)
                    .map(Segment::Complete)
                    .map_err(Error::Python);
            }
            if *suspensions >= self.limits.suspensions {
                return Err(Error::Limit("suspensions"));
            }
            *suspensions += 1;
            event = match event {
                TurnEvent::FunctionCall {
                    function_name,
                    args,
                    object_id,
                    ..
                } => {
                    let response = if object_id.is_none() && names.contains(function_name.as_str())
                    {
                        match codec::arguments(&args, self.limits.value_bytes) {
                            Ok(args) => {
                                let snapshot = session.dump().await?;
                                if snapshot.len() > self.host_limits.snapshot_bytes {
                                    return Err(Error::Limit("snapshot bytes"));
                                }
                                let reservation = self.reserve_host_state(snapshot.len())?;
                                return Ok(Segment::Call(Suspended {
                                    snapshot,
                                    name: function_name,
                                    args,
                                    _reservation: reservation,
                                }));
                            }
                            Err(error) => ResumeValue::Error(MontyException::new(
                                ExcType::TypeError,
                                Some(error),
                            )),
                        }
                    } else {
                        ResumeValue::NotFound
                    };
                    session.resume(response, &mut discard_print).await?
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
                    return Err(Error::Python(
                        "Python async host functions are not supported; call functions directly"
                            .into(),
                    ));
                }
                TurnEvent::Complete(_) => unreachable!(),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;

    #[tokio::test]
    async fn reservation_accounting_is_shared_checked_and_released() {
        // No worker is launched: test both policies independently of VM sizes.
        for policy in [
            HostLimits::default(),
            HostLimits {
                snapshot_bytes: 1024,
                retained_state_bytes: 2 * Limits::default().value_bytes + 1024,
                ..HostLimits::default()
            },
        ] {
            let factory = CodeModeFactory::new_with_host_limits(
                std::env::current_exe().unwrap(),
                Limits::default(),
                policy,
            )
            .await
            .unwrap();
            let clone = factory.clone();
            assert_eq!(*clone.host_limits(), policy);
            let reserved_bytes = 1024 + 2 * factory.limits.value_bytes;
            let reservation = factory.reserve_host_state(1024).unwrap();
            assert_eq!(
                clone.host_retained_state.available_permits(),
                policy.retained_state_bytes - reserved_bytes
            );
            assert!(matches!(
                clone.reserve_host_state(policy.retained_state_bytes),
                Err(Error::Limit("retained state bytes"))
            ));
            assert!(matches!(
                clone.reserve_host_state(usize::MAX),
                Err(Error::Limit("retained state bytes"))
            ));
            // Failed attempts consume no capacity; dropping releases it exactly.
            assert_eq!(
                clone.host_retained_state.available_permits(),
                policy.retained_state_bytes - reserved_bytes
            );
            drop(reservation);
            assert_eq!(
                clone.host_retained_state.available_permits(),
                policy.retained_state_bytes
            );
            factory.close().await;
        }

        let factory = CodeModeFactory::new(
            std::env::current_exe().unwrap(),
            Limits {
                value_bytes: usize::MAX,
                ..Limits::default()
            },
        )
        .await
        .unwrap();
        assert!(matches!(
            factory.reserve_host_state(1),
            Err(Error::Limit("retained state bytes"))
        ));
        assert_eq!(
            factory.host_retained_state.available_permits(),
            HostLimits::default().retained_state_bytes
        );
        factory.close().await;
    }

    #[tokio::test]
    #[ignore = "requires native Monty 1.7.0"]
    async fn configured_pool_capacity_blocks_only_until_a_checkout_is_released() {
        for capacity in [1, 2] {
            let policy = HostLimits {
                max_processes: capacity,
                ..HostLimits::default()
            };
            let factory = CodeModeFactory::new_with_host_limits(
                std::env::var_os("MONTY_BIN").expect("set MONTY_BIN"),
                Limits::default(),
                policy,
            )
            .await
            .unwrap();
            let clone = factory.clone();
            let config = ReplConfig::default();
            let mut held = Vec::new();
            for _ in 0..capacity {
                held.push(factory.pool.checkout(&config).await.unwrap());
            }
            assert!(
                tokio::time::timeout(
                    std::time::Duration::from_millis(50),
                    clone.pool.checkout(&config)
                )
                .await
                .is_err(),
                "configured worker capacity must prevent another checkout"
            );
            let released = held.pop().unwrap();
            released.terminate().await.unwrap();
            let replacement = clone.pool.checkout(&config).await.unwrap();
            replacement.terminate().await.unwrap();
            for checkout in held {
                checkout.terminate().await.unwrap();
            }
            factory.close().await;
        }
    }

    #[tokio::test]
    async fn invalid_host_limits_are_configuration_errors_not_panics() {
        for policy in [
            HostLimits {
                max_processes: 0,
                ..HostLimits::default()
            },
            HostLimits {
                snapshot_bytes: 0,
                ..HostLimits::default()
            },
            HostLimits {
                retained_state_bytes: 0,
                ..HostLimits::default()
            },
            HostLimits {
                retained_state_bytes: usize::MAX,
                ..HostLimits::default()
            },
        ] {
            assert!(matches!(
                CodeModeFactory::new_with_host_limits(
                    std::env::current_exe().unwrap(),
                    Limits::default(),
                    policy
                )
                .await,
                Err(Error::Configuration(_))
            ));
        }
        // Representation validation is public-constructor policy, not a narrowing cast.
        let policy = HostLimits {
            retained_state_bytes: u32::MAX as usize,
            ..HostLimits::default()
        };
        if policy.retained_state_bytes <= tokio::sync::Semaphore::MAX_PERMITS {
            let factory = CodeModeFactory::new_with_host_limits(
                std::env::current_exe().unwrap(),
                Limits::default(),
                policy,
            )
            .await
            .unwrap();
            assert_eq!(
                factory.host_retained_state.available_permits(),
                policy.retained_state_bytes
            );
            factory.close().await;
        }
    }
}
