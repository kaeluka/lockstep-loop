"""Reuse depends on observations/configuration, never implementation/version labels."""

import pytest

from lockstep_loop import (
    Budget,
    LlmCompletion,
    LlmRequest,
    MessageEnvelope,
    RecordStore,
    SubagentTool,
    ToolCall,
    ToolCompletion,
    ToolSpec,
)
from lockstep_loop.core import BatchLoop

READ = ToolSpec("read", "read-only", {})
OTHER = ToolSpec("other", "read-only", {})


def drive(loop, implementation, provider=lambda _: "answer"):
    llms = 0
    while not loop.done:
        request = loop.next_request()
        if isinstance(request, LlmRequest):
            llms += 1
            if len(request.messages) == 1:
                reply = LlmCompletion(request.request_id, "read", (ToolCall("r", "read", {}),))
            else:
                reply = LlmCompletion(request.request_id, provider(request))
        else:
            reply = ToolCompletion(
                request.request_id,
                tuple((env, implementation(request.tool_call.args)) for env in request.env_ids),
            )
        loop.complete(reply)
    return loop.result(), llms


def config(**options):
    return BatchLoop(
        initial_messages=(MessageEnvelope(role="user", content="inspect"),),
        env_ids=["e"],
        tool_specs=[READ, OTHER],
        **options,
    )


def test_changed_tool_implementation_same_output_reuses_different_output_branches():
    original, count = drive(config(), lambda _: "same")
    assert count == 2
    old = original.snapshot
    # Different executor implementation, identical tool specs and observations.
    same, count = drive(config(snapshot=old), lambda _: "".join(["sa", "me"]))
    assert count == 0 and same.results == original.results
    changed, count = drive(config(snapshot=same.snapshot), lambda _: "different")
    assert count == 1 and len(changed.snapshot.root.observations) == 2
    assert len(old.root.observations) == 1
    for value in ("same", "different"):
        _, count = drive(config(snapshot=changed.snapshot), lambda _, value=value: value)
        assert count == 0
    with pytest.raises(ValueError, match="incompatible"):
        BatchLoop(
            initial_messages=(MessageEnvelope(role="user", content="inspect"),),
            env_ids=["e"],
            tool_specs=[OTHER, READ],
            snapshot=old,
        )


def test_provider_policy_is_external_not_inferred():
    old, _ = drive(config(), lambda _: "same")
    before = old.snapshot.root

    def changed_provider(_):
        raise AssertionError("external provider change does not invalidate recorded turns")

    replay, count = drive(config(snapshot=old.snapshot), lambda _: "same", changed_provider)
    assert count == 0 and replay.results == old.results
    assert old.snapshot.root == before and len(before.observations[0].evidence) == 1
    assert len(replay.snapshot.root.observations[0].evidence) == 2


def test_case_and_whitespace_differences_create_distinct_replay_paths():
    first, _ = drive(config(), lambda _: "A", lambda _: "first")
    second, count = drive(config(snapshot=first.snapshot), lambda _: "a", lambda _: "second")
    assert count == 1
    before = second.snapshot.root
    third, count = drive(config(snapshot=second.snapshot), lambda _: "a ", lambda _: "third")
    assert count == 1 and third.results == {"e": "third"}
    edges = third.snapshot.root.observations
    assert len(edges) == 3 and edges[:2] == before.observations
    assert [edge.representative[0].tool_output for edge in edges] == ["A", "a", "a "]
    assert second.snapshot.root == before and len(first.snapshot.root.observations) == 1
    for output, answer in (("A", "first"), ("a", "second"), ("a ", "third")):
        replay, count = drive(config(snapshot=third.snapshot), lambda _, value=output: value)
        assert count == 0 and replay.results == {"e": answer}


def test_child_query_and_execution_reuse_equal_observations():
    tool = SubagentTool(
        "child",
        "",
        {},
        lambda _: (MessageEnvelope(role="user", content="child prompt"),),
        lambda _: (READ,),
        subagents=(),
    )
    selected = None
    store = RecordStore()
    queries = []

    def resolve(query):
        queries.append(query)
        return selected if selected is not None and query == selected.query() else None

    for _ in range(3):
        loop = BatchLoop(
            initial_messages=(MessageEnvelope(role="user", content="parent"),),
            env_ids=["e"],
            tool_specs=[],
            subagents=[tool],
            agent_resolver=resolve,
            record_store=store,
        )
        r = loop.next_request()
        loop.complete(LlmCompletion(r.request_id, "delegate", (ToolCall("c", "child", {}),)))
        child_llms = 0
        while not loop.done:
            r = loop.next_request()
            if isinstance(r, LlmRequest):
                if r.messages[0].content == "parent":
                    loop.complete(LlmCompletion(r.request_id, r.messages[-1].content))
                else:
                    child_llms += 1
                    calls = (ToolCall("r", "read", {}),) if len(r.messages) == 1 else ()
                    loop.complete(LlmCompletion(r.request_id, "child answer", calls))
            else:
                loop.complete(ToolCompletion(r.request_id, (("e", "same"),)))
        assert child_llms == (2 if selected is None else 0)
        update = loop.result().child_updates[0]
        assert update.base == selected
        selected = update.snapshot.descriptor
    assert queries[0] == queries[1] == queries[2]


def test_child_structural_identity_and_fresh_budget():
    tool = SubagentTool(
        "child",
        "",
        {},
        lambda _: (MessageEnvelope(role="user", content="child"),),
        lambda _: (),
        subagents=(),
    )
    loop = BatchLoop(
        initial_messages=(MessageEnvelope(role="user", content="p"),),
        env_ids=["e"],
        tool_specs=[],
        subagents=[tool],
    )
    r = loop.next_request()
    loop.complete(LlmCompletion(r.request_id, "done"))
    replay = BatchLoop(
        initial_messages=(MessageEnvelope(role="user", content="p"),),
        env_ids=["e"],
        tool_specs=[],
        subagents=[tool],
        snapshot=loop.snapshot,
    )
    assert replay.done
    fresh = BatchLoop(
        initial_messages=(MessageEnvelope(role="user", content="p"),),
        env_ids=["e"],
        tool_specs=[],
        subagents=[tool],
        budget=Budget(1),
    )
    assert fresh.snapshot.root.assistant is None
    request = fresh.next_request()
    fresh.complete(LlmCompletion(request.request_id, "done"))
    assert fresh.result().snapshot.root.assistant.content == "done"
