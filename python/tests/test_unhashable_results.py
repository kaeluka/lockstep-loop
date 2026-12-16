"""Opaque structured observations share reasoning by direct value equality."""

import pytest

from lockstep_loop import (
    Agent,
    LlmCompletion,
    LlmRequest,
    MessageEnvelope,
    SubagentTool,
    ToolCall,
    ToolCompletion,
    ToolSpec,
)
from lockstep_loop.core import BatchLoop

READ = ToolSpec("read", "Read stable evidence", {})


def make_loop(envs=("a", "b"), snapshot=None):
    return BatchLoop(
        initial_messages=(MessageEnvelope("user", {"task": "inspect"}),),
        env_ids=envs,
        tool_specs=[READ],
        snapshot=snapshot,
    )


def drive(loop, outputs):
    fresh = 0
    while not loop.done:
        request = loop.next_request()
        if isinstance(request, LlmRequest):
            fresh += 1
            if len(request.messages) == 1:
                loop.complete(
                    LlmCompletion(
                        request.request_id,
                        {"action": "read"},
                        (ToolCall("a", "read", {}), ToolCall("b", "read", {})),
                    )
                )
            else:
                loop.complete(
                    LlmCompletion(request.request_id, {"answer": request.messages[-1].content})
                )
        else:
            sibling = loop.next_request("tool")
            assert sibling is not None
            for tool in (sibling, request):
                slot = 0 if tool.tool_call.id == "a" else 1
                loop.complete(
                    ToolCompletion(
                        tool.request_id,
                        tuple((env, outputs[env][slot]) for env in reversed(tool.env_ids)),
                    )
                )
    return loop.result(), fresh


def test_structured_turn_results_group_split_and_replay_without_rewriting():
    outputs = {
        "a": ({"items": [1, {"x": True}]}, ["same", {"y": None}]),
        "b": ({"items": [1, {"x": True}]}, ["same", {"y": None}]),
        "c": ({"items": [1, {"x": True}]}, ["changed", {"y": None}]),
    }
    result, fresh = drive(make_loop(("a", "b", "c")), outputs)
    assert fresh == 3
    assert [group.env_ids for group in result.classes] == [("a", "b"), ("c",)]
    edge = result.snapshot.root.observations[0]
    assert edge.representative[0].tool_output is outputs["a"][0]
    assert edge.evidence[1].outputs[0].tool_output is outputs["b"][0]
    assert result.results["a"] == {"answer": outputs["a"][1]}
    replay, fresh = drive(
        make_loop(("new",), result.snapshot),
        {"new": ({"items": [1, {"x": True}]}, ["same", {"y": None}])},
    )
    assert fresh == 0 and replay.results == {"new": result.results["a"]}
    assert len(edge.evidence) == 2
    assert len(replay.snapshot.root.observations[0].evidence) == 3
    changed, fresh = drive(
        make_loop(("new",), replay.snapshot),
        {"new": ({"items": [2, {"x": True}]}, ["same", {"y": None}])},
    )
    assert fresh == 1 and len(changed.snapshot.root.observations) == 3


@pytest.mark.parametrize("first_unhashable", [False, True])
def test_equal_hashable_and_unhashable_values_stay_together(first_unhashable):
    values = ({1, 2}, frozenset({1, 2}))
    if not first_unhashable:
        values = values[::-1]
    result, fresh = drive(make_loop(), {"a": (values[0], "same"), "b": (values[1], "same")})
    assert fresh == 2
    assert [group.env_ids for group in result.classes] == [("a", "b")]
    edge = result.snapshot.root.observations[0]
    assert edge.evidence[0].outputs[0].tool_output is values[0]
    assert edge.evidence[1].outputs[0].tool_output is values[1]


def test_structured_child_answers_contain_divergence_and_replay():
    child = SubagentTool(
        "child",
        "Investigate",
        {},
        lambda _: (MessageEnvelope("user", {"task": "child"}),),
        lambda _: [READ],
        subagents=(),
    )
    agent = Agent(
        initial_messages=(MessageEnvelope("user", {"task": "parent"}),),
        tool_specs=[],
        subagents=[child],
    )

    def investigate(envs, evidence):
        run = agent.start(envs)
        fresh = {"parent": 0, "child": 0}
        while not run.done:
            request = run.next_request()
            if isinstance(request, LlmRequest):
                task = request.messages[0].content["task"]
                fresh[task] += 1
                calls = ()
                if len(request.messages) == 1:
                    calls = (ToolCall("r", "child" if task == "parent" else "read", {}),)
                run.complete(LlmCompletion(request.request_id, {"answer": [True]}, calls))
            else:
                run.complete(
                    ToolCompletion(
                        request.request_id,
                        tuple((env, {"raw": [evidence[env]]}) for env in request.env_ids),
                    )
                )
        return run.result(), fresh

    result, fresh = investigate(["a", "b"], {"a": "one", "b": "two"})
    assert fresh == {"parent": 2, "child": 3}
    assert [group.env_ids for group in result.classes] == [("a", "b")]
    assert len(result.child_updates[0].snapshot.root.observations) == 2
    edge = result.snapshot.root.observations[0]
    assert [item.outputs[0].tool_output for item in edge.evidence] == [
        {"answer": [True]},
        {"answer": [True]},
    ]
    replay, fresh = investigate(["c", "d"], {"c": "one", "d": "two"})
    assert fresh == {"parent": 0, "child": 0}
    assert replay.results == {"c": {"answer": [True]}, "d": {"answer": [True]}}
    assert len(edge.evidence) == 2


@pytest.mark.parametrize("sibling_first", [False, True])
def test_child_hash_failure_leaves_answer_correctable_with_ordinary_sibling(sibling_first):
    class BrokenHash:
        def __hash__(self):
            raise RuntimeError("hash failed")

    child = SubagentTool(
        "child", "", {}, lambda _: (MessageEnvelope("user", "child"),), lambda _: []
    )
    agent = Agent(
        initial_messages=(MessageEnvelope("user", "parent"),),
        tool_specs=[READ],
        subagents=[child],
    )
    run = agent.start(["a"])
    request = run.next_request()
    run.complete(
        LlmCompletion(
            request.request_id,
            "delegate",
            (ToolCall("c", "child", {}), ToolCall("r", "read", {})),
        )
    )
    answer, tool = run.next_request("llm"), run.next_request("tool")
    if sibling_first:
        run.complete(ToolCompletion(tool.request_id, (("a", {"raw": [1]}),)))
    before = run.snapshot()
    published = agent.snapshot()
    with pytest.raises(RuntimeError, match="hash failed"):
        run.complete(LlmCompletion(answer.request_id, BrokenHash()))
    assert run.snapshot() is before and agent.snapshot() is published
    assert run.outstanding_llm == 1
    assert run.outstanding_tool == (0 if sibling_first else 1)
    run.complete(LlmCompletion(answer.request_id, {"answer": [True]}))
    if not sibling_first:
        run.complete(ToolCompletion(tool.request_id, (("a", {"raw": [1]}),)))
    parent = run.next_request()
    assert [message.content for message in parent.messages[-2:]] == [
        {"answer": [True]},
        {"raw": [1]},
    ]
    run.complete(LlmCompletion(parent.request_id, {"done": True}))
    assert run.done and agent.snapshot() is run.snapshot()


class BrokenEquality:
    __hash__ = None

    def __eq__(self, other):
        raise ValueError("equality failed")


def test_equality_failure_after_partial_turn_leaves_completion_correctable():
    loop = make_loop()
    root = loop.next_request()
    loop.complete(
        LlmCompletion(
            root.request_id,
            {},
            (ToolCall("a", "read", {}), ToolCall("b", "read", {})),
        )
    )
    first, second = loop.next_request(), loop.next_request()
    loop.complete(ToolCompletion(second.request_id, (("a", []), ("b", []))))
    before = loop.snapshot
    with pytest.raises(ValueError, match="equality failed"):
        loop.complete(
            ToolCompletion(first.request_id, (("a", {"value": [1]}), ("b", BrokenEquality())))
        )
    assert loop.snapshot is before and loop.outstanding_tool == 1
    assert loop.next_request() is None
    loop.complete(
        ToolCompletion(first.request_id, (("a", {"value": [1]}), ("b", {"value": [1]})))
    )
    request = loop.next_request()
    assert request.env_ids == ("a", "b")
    assert [message.content for message in request.messages[-2:]] == [{"value": [1]}, []]
    loop.complete(LlmCompletion(request.request_id, {"done": True}))
    assert loop.done


def test_child_answer_equality_failure_rolls_back_child_and_parent_completion():
    child = SubagentTool(
        "child", "", {}, lambda _: (MessageEnvelope("user", "child"),), lambda _: [READ]
    )
    agent = Agent(
        initial_messages=(MessageEnvelope("user", "parent"),),
        tool_specs=[],
        subagents=[child],
    )
    run = agent.start(["a", "b"])
    request = run.next_request()
    run.complete(LlmCompletion(request.request_id, "delegate", (ToolCall("c", "child", {}),)))
    request = run.next_request()
    run.complete(LlmCompletion(request.request_id, "read", (ToolCall("r", "read", {}),)))
    tool = run.next_request()
    run.complete(ToolCompletion(tool.request_id, (("a", {"raw": 1}), ("b", {"raw": 2}))))
    first, second = run.next_request(), run.next_request()
    run.complete(LlmCompletion(first.request_id, {"answer": [True]}))
    before = run.snapshot()
    published = agent.snapshot()
    with pytest.raises(ValueError, match="equality failed"):
        run.complete(LlmCompletion(second.request_id, BrokenEquality()))
    assert run.snapshot() is before and agent.snapshot() is published
    assert run.outstanding_llm == 1
    run.complete(LlmCompletion(second.request_id, {"answer": [True]}))
    parent = run.next_request()
    assert parent.env_ids == ("a", "b")
    assert parent.messages[-1].content == {"answer": [True]}
    run.complete(LlmCompletion(parent.request_id, {"done": True}))
    assert run.done and agent.snapshot() is run.snapshot()
