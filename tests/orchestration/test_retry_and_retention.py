"""Tests for node RetryPolicy, on_node_retry hooks, and retain_result=False eviction."""

from __future__ import annotations

import gc
import math
import weakref
from typing import Any, List, Tuple

import pandas as pd
import pytest

from pyautocausal import (
    BaseExecutionHook,
    ExecutableGraph,
    MemorySink,
    NodeExecutionError,
    NodeState,
    OutputConfig,
    OutputType,
    RetryPolicy,
)


class _LargePayload:
    """Weakref-able payload standing in for a large DataFrame or matrix."""

    def __init__(self, label: str, value: int = 1):
        self.label = label
        self.value = value


class _TransientError(RuntimeError):
    def __init__(self, message: str, *, transient: bool = True):
        super().__init__(message)
        self.transient = transient


class TestRetryPolicyValidation:
    def test_rejects_invalid_parameters(self):
        with pytest.raises(ValueError, match="max_attempts"):
            RetryPolicy(max_attempts=0)
        with pytest.raises(ValueError, match="max_attempts"):
            RetryPolicy(max_attempts=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="backoff_seconds"):
            RetryPolicy(backoff_seconds=-1.0)
        with pytest.raises(ValueError, match="backoff_seconds"):
            RetryPolicy(backoff_seconds=float("nan"))
        with pytest.raises(ValueError, match="backoff_seconds"):
            RetryPolicy(backoff_seconds=float("inf"))
        with pytest.raises(TypeError, match="backoff_seconds"):
            RetryPolicy(backoff_seconds=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="backoff_multiplier"):
            RetryPolicy(backoff_multiplier=0.5)
        with pytest.raises(ValueError, match="backoff_multiplier"):
            RetryPolicy(backoff_multiplier=math.nan)
        with pytest.raises(ValueError, match="max_backoff_seconds"):
            RetryPolicy(max_backoff_seconds=-0.1)
        with pytest.raises(ValueError, match="max_backoff_seconds"):
            RetryPolicy(max_backoff_seconds=math.inf)
        with pytest.raises(TypeError, match="retry_on"):
            RetryPolicy(retry_on=[RuntimeError])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="retry_on"):
            RetryPolicy(retry_on=(KeyboardInterrupt,))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="retry_if"):
            RetryPolicy(retry_if="not-callable")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="sleep_fn"):
            RetryPolicy(sleep_fn=None)  # type: ignore[arg-type]

    def test_delay_for_attempt_handles_large_exponents_without_overflow(self):
        zero_policy = RetryPolicy(max_attempts=5000, backoff_seconds=0.0, backoff_multiplier=2.0)
        assert zero_policy.delay_for_attempt(2000) == 0.0

        capped_policy = RetryPolicy(
            max_attempts=5000,
            backoff_seconds=1.0,
            backoff_multiplier=2.0,
            max_backoff_seconds=60.0,
        )
        assert capped_policy.delay_for_attempt(2000) == 60.0

        with pytest.raises(ValueError, match="attempt"):
            capped_policy.delay_for_attempt(0)

    def test_node_rejects_non_retry_policy(self):
        graph = ExecutableGraph()
        with pytest.raises(TypeError, match="retry_policy"):
            graph.create_node("bad", lambda: 1, retry_policy="invalid")  # type: ignore[arg-type]


class TestNodeRetries:
    def test_retries_transient_error_with_exponential_backoff_and_hook(self):
        attempts = {"count": 0}
        events: List[Tuple[str, Any]] = []
        sleeps: List[float] = []

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            events.append(("sleep", seconds))

        class RecorderHook(BaseExecutionHook):
            def on_node_start(self, graph, node):
                events.append(("start", node.name))

            def on_node_retry(self, graph, node, attempt, error, delay):
                events.append(("retry", node.name, attempt, type(error).__name__, str(error), delay))

            def on_node_complete(self, graph, node, output):
                events.append(("complete", node.name, output))

            def on_node_error(self, graph, node, error):
                events.append(("node_error", node.name))

            def on_graph_error(self, graph, error):
                events.append(("graph_error", type(error).__name__))

        def flaky_fetch() -> str:
            attempts["count"] += 1
            if attempts["count"] < 4:
                raise _TransientError(f"boom-{attempts['count']}", transient=True)
            return "fetched-ok"

        policy = RetryPolicy(
            max_attempts=4,
            backoff_seconds=1.5,
            backoff_multiplier=2.0,
            max_backoff_seconds=4.0,
            retry_on=(_TransientError,),
            retry_if=lambda exc: getattr(exc, "transient", False),
            sleep_fn=fake_sleep,
        )

        graph = ExecutableGraph()
        graph.create_node("fetch", flaky_fetch, retry_policy=policy)
        graph.configure_runtime(hooks=[RecorderHook()])

        run_result = graph.run()
        assert run_result.outputs["fetch"] == "fetched-ok"
        assert run_result.errors == {}
        assert sleeps == [1.5, 3.0, 4.0]

        node = run_result.graph.get("fetch")
        assert node.state == NodeState.COMPLETED
        assert node.execution_count == 4
        assert node.retry_count == 3
        assert node.error is None

        report = run_result.to_report()
        assert report["nodes"]["fetch"]["execution_count"] == 4
        assert report["nodes"]["fetch"]["retry_count"] == 3

        # Verify on_node_retry runs before sleep_fn and no error hooks fired.
        assert events == [
            ("start", "fetch"),
            ("retry", "fetch", 1, "_TransientError", "boom-1", 1.5),
            ("sleep", 1.5),
            ("retry", "fetch", 2, "_TransientError", "boom-2", 3.0),
            ("sleep", 3.0),
            ("retry", "fetch", 3, "_TransientError", "boom-3", 4.0),
            ("sleep", 4.0),
            ("complete", "fetch", "fetched-ok"),
        ]

    def test_retry_if_stops_immediately_on_non_retryable_exception(self):
        attempts = {"count": 0}
        retries: List[int] = []
        errors: List[str] = []

        class RecorderHook(BaseExecutionHook):
            def on_node_retry(self, graph, node, attempt, error, delay):
                retries.append(attempt)

            def on_node_error(self, graph, node, error):
                errors.append(node.name)

        def fail_permanent() -> int:
            attempts["count"] += 1
            raise _TransientError("bad credentials", transient=False)

        policy = RetryPolicy(
            max_attempts=5,
            retry_if=lambda exc: getattr(exc, "transient", False),
            sleep_fn=lambda _: None,
        )
        graph = ExecutableGraph()
        graph.create_node("auth", fail_permanent, retry_policy=policy)
        graph.configure_runtime(hooks=[RecorderHook()])

        with pytest.raises(NodeExecutionError):
            graph.fit()

        assert attempts["count"] == 1
        assert retries == []
        assert errors == ["auth"]
        assert graph.get("auth").state == NodeState.FAILED
        assert graph.get("auth").retry_count == 0

    def test_retry_on_filters_exception_types(self):
        attempts = {"count": 0}

        def raise_value_error() -> int:
            attempts["count"] += 1
            raise ValueError("deterministic validation failure")

        policy = RetryPolicy(
            max_attempts=3,
            retry_on=(TimeoutError,),
            sleep_fn=lambda _: None,
        )
        graph = ExecutableGraph()
        graph.create_node("validate", raise_value_error, retry_policy=policy)

        with pytest.raises(NodeExecutionError) as exc_info:
            graph.fit()

        assert isinstance(exc_info.value.original_exception, ValueError)
        assert attempts["count"] == 1
        assert graph.get("validate").retry_count == 0

    def test_exhausting_max_attempts_raises_and_fires_error_hooks_once(self):
        retries: List[int] = []
        node_errors: List[str] = []
        graph_errors: List[str] = []

        class RecorderHook(BaseExecutionHook):
            def on_node_retry(self, graph, node, attempt, error, delay):
                retries.append(attempt)

            def on_node_error(self, graph, node, error):
                node_errors.append(node.name)

            def on_graph_error(self, graph, error):
                graph_errors.append(type(error).__name__)

        def always_fail() -> int:
            raise TimeoutError("service timed out")

        policy = RetryPolicy(max_attempts=3, backoff_seconds=0.0, sleep_fn=lambda _: None)
        graph = ExecutableGraph()
        graph.create_node("remote", always_fail, retry_policy=policy)
        graph.configure_runtime(hooks=[RecorderHook()])

        with pytest.raises(NodeExecutionError) as exc_info:
            graph.fit()

        assert isinstance(exc_info.value.original_exception, TimeoutError)
        assert retries == [1, 2]
        assert node_errors == ["remote"]
        assert graph_errors == ["NodeExecutionError"]
        assert graph.get("remote").execution_count == 3
        assert graph.get("remote").retry_count == 2
        assert graph.get("remote").state == NodeState.FAILED

    def test_faulty_on_node_retry_hook_does_not_abort_retry(self):
        attempts = {"count": 0}

        class BrokenRetryHook(BaseExecutionHook):
            def on_node_retry(self, graph, node, attempt, error, delay):
                raise RuntimeError("telemetry down")

        def flaky() -> str:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise TimeoutError("transient")
            return "ok"

        graph = ExecutableGraph()
        graph.create_node(
            "fetch",
            flaky,
            retry_policy=RetryPolicy(max_attempts=2, sleep_fn=lambda _: None),
        )
        graph.configure_runtime(hooks=[BrokenRetryHook()])

        result = graph.run()
        assert result.outputs["fetch"] == "ok"
        assert result.graph.get("fetch").retry_count == 1

    def test_retry_policy_preserved_across_clone_merge_replace_and_reset(self):
        policy = RetryPolicy(max_attempts=3, sleep_fn=lambda _: None)
        replacement_policy = RetryPolicy(max_attempts=2, sleep_fn=lambda _: None)

        left = ExecutableGraph()
        left.create_input_node("x", retain_result=False)
        left.create_node("left_step", lambda x: x + 1, predecessors=["x"], retry_policy=policy, retain_result=False)

        right = ExecutableGraph()
        right.create_input_node("y", retain_result=False)
        right.create_node("right_step", lambda y: y * 2, predecessors=["y"], retry_policy=policy)

        left.merge_with(right, left.get("left_step") >> right.get("y"))
        assert left.get("right_step").retry_policy == policy
        assert left.get("y").retain_result is False

        left.replace_node("right_step", lambda y: y * 3, retry_policy=replacement_policy, retain_result=False)
        assert left.get("right_step").retry_policy == replacement_policy
        assert left.get("right_step").retain_result is False

        cloned = left.clone()
        assert cloned.get("x").retain_result is False
        assert cloned.get("left_step").retry_policy == policy
        assert cloned.get("left_step").retain_result is False
        assert cloned.get("right_step").retry_policy == replacement_policy
        assert cloned.get("right_step").retain_result is False

        # Verify reset clears retry_count and result_released.
        calls = {"n": 0}
        g = ExecutableGraph()
        def flaky_once(val: int) -> int:
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("once")
            return val + 10

        g.create_input_node("val", retain_result=False)
        g.create_node("step", flaky_once, predecessors=["val"], retry_policy=policy, retain_result=False)
        g.fit(val=5)
        assert g.get("step").retry_count == 1
        assert g.get("step").result_released is True
        g.reset()
        assert g.get("step").retry_count == 0
        assert g.get("step").result_released is False
        assert g.get("val").result_released is False

    def test_decision_and_router_nodes_retry_on_raw_exception(self):
        decision_attempts = {"n": 0}
        router_attempts = {"n": 0}
        seen_retry_types: List[Tuple[str, type]] = []

        class Recorder(BaseExecutionHook):
            def on_node_retry(self, graph, node, attempt, error, delay):
                seen_retry_types.append((node.name, type(error)))

        def flaky_condition(x: int) -> bool:
            decision_attempts["n"] += 1
            if decision_attempts["n"] == 1:
                raise _TransientError("decision transient", transient=True)
            return x > 0

        def flaky_selector(x: int) -> str:
            router_attempts["n"] += 1
            if router_attempts["n"] == 1:
                raise _TransientError("router transient", transient=True)
            return "pos" if x > 0 else "neg"

        policy = RetryPolicy(
            max_attempts=3,
            retry_on=(_TransientError,),
            retry_if=lambda exc: getattr(exc, "transient", False),
            sleep_fn=lambda _: None,
        )

        g = ExecutableGraph()
        g.create_input_node("x")
        g.create_decision_node("decide", flaky_condition, predecessors=["x"], retry_policy=policy)
        g.create_router_node("route", flaky_selector, predecessors=["decide"], retry_policy=policy)
        g.create_node("pos_branch", lambda x: x + 1, predecessors=["route"])
        g.create_node("neg_branch", lambda x: x - 1, predecessors=["route"])
        g.create_node("unused", lambda x: 0, predecessors=["decide"])
        g.when_true("decide", "route")
        g.when_false("decide", "unused")
        g.when_route("route", "pos", "pos_branch")
        g.when_route("route", "neg", "neg_branch")
        g.add_hook(Recorder())

        result = g.run(x=7)
        assert result.get("pos_branch") == 8
        assert result.state("neg_branch") == NodeState.PASSED
        assert result.state("unused") == NodeState.PASSED
        assert seen_retry_types == [
            ("decide", _TransientError),
            ("route", _TransientError),
        ]
        assert result.graph.get("decide").retry_count == 1
        assert result.graph.get("route").retry_count == 1

    def test_retry_policy_and_sleep_failures_record_node_error(self):
        def broken_retry_if(_exc: Exception) -> bool:
            raise KeyError("bad predicate")

        g1 = ExecutableGraph()
        g1.create_node(
            "pred_fail",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            retry_policy=RetryPolicy(max_attempts=3, retry_if=broken_retry_if),
        )
        with pytest.raises(KeyError, match="bad predicate"):
            g1.fit()
        assert g1.get("pred_fail").state == NodeState.FAILED
        assert g1.get("pred_fail").error == {
            "type": "KeyError",
            "message": "'bad predicate'",
            "phase": "retry_policy",
        }
        assert g1.execution_report()["nodes"]["pred_fail"]["error"]["phase"] == "retry_policy"

        def broken_sleep(_delay: float) -> None:
            raise OSError("sleep interrupted")

        g2 = ExecutableGraph()
        g2.create_node(
            "sleep_fail",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            retry_policy=RetryPolicy(max_attempts=3, backoff_seconds=0.5, sleep_fn=broken_sleep),
        )
        with pytest.raises(OSError, match="sleep interrupted"):
            g2.fit()
        assert g2.get("sleep_fail").state == NodeState.FAILED
        assert g2.get("sleep_fail").error == {
            "type": "OSError",
            "message": "sleep interrupted",
            "phase": "retry_sleep",
        }
        assert g2.execution_report()["nodes"]["sleep_fail"]["error"]["phase"] == "retry_sleep"


class TestRetainResultEviction:
    def test_evicts_large_payload_mid_graph_after_consumers_complete(self):
        refs: dict[str, weakref.ref] = {}
        observed_alive_during_step1: List[bool] = []
        observed_alive_during_step2: List[bool] = []

        def produce() -> _LargePayload:
            payload = _LargePayload("feature-matrix", 42)
            refs["payload"] = weakref.ref(payload)
            return payload

        def step1(produce: _LargePayload) -> int:
            observed_alive_during_step1.append(refs["payload"]() is not None)
            return produce.value * 2

        def step2(step1: int) -> int:
            gc.collect()
            observed_alive_during_step2.append(refs["payload"]() is not None)
            return step1 + 1

        graph = ExecutableGraph()
        graph.create_node("produce", produce, retain_result=False)
        graph.create_node("step1", step1, predecessors=["produce"])
        graph.create_node("step2", step2, predecessors=["step1"])

        result = graph.run()
        gc.collect()

        assert observed_alive_during_step1 == [True]
        # Evicted immediately after step1 finished, before step2 even ran.
        assert observed_alive_during_step2 == [False]
        assert refs["payload"]() is None

        assert "produce" not in result.outputs
        with pytest.raises(KeyError, match="retain_result=False"):
            result.get("produce")
        assert result.outputs["step1"] == 84
        assert result.outputs["step2"] == 85
        assert result.graph.get("produce").result_released is True
        assert result.to_report()["nodes"]["produce"]["result_released"] is True

    def test_retains_payload_until_all_fanout_consumers_finish(self):
        refs: dict[str, weakref.ref] = {}
        seen: List[int] = []

        def produce() -> _LargePayload:
            payload = _LargePayload("shared", 7)
            refs["payload"] = weakref.ref(payload)
            return payload

        def consumer_a(produce: _LargePayload) -> int:
            seen.append(produce.value)
            return produce.value + 1

        def consumer_b(produce: _LargePayload) -> int:
            seen.append(produce.value)
            return produce.value + 2

        graph = ExecutableGraph()
        graph.create_node("produce", produce, retain_result=False)
        graph.create_node("consumer_a", consumer_a, predecessors=["produce"])
        graph.create_node("consumer_b", consumer_b, predecessors=["produce"])

        result = graph.run()
        gc.collect()

        assert seen == [7, 7]
        assert result.outputs["consumer_a"] == 8
        assert result.outputs["consumer_b"] == 9
        assert "produce" not in result.outputs
        assert refs["payload"]() is None

    def test_evicts_payload_forwarded_through_decision_and_router_nodes(self):
        refs: dict[str, weakref.ref] = {}
        alive_in_final: List[bool] = []

        def produce() -> _LargePayload:
            payload = _LargePayload("panel-frame", 10)
            refs["payload"] = weakref.ref(payload)
            return payload

        def is_positive(produce: _LargePayload) -> bool:
            return produce.value > 0

        def route_mode(produce: _LargePayload) -> str:
            return "fast" if produce.value >= 10 else "slow"

        def fast_est(produce: _LargePayload) -> int:
            return produce.value * 5

        def slow_est(produce: _LargePayload) -> int:
            return produce.value * 2

        def skipped_branch(produce: _LargePayload) -> int:
            return -1

        def finalize(fast_est: int) -> int:
            gc.collect()
            alive_in_final.append(refs["payload"]() is not None)
            return fast_est + 3

        graph = ExecutableGraph()
        graph.create_node("produce", produce, retain_result=False)
        graph.create_decision_node("check", is_positive, predecessors=["produce"])
        graph.create_router_node("router", route_mode, predecessors=["check"])
        graph.create_node("skipped", skipped_branch, predecessors=["check"])
        graph.when_true("check", "router")
        graph.when_false("check", "skipped")

        graph.create_node("fast_est", fast_est, predecessors=["router"])
        graph.create_node("slow_est", slow_est, predecessors=["router"])
        graph.when_route("router", "fast", "fast_est")
        graph.when_route("router", "slow", "slow_est")

        graph.create_node("finalize", finalize, predecessors=["fast_est"])

        result = graph.run()
        gc.collect()

        assert alive_in_final == [False]
        assert refs["payload"]() is None
        assert result.outputs["finalize"] == 53
        assert result.decisions == {"check": True, "router": "fast"}
        assert result.outputs["check"] is True
        assert result.outputs["router"] == "fast"
        assert "produce" not in result.outputs

    def test_input_node_evicts_large_input_including_closure_reference(self):
        payload = _LargePayload("input-spine", 99)
        ref = weakref.ref(payload)

        graph = ExecutableGraph()
        graph.create_input_node("spine", retain_result=False)
        graph.create_node("summarize", lambda spine: spine.value, predecessors=["spine"])

        graph.fit(spine=payload)
        del payload
        gc.collect()

        assert ref() is None
        assert graph.get("spine").result_released is True
        assert graph.get("summarize").get_result_value() == 99

    def test_terminal_node_persists_artifact_before_eviction(self):
        refs: dict[str, weakref.ref] = {}
        sink = MemorySink()

        def produce_summary() -> str:
            payload = _LargePayload("temp", 5)
            refs["payload"] = weakref.ref(payload)
            return f"summary:{payload.value}"

        graph = ExecutableGraph()
        graph.create_node(
            "summary",
            produce_summary,
            save_node=True,
            output_config=OutputConfig(output_type=OutputType.TEXT),
            retain_result=False,
        )
        graph.configure_runtime(sink=sink)

        result = graph.run()
        gc.collect()

        assert sink.get("summary", OutputType.TEXT) == "summary:5"
        assert "summary" not in result.outputs
        assert result.graph.get("summary").result_released is True
        assert refs["payload"]() is None

    def test_real_panel_dataset_end_to_end_with_retry_and_eviction(self, minimum_wage_data, tmp_path):
        """Exercise RetryPolicy + retain_result=False on the bundled mpdta panel dataset."""
        from pyautocausal import create_panel_graph

        attempts = {"count": 0}
        retries: List[int] = []
        raw_ref: dict[str, weakref.ref] = {}

        class RetryTracker(BaseExecutionHook):
            def on_node_retry(self, graph, node, attempt, error, delay):
                retries.append(attempt)

        def fetch_panel_data() -> pd.DataFrame:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise _TransientError("transient warehouse timeout", transient=True)
            frame = minimum_wage_data.rename(
                columns={"countyreal": "id_unit", "year": "t", "lemp": "y"}
            )
            frame["treat"] = (
                (frame["first.treat"] > 0) & (frame["t"] >= frame["first.treat"])
            ).astype(int)
            out = frame[["id_unit", "t", "treat", "y", "lpop"]].copy()
            raw_ref["df"] = weakref.ref(out)
            return out

        ingest = ExecutableGraph()
        ingest.create_node(
            "fetch_panel",
            fetch_panel_data,
            retry_policy=RetryPolicy(
                max_attempts=3,
                retry_on=(_TransientError,),
                retry_if=lambda exc: getattr(exc, "transient", False),
                sleep_fn=lambda _: None,
            ),
            retain_result=False,
        )

        panel = create_panel_graph(output_dir=tmp_path)
        # Wire the fetched DataFrame into the panel pipeline's InputNode
        panel.get("df").retain_result = False
        ingest.merge_with(panel, ingest.get("fetch_panel") >> panel.get("df"))
        ingest.configure_runtime(output_path=tmp_path, hooks=[RetryTracker()])

        result = ingest.run()
        gc.collect()

        assert attempts["count"] == 2
        assert retries == [1]
        assert result.graph.get("fetch_panel").retry_count == 1
        assert result.graph.get("fetch_panel").result_released is True
        assert "fetch_panel" not in result.outputs
        assert "df" not in result.outputs
        assert result.state("cs_never_treated") == NodeState.COMPLETED
        att = result.get("cs_never_treated").model["overall_effect"].atte["overall_att"]
        assert float(att) < 0  # minimum wage effect in Callaway & Sant'Anna (2021) mpdta is negative
        assert raw_ref["df"]() is None
