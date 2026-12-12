"""Async bridge queue and plain-delta SSE JSON parity for gmlx serve."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from gmlx._vendor.mlx_vlm.server.generation import (
    StreamingToken,
    _AsyncBridgeQueue,
    _TokenIterator,
)
from gmlx._vendor.mlx_vlm.server.openai import (
    _format_plain_sse_delta,
    _sse_fast_mode,
)
from gmlx._vendor.mlx_vlm.server.schemas import (
    ChatMessage,
    ChatStreamChoice,
    ChatStreamChunk,
    StreamingTimings,
)


def _assert_no_nulls(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert v is not None, f"null value at {path}.{k}"
            _assert_no_nulls(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nulls(v, f"{path}[{i}]")


def test_async_bridge_queue_delivers_tokens_errors_timeout_and_close():
    # 1. Consumer awaits an empty queue before producer pushes tokens.
    async def run_empty_wait_ok():
        q = _AsyncBridgeQueue()
        it = _TokenIterator(q, 1, lambda uid: None, 5.0)
        toks = [
            StreamingToken(text="hi", token=1, logprobs=0.0, finish_reason=None),
            StreamingToken(text="!", token=2, logprobs=0.0, finish_reason="stop"),
        ]
        consumer_waiting = threading.Event()

        def producer():
            assert consumer_waiting.wait(timeout=5.0)
            for t in toks:
                q.put(t)
            q.put(None)

        th = threading.Thread(target=producer)
        th.start()
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(it.anext())
        # Yield once to let anext() bind the loop and enter event.wait().
        loop.call_soon(consumer_waiting.set)
        got = []
        first = await task
        assert first is not None
        got.append(first.text)
        while True:
            item = await it.anext()
            if item is None:
                break
            got.append(item.text)
        th.join()
        return got

    assert asyncio.run(run_empty_wait_ok()) == ["hi", "!"]

    # 2. Exception propagation.
    async def run_err():
        q = _AsyncBridgeQueue()
        it = _TokenIterator(q, 2, lambda uid: None, 5.0)
        q.put(ValueError("boom"))
        with pytest.raises(ValueError, match="boom"):
            await it.anext()

    asyncio.run(run_err())

    # 3. Timeout cancels the iterator and raises RuntimeError.
    async def run_timeout():
        cancelled = []
        q = _AsyncBridgeQueue()
        it = _TokenIterator(q, 3, cancelled.append, 0.001)
        with pytest.raises(RuntimeError, match="Timed out waiting"):
            await it.anext()
        assert cancelled == [3]

    asyncio.run(run_timeout())

    # 4. Cancellation / close() calls cancel_fn and ends iteration.
    async def run_cancel_close():
        cancelled = []
        q = _AsyncBridgeQueue()
        it = _TokenIterator(q, 4, cancelled.append, 5.0)
        task = asyncio.create_task(it.anext())
        await asyncio.wait_for(asyncio.gather(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        it.close()
        assert cancelled == [4]
        assert await it.anext() is None

    asyncio.run(run_cancel_close())


@pytest.mark.parametrize("vanilla_patch", [False, True], ids=["stock", "vanilla"])
@pytest.mark.parametrize("content,reasoning,rate", [
    ('hello "world"\n', None, 42.5),
    (None, "thinking: \u03b1\u03b2", 12.25),
    ("ans", "step", None),
    ("x", None, 0.0),
])
def test_fast_sse_delta_matches_pydantic_schema(vanilla_patch, content, reasoning, rate):
    """_format_plain_sse_delta matches ChatStreamChunk.model_dump_json() both
    with stock Pydantic and with install_vanilla_stream_chunks (exclude_none)."""
    from gmlx.serve.patches.chat_behavior import install_vanilla_stream_chunks

    orig_dump = ChatStreamChunk.model_dump_json
    try:
        if vanilla_patch:
            install_vanilla_stream_chunks()
            assert _sse_fast_mode() is True
        else:
            ChatStreamChunk.model_dump_json = ChatStreamChunk.__mro__[1].model_dump_json
            assert _sse_fast_mode() is False

        req_id = "chatcmpl-test-1"
        model = "qwen4-35b"
        created = int(time.time())
        want = ChatStreamChunk(
            id=req_id,
            created=created,
            model=model,
            choices=[
                ChatStreamChoice(
                    delta=ChatMessage(
                        role="assistant",
                        content=content,
                        reasoning=reasoning,
                    ),
                )
            ],
            timings=StreamingTimings(predicted_per_second=rate),
        ).model_dump_json()

        line = _format_plain_sse_delta(
            json.dumps(req_id, ensure_ascii=False),
            json.dumps(model, ensure_ascii=False),
            created,
            content,
            reasoning,
            rate,
            exclude_none=vanilla_patch,
        )
        assert line.startswith("data: ") and line.endswith("\n\n")
        got = line[len("data: "):-2]
        got_obj = json.loads(got)
        assert got_obj == json.loads(want)
        if vanilla_patch:
            _assert_no_nulls(got_obj)

        # Custom non-gmlx wrapper declines the fast path cleanly.
        def _custom_dump(self, **kwargs):
            return orig_dump(self, **kwargs)

        ChatStreamChunk.model_dump_json = _custom_dump
        assert _sse_fast_mode() is None
    finally:
        ChatStreamChunk.model_dump_json = orig_dump
