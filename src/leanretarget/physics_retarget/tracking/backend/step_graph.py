"""CUDA-graph capture of the collector's fixed-shape step segments.

The action processing, the post-physics pipeline (numerics isolation,
observation, reward, termination, logging) and the reset-phase observation
build run at full width with no data-dependent control flow once every host
read sits behind the graph. Each ``Segment`` runs its body eagerly for
``warmup`` calls (so lazily created buffers exist), captures it once on a side
stream and replays it afterwards.

Contract for a segment body:

* every tensor it reads keeps a fixed address: the owner copies fresh inputs
  into static buffers before ``run`` and clones public outputs after it;
* it never reads the device from the host; log scalars go through ``ScalarSink``
  and come back with one transfer;
* RNG comes from the CUDA generators registered at construction.
"""

from __future__ import annotations

import torch


class ScalarSink:
    """Named scalar log values in one fixed-address device buffer.

    Captured segments write ``values[index]``; the host reads the whole buffer
    once per step. Names register during the warm-up calls; the buffer address
    is frozen before capture.
    """

    def __init__(self, device) -> None:
        self.device = torch.device(device)
        self.names: list[str] = []
        self.values: torch.Tensor | None = None
        self._index: dict[str, int] = {}
        self._frozen = False

    def add(self, name: str, tensor: torch.Tensor) -> None:
        index = self._register(name)
        self.values[index] = tensor

    def extend(self, names, tensor: torch.Tensor) -> None:
        """Store consecutive names from one stacked 1-D tensor."""
        names = tuple(names)
        start = self._register(names[0])
        for name in names[1:]:
            self._register(name)
        if tuple(self.names[start : start + len(names)]) != names:
            raise RuntimeError("stacked scalars must register consecutively")
        self.values[start : start + len(names)] = tensor

    def _register(self, name: str) -> int:
        index = self._index.get(name)
        if index is not None:
            return index
        if self._frozen:
            raise RuntimeError(f"scalar {name!r} first appeared after graph capture")
        index = len(self.names)
        self._index[name] = index
        self.names.append(name)
        grown = torch.zeros(len(self.names), dtype=torch.float32, device=self.device)
        if self.values is not None:
            grown[:-1].copy_(self.values)
        self.values = grown
        return index

    def freeze(self) -> None:
        """No further names: every captured write must have a fixed slot."""
        self._frozen = True

    def take(self) -> dict[str, float]:
        """Return and keep the current values (one device-to-host transfer)."""
        if self.values is None:
            return {}
        return dict(zip(self.names, self.values.detach().cpu().tolist(), strict=True))


class StepLog:
    """Step log values: Python floats when eager, one device buffer when captured.

    ``scalar`` takes a 0-d device tensor. With a sink (captured segments) the
    value lands in the sink under its tag and ``take`` merges it back; without
    one it is read immediately, as the eager path always did.
    """

    def __init__(self, sink: ScalarSink | None = None) -> None:
        self.sink = sink
        self.values: dict[str, float | int] = {}
        self.scalar_names: list[str] = []

    def scalar(self, name: str, tensor: torch.Tensor) -> None:
        if self.sink is None:
            self.values[name] = float(tensor)
        else:
            self.sink.add(name, tensor)
            self.scalar_names.append(name)

    def scaled(self, name: str, tensor: torch.Tensor, factor: float) -> None:
        """Log ``tensor * factor``; the eager read keeps the original host arithmetic."""
        if self.sink is None:
            self.values[name] = float(tensor) * factor
        else:
            self.scalar(name, tensor * factor)

    def stack(self, names, tensor: torch.Tensor) -> None:
        """Log consecutive names from one stacked 1-D device tensor."""
        if self.sink is None:
            self.values.update(zip(names, tensor.detach().cpu().tolist(), strict=True))
        else:
            self.sink.extend(names, tensor)
            self.scalar_names.extend(names)

    def update(self, mapping) -> None:
        self.values.update(mapping)

    def take(self, scalars: dict[str, float] | None = None) -> dict[str, float | int]:
        """This step's log: host constants plus this log's device scalars."""
        if self.sink is None:
            return self.values
        return {**self.values, **{name: scalars[name] for name in self.scalar_names}}


class Verdicts:
    """Deferred fail-closed checks of captured segments.

    A captured body cannot raise on a device verdict: it ANDs them into one
    flag and the owner raises at the host read after the replay.
    """

    def __init__(self, device) -> None:
        self.value = torch.ones((), dtype=torch.bool, device=device)
        self._messages: list[str] = []

    def require(self, ok: torch.Tensor, message: str) -> None:
        self.value.logical_and_(ok)
        self._messages.append(message)

    def poll(self, passed: bool) -> None:
        """Raise at the host read when any deferred verdict failed."""
        if not passed:
            raise ValueError("; ".join(dict.fromkeys(self._messages)) or "captured step failed")


class Segment:
    """Capture-once, replay-always runner for one fixed-shape body."""

    def __init__(
        self,
        body,
        *,
        device,
        generators=(),
        warmup: int = 2,
        before_capture=None,
    ) -> None:
        if torch.device(device).type != "cuda":
            raise ValueError("step graph segments require a CUDA device")
        self._body = body
        self._device = torch.device(device)
        self._generators = tuple(generators)
        self._warmup = warmup
        self._before_capture = before_capture
        self._eager_calls = 0
        self._graph: torch.cuda.CUDAGraph | None = None
        self.replays = 0

    @property
    def captured(self) -> bool:
        return self._graph is not None

    def run(self) -> None:
        """Execute the body: eagerly during warm-up, then by graph replay."""
        if self._graph is not None:
            self._graph.replay()
            self.replays += 1
            return
        self._eager_calls += 1
        if self._eager_calls <= self._warmup:
            self._body()
            return
        self._capture_and_run()

    def _capture_and_run(self) -> None:
        if self._before_capture is not None:
            self._before_capture()
        current = torch.cuda.current_stream(self._device)
        stream = torch.cuda.Stream(device=self._device)
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        for generator in self._generators:
            graph.register_generator_state(generator)
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            self._body()
        current.wait_stream(stream)
        self._graph = graph
        # Capture records device work without executing it.
        graph.replay()
        self.replays += 1
