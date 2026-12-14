"""【ml/rollout/ 进程通信层】管理常驻 Node 子进程和二进制管道。"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from types import TracebackType
from typing import Self

from contracts import RecurrentSemantics
from ml.networks import Layout
from ml.sampling import EpisodeSpec

from .transitions import Observation, Transition
from .transport import PROTOCOL, Action, BinaryTransport
from .workers import Shard, WorkerClient


class ReadyWorkers[T]:
    """等待首个回包，合并已经到达的其他回包。各管道最多有一个读任务。"""

    def __init__(self, workers: int):
        self._readers = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rollout-reader")
        self._ready: SimpleQueue[tuple[int, Future[T]]] = SimpleQueue()

    def submit(self, index: int, read: Callable[[], T]) -> None:
        """在线程中读回包，保留异常供采集线程处理。"""
        future = self._readers.submit(read)
        future.add_done_callback(lambda done: self._ready.put((index, done)))

    def receive(self) -> list[tuple[int, T]]:
        """阻塞至任一工作进程就绪，顺手取出积累的回包。"""
        index, future = self._ready.get()
        replies = [(index, future.result())]
        while True:
            try:
                index, future = self._ready.get_nowait()
            except Empty:
                return replies
            replies.append((index, future.result()))

    def __enter__(self) -> Self:
        return self

    def close(self, *, wait: bool = True) -> None:
        """结束读线程。挂起的系统读取由进程池关闭管道解除。"""
        self._readers.shutdown(wait=wait, cancel_futures=True)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        # 出错时交由进程池关管道，解除其他读线程的阻塞。
        self.close(wait=error is None)


class SubprocessBinaryTransport(BinaryTransport):
    """一个无缓冲双向管道，错误诊断继承父进程的标准错误流。"""

    def __init__(
        self, worker_id: int, args: Sequence[str], *, worker_script: Path, creationflags: int = 0
    ):
        self.process = subprocess.Popen(
            ["node", str(worker_script), "--worker-id", str(worker_id), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        assert self.process.stdout is not None and self.process.stdin is not None
        super().__init__(self.process.stdout, self.process.stdin, worker_id)

    def close(self) -> None:
        """正常关闭时发出 EOF，超时则强制结束并回收进程。"""
        try:
            self.writer.close()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.reader.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class SubprocessWorkerPool:
    """各工作进程独立握手，采集器在等待回包前可继续向其他进程提交动作。"""

    def __init__(
        self,
        workers: int,
        layout: Layout,
        *,
        worker_script: Path,
        worker_args: Sequence[str] = (),
        rewards: Sequence[str] = ("winLoss", "damage"),
        gamma: float = 0.997,
        horizon: int = 3600,
        semantics: RecurrentSemantics | None = None,
        creationflags: int = 0,
    ):
        if workers < 1:
            raise ValueError("Expected at least one worker")
        semantics = semantics or PROTOCOL.recurrentSemantics
        args = [
            "--blocks",
            ",".join(layout.block_ids),
            "--rewards",
            ",".join(rewards),
            "--gamma",
            str(gamma),
            "--horizon",
            str(horizon),
            "--reset-on-round",
            str(int(semantics["resetOnRound"])),
            "--observe-forced",
            str(int(semantics["observeForcedSpan"])),
        ]
        args.extend(worker_args)
        with ExitStack() as stack:
            self.transports = [
                stack.enter_context(
                    SubprocessBinaryTransport(
                        i, args, worker_script=worker_script, creationflags=creationflags
                    )
                )
                for i in range(workers)
            ]
            self.clients = [
                WorkerClient(t, layout, semantics, cycle_head="--cycle-head" in worker_args)
                for t in self.transports
            ]
            self._stack = stack.pop_all()

    def reset(self, episodes: Sequence[EpisodeSpec]) -> list[Shard]:
        """按输入顺序均分环境，同一分片共享一个客户端。"""
        width, remainder = divmod(len(episodes), len(self.clients))
        if not width or remainder:
            raise ValueError("Expected equal nonempty shards")
        observations: dict[int, dict[int, Observation]] = {}
        with ReadyWorkers[dict[int, Observation]](len(self.clients)) as readers:
            for i, client in enumerate(self.clients):
                specs = dict(enumerate(episodes[i * width : (i + 1) * width]))
                readers.submit(i, partial(client.reset, specs))
            while len(observations) < len(self.clients):
                observations.update(readers.receive())
        return [Shard(client, observations[i]) for i, client in enumerate(self.clients)]

    def submit(self, worker_id: int, actions: Sequence[Action]) -> None:
        """发出一批动作，立即返回。"""
        self.clients[worker_id].submit(actions)

    def receive(self, worker_id: int) -> list[Transition]:
        """接收指定工作进程的未完成请求。"""
        return self.clients[worker_id].receive()

    def close(self) -> None:
        """即使其中一个管道出错，也关闭其余管道。"""
        self._stack.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
