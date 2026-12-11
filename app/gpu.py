"""Live GPU usage of the server, read with ``nvidia-smi`` (no CUDA context is opened, so it costs no GPU memory).

    snap = read()                     # None when there is no NVIDIA GPU / nvidia-smi
    snap.gpus[0].memory_used_mib
    snap.processes                    # who is using the GPU: user, pid, memory, how long, command

``Sampler`` keeps the last few minutes of readings in memory, shared by every viewer of the app.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass

GPU_FIELDS = ("index", "uuid", "name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu",
              "power.draw", "power.limit")
APP_FIELDS = ("gpu_uuid", "pid", "used_memory")


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    name: str
    utilization: float | None   # % of time a kernel ran in the last sample period
    memory_used_mib: float
    memory_total_mib: float
    temperature: float | None   # °C
    power_draw: float | None    # W
    power_limit: float | None   # W

    @property
    def memory_free_mib(self) -> float:
        return self.memory_total_mib - self.memory_used_mib

    @property
    def memory_percent(self) -> float:
        return 100 * self.memory_used_mib / self.memory_total_mib if self.memory_total_mib else 0.0


@dataclass(frozen=True)
class GpuProcess:
    gpu: int
    pid: int
    user: str
    memory_mib: float
    running_for: str
    command: str


@dataclass(frozen=True)
class Snapshot:
    time: float
    gpus: list[Gpu]
    processes: list[GpuProcess]


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


def _query(kind: str, fields: tuple[str, ...]) -> list[list[str]]:
    out = subprocess.run(["nvidia-smi", f"--query-{kind}={','.join(fields)}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def _owners(pids: list[int]) -> dict[int, tuple[str, str, str]]:
    """pid -> (user, elapsed time, command line) from ps (any user's processes are visible)."""
    if not pids:
        return {}
    out = subprocess.run(["ps", "-o", "pid=,user=,etime=,args=", "-p", ",".join(map(str, pids))],
                         capture_output=True, text=True, timeout=10).stdout
    owners = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            owners[int(parts[0])] = (parts[1], parts[2], parts[3])
    return owners


def parse_gpus(rows: list[list[str]]) -> list[Gpu]:
    return [Gpu(index=int(r[0]), uuid=r[1], name=r[2], utilization=_number(r[3]),
                memory_used_mib=_number(r[4]) or 0.0, memory_total_mib=_number(r[5]) or 0.0,
                temperature=_number(r[6]), power_draw=_number(r[7]), power_limit=_number(r[8]))
            for r in rows if len(r) == len(GPU_FIELDS)]


def read() -> Snapshot | None:
    """One reading of every GPU and of the processes using them, or None without nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        gpus = parse_gpus(_query("gpu", GPU_FIELDS))
        apps = [r for r in _query("compute-apps", APP_FIELDS) if len(r) == len(APP_FIELDS)]
    except (subprocess.SubprocessError, OSError):
        return None
    index = {g.uuid: g.index for g in gpus}
    owners = _owners([int(r[1]) for r in apps if r[1].isdigit()])
    processes = []
    for uuid, pid, mem in apps:
        if not pid.isdigit():
            continue
        user, elapsed, command = owners.get(int(pid), ("?", "?", "?"))
        processes.append(GpuProcess(gpu=index.get(uuid, -1), pid=int(pid), user=user,
                                    memory_mib=_number(mem) or 0.0, running_for=elapsed, command=command))
    return Snapshot(time=time.time(), gpus=gpus, processes=sorted(processes, key=lambda p: -p.memory_mib))


class Sampler:
    """Reads the GPUs every ``every`` seconds in a background thread and keeps the last ``keep`` readings.
    It pauses when nobody has looked for ``idle`` seconds, so an unwatched app does not poll nvidia-smi."""

    def __init__(self, every: float = 2.0, keep: int = 450, idle: float = 300.0):
        self.every, self.idle = every, idle
        self.history: deque[Snapshot] = deque(maxlen=keep)
        self._seen = time.time()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="gpu-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            if time.time() - self._seen < self.idle:
                snap = read()
                if snap is not None:
                    with self._lock:
                        self.history.append(snap)
            time.sleep(self.every)

    def latest(self) -> Snapshot | None:
        """The newest reading (taken now if the sampler was paused or has nothing yet)."""
        self._seen = time.time()
        with self._lock:
            last = self.history[-1] if self.history else None
        if last is None or time.time() - last.time > 2 * self.every:
            last = read()
            if last is not None:
                with self._lock:
                    self.history.append(last)
        return last

    def readings(self) -> list[Snapshot]:
        self._seen = time.time()
        with self._lock:
            return list(self.history)
