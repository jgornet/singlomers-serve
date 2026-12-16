"""Settings of the process that make a Cedana checkpoint and a restore succeed.

CRIU and cedana-gpu checkpoint every process, thread and open file of the container. A server that starts
worker processes, opens network connections or maps large files makes a dump fail or a restore differ. The
settings here must be applied before `torch` is imported: OpenMP reads its thread count 1 time, at load.
"""

import os
from pathlib import Path


def cpu_limit() -> int:
    """The number of CPUs that the cgroup of the container allows, else the number of CPUs of the machine.

    A restore can run on another node. The thread count must come from the pod, not from the node.
    """
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, len(os.sched_getaffinity(0)))


def prepare_process(threads: int | None = None, deterministic: bool = False) -> int:
    """Set the environment for a checkpoint. Call it before `import torch`. Returns the thread count."""
    threads = threads or cpu_limit()
    if deterministic:
        # cuBLAS reads this when it creates its handle. torch.use_deterministic_algorithms() needs it.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(threads)
    # No connection to the Hub at load time, and none open at dump time. The weights are in the image.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return threads


def apply_torch_threads(threads: int) -> None:
    """Fix the thread pools of torch. Call it after `import torch`."""
    import torch

    torch.set_num_threads(threads)
    # The pool between operators starts threads on first use. 1 keeps the set of threads fixed.
    torch.set_num_interop_threads(1)
