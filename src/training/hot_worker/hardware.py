"""What the machine is doing, for the log and for later analysis of a run."""

import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Protocol

import torch

from . import recipe
from .config import Config

GPU_FIELDS = (
    "gpu_util",
    "gpu_mem_util",
    "gpu_mem_mb",
    "gpu_power_w",
    "sm_clock_mhz",
    "gpu_temp_c",
)


def gpu_stats(device: torch.device) -> dict[str, float]:
    """Utilisation, memory, power, clock and temperature of the GPU, from nvidia-smi; empty on anything else."""
    if device.type != "cuda":
        return {}
    query = "utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu"
    try:
        done = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return dict(zip(GPU_FIELDS, (float(x) for x in done.stdout.split(",")), strict=True))
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def host_stats(device: torch.device) -> dict[str, float]:
    """Load, the peak memory of this process, and the peak GPU memory."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1 << 20 if sys.platform == "darwin" else 1 << 10
    )  # bytes on a Mac, KB on Linux
    stats = {"load1": round(os.getloadavg()[0], 1), "main_rss_mb": round(peak)}
    if device.type == "cuda":
        stats["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    return stats


class _DeviceProperties(Protocol):
    name: str
    total_memory: int


def _properties() -> _DeviceProperties:
    return torch.cuda.get_device_properties(0)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # torch's stub returns Unknown


def system_info(cfg: Config, device: torch.device) -> dict[str, str | float | None]:
    info: dict[str, str | float | None] = {
        "torch": torch.__version__,
        "device": str(device),
        "cpu_count": os.cpu_count(),
        "procs": cfg.procs,
        "batch_size": cfg.batch_size,
        "grad_accum": recipe.GRAD_ACCUM,
        "img_size": cfg.img_size,
        "python": sys.version.split()[0],
    }
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError, AttributeError):
        pass
    if device.type == "cuda":
        props = _properties()
        info.update(
            gpu=props.name,
            gpu_mem_gb=round(props.total_memory / 2**30, 1),
            cuda=torch.version.cuda,
            **gpu_stats(device),
        )
    return info


def memory_limit() -> int:
    """Bytes this container may use: the cgroup limit, else the machine's RAM."""
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            value = Path(path).read_text().strip()
        except OSError:
            continue
        if value.isdigit() and int(value) < 1 << 50:  # "max", or a huge number, means no limit
            return int(value)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 8 << 30
