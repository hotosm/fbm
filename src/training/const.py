"""What `launch.py` asks RunPod for. Fixed: change them here, there are no flags."""

MAX_HOURS = (
    8.0  # hard limit on the pod's lifetime: the worker stops itself ~25 min before, the watchdog deletes the pod at it (+30 min grace)
)
BUDGET = 5.0
GPUS = (  # RunPod GPU type ids, tried in this order: the two cheap ones, then the 48 GB cards of the secure cloud (an A40 or A6000 is about a 3090 in speed, at $0.59/h); a run that has none waits
    "NVIDIA GeForce RTX 4090",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA A40",
    "NVIDIA RTX A6000",
)
CLOUD: str = "COMMUNITY"  # about 2.5x cheaper than SECURE, which is taken when the community cloud has none of the GPUs. a pod that is slow or disappears is replaced and the job resumes from its last finished epoch
CLOUDS: tuple[str, ...] = (
    "COMMUNITY",
    "SECURE",
)  # the cloud of each try at a pod, in this order: the community cloud first, the secure one (2.5x the price, still about $1.5 for a run) when it has none of the GPUs
MIN_VCPU = (
    16  # vCPUs per GPU wanted: the targets are computed on the CPU in the loader workers. 12 and 8 are tried when nothing has that many
)
SLOW_FRAC = 0.4  # a pod that trains slower than this part of the samples/s a healthy one reaches with its GPU and recipe is replaced; no check when that speed is unknown
CUDA: tuple[
    str, ...
] = ()  # hosts that RunPod is asked for by the CUDA versions they support; empty is any. ("12.8", "12.9", "13.0") found no host for any GPU on 2026-11-02, where without it an H100 was there: the driver is checked on the pod instead (MIN_DRIVER)
MIN_DRIVER = (
    570  # the driver of the machine, as the cu128 wheels of train_worker.py need it; a pod with an older one is deleted and the run stops
)
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
POD_DISK_GB = 60
