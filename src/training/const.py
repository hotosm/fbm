"""What `train.py` asks RunPod for. Fixed: change them here, there are no flags."""

MAX_HOURS = 8.0  # hard limit on the pod's lifetime: the worker stops itself ~25 min before, the watchdog deletes the pod at it (+30 min grace)
BUDGET = 10.0  # dollars the pod may cost; the job is stopped before that (pod price x time, setup included)
GPUS = (  # RunPod GPU type ids, tried in this order
    "NVIDIA GeForce RTX 4090",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA RTX A5000",
    "NVIDIA RTX A6000",
    "NVIDIA A40",
    "NVIDIA L40S",
)
CLOUD: str = "COMMUNITY"  # about 2.5x cheaper than SECURE, which is taken when the community cloud has none of the GPUs. a pod that is slow or disappears is replaced and the job resumes from its last finished epoch
MIN_VCPU = 16  # vCPUs per GPU wanted: the targets are computed on the CPU in the loader workers. 12 and 8 are tried when nothing has that many
SLOW_FRAC = 0.4  # a pod that trains slower than this part of the samples/s a healthy one reaches with its GPU and recipe is replaced; no check when that speed is unknown
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
POD_DISK_GB = 60
