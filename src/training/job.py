"""What runs on a pod: stages, one after the other, and the code they run with.

A stage is a script of the job directory with its arguments and environment. The first one (the training) is `required`: when it fails nothing after it runs and its exit code is the job's.
The others (the sweep, the predictions, the scores, the upload) leave a failure in `out/<stage>.status` and the log and go on to the next, because what they need of the stages
before may be there anyway; the launcher reads the statuses after the job and decides what it can still publish. Adding a stage is adding an entry to the list.
"""

import io
import shlex
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

PYTHON = "3.12"  # of the uv environments of the stages
RUN_LOG = "run.log"
EXIT_CODE = "exit_code"
STATUS = ".status"  # out/<stage>.status holds the exit code of the stage


@dataclass(frozen=True)
class Stage:
    name: str  # also the name of its status file, out/<name>.status
    script: str  # in the job directory
    args: Sequence[str] = ()
    env: Mapping[str, str] = field(default_factory=lambda: dict[str, str]())
    required: bool = False  # a failure ends the job with the stage's exit code

    def command(self) -> str:
        env = "".join(f"{k}={shlex.quote(v)} " for k, v in self.env.items())
        return (
            f"stage {shlex.quote(self.name)} env {env}uv run --python {PYTHON} {shlex.quote(self.script)} {shlex.join(self.args)}".rstrip()
        )


def render(stages: Sequence[Stage]) -> str:
    """The shell script that runs the stages in `~/job`. Its last act is writing the job's exit code, which the launcher waits for."""
    function = (
        f'stage() {{ name=$1; shift; "$@" >> {RUN_LOG} 2>&1; code=$?; mkdir -p out; echo $code > "out/$name{STATUS}"; '
        f'[ $code -eq 0 ] || echo "stage $name failed ($code)" >> {RUN_LOG}; return $code; }}'
    )
    lines = ["#!/bin/bash", "cd ~/job", "set -a; . ./.env; set +a", "export UV_NO_PROGRESS=1", function]
    for stage in stages:
        if stage.required:
            lines += [f"{stage.command()}; code=$?", f"if [ $code -ne 0 ]; then echo $code > {EXIT_CODE}; exit $code; fi"]
        else:
            lines.append(f"{stage.command()} || true")
    return "\n".join([*lines, f"echo 0 > {EXIT_CODE}", ""])


def statuses(out: Path) -> dict[str, int]:
    """The exit code of every stage that finished, from the status files copied off the pod."""
    return {
        f.name.removesuffix(STATUS): int(f.read_text().strip())
        for f in sorted(out.glob(f"*{STATUS}"))
        if f.read_text().strip().lstrip("-").isdigit()
    }


def failed(stages: Sequence[Stage], found: Mapping[str, int]) -> list[str]:
    """The stages that did not finish with exit code 0: those that failed and those that never started."""
    return [stage.name for stage in stages if found.get(stage.name) != 0]


@dataclass(frozen=True)
class Source:
    """Files of the repository that go into the job directory."""

    root: Path
    prefix: str  # the directory of the job they land in ("" for its top)
    pattern: str = "*.py"
    skip: Sequence[str] = ()  # file names left out
    recursive: bool = False

    def files(self) -> dict[str, Path]:
        found = sorted(self.root.rglob(self.pattern) if self.recursive else self.root.glob(self.pattern))
        return {f"{self.prefix}{f.relative_to(self.root).as_posix()}": f for f in found if f.is_file() and f.name not in self.skip}


def collect(sources: Sequence[Source], extra: Mapping[str, Path] | None = None) -> dict[str, Path]:
    """Every file of the job by its path in the job directory."""
    files: dict[str, Path] = dict(extra or {})
    for source in sources:
        files |= source.files()
    return files


def pack(files: Mapping[str, Path]) -> bytes:
    """The files as a tar to unpack into the job directory."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for arcname, path in sorted(files.items()):
            tar.add(path, arcname=arcname)
    return buf.getvalue()
