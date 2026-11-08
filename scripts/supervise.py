"""Run a command and give it another go when it stalls or dies: for long jobs that nobody watches.

    uv run python scripts/supervise.py --log run.log --stall 1200 --tries 5 -- <command> [args...]

The command's output is appended to the log. When the log has not grown for `--stall` seconds the command is killed (with the processes it started) and run again, up to `--tries` times; a command
that exits with 0 ends this. The command has to be able to go on where it stopped, which is what makes a restart worth anything. The exit code is the last run's.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

POLL = 30  # seconds between looks at the log


def run_once(command: list[str], log: Path, stall: float) -> int:
    """One run of `command`; -9 when it was killed for stalling."""
    with log.open("ab") as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        while process.poll() is None:
            time.sleep(POLL)
            if time.time() - log.stat().st_mtime > stall:
                print(f"[supervise] no output for {stall:.0f} s: killing {process.pid}", flush=True)
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return -9
        return process.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument(
        "--stall", type=float, default=1200, help="seconds without new output after which the command is killed (default 1200)"
    )
    parser.add_argument("--tries", type=int, default=5)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    code = 1
    for attempt in range(1, args.tries + 1):
        print(f"[supervise] try {attempt} of {args.tries}: {' '.join(command)}", flush=True)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.touch()
        code = run_once(command, args.log, args.stall)
        print(f"[supervise] exit code {code}", flush=True)
        if code == 0:
            break
    sys.exit(code)


if __name__ == "__main__":
    main()
