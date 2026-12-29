"""Run one command per GPU at the same time.

    python kaggle/pair.py "lfmri train a.yaml --seed 0" "lfmri train a.yaml --seed 1"

One failing command must not cost the other its hours of GPU time, so both always
run to the end. The script fails afterwards if any command failed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading


def main(commands: list[str]) -> int:
    codes = [1] * len(commands)
    threads = max(1, (os.cpu_count() or 1) // max(1, len(commands)))

    def run(i: int) -> None:
        # Without a limit every process would start one thread per core.
        env = os.environ | {
            "CUDA_VISIBLE_DEVICES": str(i),
            "OMP_NUM_THREADS": str(threads),
            "PYTHONUNBUFFERED": "1",
        }
        process = subprocess.Popen(
            commands[i],
            shell=True,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        for line in process.stdout:
            print(f"[gpu {i}] {line}", end="", flush=True)
        codes[i] = process.wait()

    workers = [threading.Thread(target=run, args=(i,)) for i in range(len(commands))]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    for i, code in enumerate(codes):
        print(f"[gpu {i}] exit code {code}: {commands[i]}", flush=True)
    return int(any(codes))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1:]))
