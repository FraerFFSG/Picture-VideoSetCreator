from __future__ import annotations

import subprocess
import time


def run_cancellable(command, *, timeout, should_cancel=None, creationflags=0):
    if should_cancel and should_cancel():
        raise InterruptedError("cancelled")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               stdin=subprocess.DEVNULL, creationflags=creationflags)
    deadline = time.monotonic() + timeout
    try:
        while True:
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                stdout, stderr = process.communicate(timeout=min(.2, remaining))
                return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
