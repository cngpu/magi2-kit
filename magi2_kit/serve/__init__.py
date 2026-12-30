"""Serve one resident LightX2V runner per worker with a local HTTP queue."""

import signal
import subprocess
from pathlib import Path

from ..integrations import lightx2v


def add_arguments(parser):
    lightx2v.add_arguments(parser, serving=True)


def run(args):
    return lightx2v.run(args)


def launch(cmd, env, stop_file):
    # Keep torchrun's elastic signal handlers out of the foreground process group.
    # Rank zero broadcasts the shutdown after any current generation completes.
    def request_stop(*_):
        Path(stop_file).touch()

    old = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with subprocess.Popen(cmd, env=env, start_new_session=True) as process:
            return process.wait()
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
