"""Only this thread enters model collectives. HTTP threads enqueue work on rank zero."""

import logging
import signal
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch.distributed as dist

from ..integrations.lightx2v.batch import run_one
from ..integrations.lightx2v.taylor import DEFAULT_STEPS
from .http import listen

LOG = logging.getLogger(__name__)


@contextmanager
def service(options, schemas, default):
    rank = dist.get_rank() if dist.is_initialized() else 0
    with ExitStack() as stack:
        stop = threading.Event()
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                old = signal.signal(sig, lambda *_: stop.set())
                stack.callback(signal.signal, sig, old)
        jobs = None
        if rank == 0:
            http = stack.enter_context(
                listen(
                    options["host"],
                    options["port"],
                    options["output_dir"],
                    options["profile"],
                    default,
                    schemas,
                    default_steps=options.get("default_steps", DEFAULT_STEPS),
                    lora=options.get("lora"),
                )
            )
            jobs = http.jobs
            jobs.stop_event = stop
            jobs.stop_file = Path(options["stop_file"])
            LOG.warning("MAGI-2 listening on http://%s:%d (no authentication)", *http.server_address)
        yield lambda runner: dispatch(runner, jobs, stop)


def dispatch(runner, jobs, stop):
    group = getattr(runner, "host_group", None)
    world = dist.get_world_size(group) if dist.is_initialized() else 1
    if jobs is not None:
        jobs.stop_event = stop
        jobs.model = "ready"
    while True:
        envelope = [None]
        if jobs is not None:
            if jobs.stopping and jobs.pending.empty():
                envelope[0] = "shutdown"
            else:
                # Heartbeats keep peer ranks out of a single long blocking collective while idle.
                envelope[0] = jobs.take()
        if world > 1:
            dist.broadcast_object_list(envelope, src=0, group=group)
        item = envelope[0]
        if item == "shutdown":
            return
        if item is None:
            continue
        uid, job = item
        failed = False
        try:
            run_one(runner, job)
        except Exception:
            LOG.exception("MAGI-2 job %s failed", uid)
            failed = True
        errors = [failed] * world
        if world > 1:
            dist.all_gather_object(errors, failed, group=group)
        if jobs is not None:
            jobs.finish(uid, any(errors))
