"""One-based LightX2V Taylor skip schedules."""

import itertools

DEFAULT = (5, 8, 11, 14)


def schedule(value, steps=16):
    if type(steps) is not int or steps < 1:
        raise ValueError("infer_steps must be a positive integer")
    if isinstance(value, str):
        try:
            value = [int(s) for s in value.split(",")]
        except ValueError as exc:
            raise ValueError("expected comma-separated Taylor step numbers") from exc
    if not isinstance(value, list) or any(type(i) is not int or not 3 <= i < steps for i in value):
        raise ValueError(f"Taylor steps must be integers in [3, {steps})")
    if any(a >= b for a, b in itertools.pairwise(value)):
        raise ValueError("Taylor steps must be strictly increasing")
    if any(c - a == 2 for a, c in zip(value, value[2:])):
        raise ValueError("cannot skip more than two consecutive steps")
    return value.copy()


def resolve(job, default):
    steps = job.get("infer_steps", 16)
    if "taylor_cache" in job and "taylor_skip_steps" in job:
        raise ValueError("choose taylor_cache or taylor_skip_steps")
    if "taylor_cache" in job:
        if type(job["taylor_cache"]) is not bool:
            raise ValueError("taylor_cache must be boolean")
        value = list(DEFAULT) if job["taylor_cache"] else []
    elif "taylor_skip_steps" in job:
        value = job["taylor_skip_steps"]
    else:
        if job.get("progressive_resolution") or steps <= 6 or any(i >= steps for i in default):
            value = []
        else:
            value = default
    if value and job.get("progressive_resolution"):
        raise ValueError("LightX2V disables Taylor during progressive resolution")
    return schedule(value, steps)
