"""Validate a local job list before the workers load the model."""

import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

from .taylor import DEFAULT_STEPS, resolve

_FIELDS = {
    "taylor_skip_steps",
    "taylor_cache",
    "task",
    "prompt",
    "image_path",
    "reference_groups",
    "resolution",
    "fps",
    "seconds",
    "progressive_resolution",
    "seed",
    "output",
    "aspect_ratio",
    "video_decoder",
    "infer_steps",
    "steps",
    "generate_audio",
}


def read_requests(path, default=None, default_steps=None):
    default = [] if default is None else default
    jobs = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("--requests-json requires a nonempty JSON array")
    outputs = set()
    result = []
    for i, job in enumerate(jobs):
        try:
            row = normalize(job, default, default_steps=default_steps)
            output = row["save_result_path"]
            if output in outputs or output == str(Path(path).resolve()):
                raise ValueError("duplicate or conflicting output")
            outputs.add(output)
            result.append(row)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"request {i}: {exc}") from exc
    return result


def normalize(job, default, default_steps=None):
    if not isinstance(job, dict):
        raise TypeError("expected an object")
    if unknown := job.keys() - _FIELDS:
        raise ValueError(f"unknown fields {sorted(unknown)}")
    job = job.copy()
    if "steps" in job and "infer_steps" in job:
        raise ValueError("choose steps or infer_steps")
    if "steps" in job:
        if type(job["steps"]) is not int:
            raise ValueError("steps must be an integer")
        job["infer_steps"] = job.pop("steps")
    elif default_steps is not None and "infer_steps" not in job:
        job["infer_steps"] = default_steps
    task = job.setdefault("task", "t2av")
    if task not in ("t2av", "i2av"):
        raise ValueError("task must be t2av or i2av")
    for key in ("prompt", "output") + (("image_path",) if task == "i2av" else ()):
        if not isinstance(job.get(key), str) or not job[key].strip():
            raise ValueError(f"{key} required")
    if task == "t2av" and "image_path" in job:
        raise ValueError("image_path requires i2av")
    for key in ("seed", "infer_steps"):
        if key in job and type(job[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if job.get("infer_steps", DEFAULT_STEPS) < 1:
        raise ValueError("infer_steps must be positive")
    for key in ("generate_audio", "progressive_resolution"):
        if key in job and type(job[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if job.get("resolution", "720p") not in ("540p", "720p") or job.get("fps", 25) not in (12.5, 25):
        raise ValueError("unsupported resolution or fps")
    seconds = job.get("seconds", 10)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive")
    if job.get("progressive_resolution") and (
        job.get("resolution", "720p") != "720p"
        or job.get("fps", 25) != 25
        or job.get("infer_steps", DEFAULT_STEPS) != DEFAULT_STEPS
    ):
        raise ValueError(f"progressive_resolution requires 720p, 25 fps and {DEFAULT_STEPS} steps")
    refs = job.get("reference_groups", [])
    if not isinstance(refs, str) and not (
        isinstance(refs, list) and all(isinstance(r, dict) for r in refs)
    ):
        raise ValueError("reference_groups must be a group array, JSON string or path")
    job["save_result_path"] = str(Path(job.pop("output")).expanduser().resolve())
    skip = resolve(job, default)
    job.pop("taylor_cache", None)
    job["taylor_skip_steps"] = skip
    return job


def validate_schema(job, schemas):
    request = job.copy()
    skip = request.pop("taylor_skip_steps")
    fields = schemas[request["task"]].model_validate(request).model_dump(exclude_unset=True)
    return {**fields, "taylor_skip_steps": skip}


def run_one(runner, job):
    request = job.copy()
    skip = request.pop("taylor_skip_steps", None)
    if skip is not None:
        config = runner.config
        previous = config.get("taylor_skip_steps")
        config["taylor_skip_steps"] = skip
    try:
        runner.run_request(runner.prepare_request(request))
    finally:
        if skip is not None:
            if previous is None:
                config.pop("taylor_skip_steps", None)
            else:
                config["taylor_skip_steps"] = previous
        runner.clear_warmup_state()


def run_requests(runner, jobs):
    for job in jobs:
        run_one(runner, job)


def batch_infer(path, *, server=None):
    """Use the same distributed initialization and request lifecycle as LightX2V ddc71f14."""
    import torch.distributed as dist
    from lightx2v.models.runners.config import validate_config_paths
    from lightx2v.models.runners.registry import get_model_spec
    from lightx2v.models.runners.request_args import create_request_model
    from lightx2v.models.runners.runner_factory import build_runner
    from lightx2v.utils.cli import parse_cli_inputs
    from lightx2v.utils.parallel import configure_nccl_graph, init_parallel
    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

    args, config, _ = parse_cli_inputs()
    spec = get_model_spec(config["model_cls"])
    schemas = {
        task: create_request_model("KitRequest", spec.get_arguments(config, task))
        for task in spec.get_tasks(config)
    }
    jobs = []
    if path:
        for job in json.loads(Path(path).read_text()):
            job.setdefault("taylor_skip_steps", config.get("taylor_skip_steps", []))
            jobs.append(validate_schema(job, schemas))
    configure_nccl_graph(config)
    stack = ExitStack()
    runner = None
    try:
        if config.get("parallel"):
            PLATFORM_DEVICE_REGISTER[os.environ["PLATFORM"]].init_parallel_env()
            init_parallel(config)
        validate_config_paths(config)
        if server:
            from ...serve.runtime import service

            serve = stack.enter_context(service(server, schemas, config.get("taylor_skip_steps", [])))
        runner = build_runner(config)
        spec.prepare_runner(runner, args)
        if server:
            serve(runner)
        else:
            run_requests(runner, jobs)
    finally:
        try:
            stack.close()
        finally:
            try:
                if runner is not None:
                    runner.close()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()
