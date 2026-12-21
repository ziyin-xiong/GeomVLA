"""Runtime helpers for LIBERO online evaluation."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
import yaml

_BENCHMARK_MODULES = None
_LIBERO_ROOT: Optional[str] = None

def _import_robosuite(log_file: str) -> None:
    """Import robosuite with its file log at ``log_file`` instead of /tmp/robosuite.log."""
    if "robosuite" in sys.modules:
        return
    import importlib
    import logging

    log_file = os.path.abspath(log_file)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    file_handler = logging.FileHandler

    class _LocalFileHandler(file_handler):
        def __init__(self, filename, *args, **kwargs):
            if os.path.abspath(filename) == "/tmp/robosuite.log":
                filename = log_file
            super().__init__(filename, *args, **kwargs)

    logging.FileHandler = _LocalFileHandler
    try:
        importlib.import_module("robosuite")
    finally:
        logging.FileHandler = file_handler


def prepare_libero_runtime(libero_root: str, robosuite_log: str = "robosuite.log") -> str:
    """Point LIBERO path config at the requested repo before importing libero."""
    global _BENCHMARK_MODULES, _LIBERO_ROOT

    _import_robosuite(robosuite_log)

    libero_root = os.path.abspath(libero_root)
    libero_pkg_root = os.path.join(libero_root, "libero", "libero")
    default_cache_root = Path(
        os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
    )
    config_dir = os.path.abspath(
        os.environ.get(
            "GEOMVLA_LIBERO_CONFIG_DIR",
            default_cache_root / "geomvla" / "libero",
        )
    )
    os.makedirs(config_dir, exist_ok=True)

    config = {
        "benchmark_root": libero_pkg_root,
        "bddl_files": os.path.join(libero_pkg_root, "bddl_files"),
        "init_states": os.path.join(libero_pkg_root, "init_files"),
        "datasets": os.path.join(libero_pkg_root, "..", "datasets"),
        "assets": os.path.join(libero_pkg_root, "assets"),
    }
    config_file = os.path.join(config_dir, "config.yaml")
    with open(config_file, "w", encoding="utf-8") as handle:
        yaml.dump(config, handle)

    os.environ["LIBERO_CONFIG_PATH"] = config_dir
    if libero_root not in sys.path:
        sys.path.insert(0, libero_root)

    if _LIBERO_ROOT != libero_root:
        _BENCHMARK_MODULES = None
        _LIBERO_ROOT = libero_root
        for module_name in list(sys.modules):
            if module_name == "libero" or module_name.startswith("libero."):
                del sys.modules[module_name]

    if _BENCHMARK_MODULES is None:
        from libero.libero import get_libero_path
        from libero.libero.benchmark import get_benchmark
        from libero.libero.envs import DummyVectorEnv, OffScreenRenderEnv

        _BENCHMARK_MODULES = {
            "get_libero_path": get_libero_path,
            "get_benchmark": get_benchmark,
            "DummyVectorEnv": DummyVectorEnv,
            "OffScreenRenderEnv": OffScreenRenderEnv,
        }

    return libero_root


def _require_modules():
    if _BENCHMARK_MODULES is None:
        raise RuntimeError("Call prepare_libero_runtime() before using LIBERO helpers.")
    return _BENCHMARK_MODULES


def build_benchmark(benchmark_name: str, task_order_index: int):
    mods = _require_modules()
    return mods["get_benchmark"](benchmark_name)(task_order_index)


def build_task_bddl_path(task) -> str:
    mods = _require_modules()
    return os.path.join(
        mods["get_libero_path"]("bddl_files"),
        task.problem_folder,
        task.bddl_file,
    )


def load_init_states(task, benchmark=None, task_id: Optional[int] = None) -> torch.Tensor:
    if benchmark is not None and task_id is not None and hasattr(
        benchmark, "get_task_init_states"
    ):
        return benchmark.get_task_init_states(task_id)

    mods = _require_modules()
    init_states_path = os.path.join(
        mods["get_libero_path"]("init_states"),
        task.problem_folder,
        task.init_states_file,
    )
    return torch.load(init_states_path)


def create_vectorized_env(
    task,
    img_h: int,
    img_w: int,
    num_envs: int,
    controller: str = "OSC_POSE",
):
    mods = _require_modules()
    env_args = {
        "bddl_file_name": build_task_bddl_path(task),
        "camera_heights": img_h,
        "camera_widths": img_w,
        "camera_names": ["agentview", "robot0_eye_in_hand"],
        "camera_depths": True,
        "controller": controller,
    }
    return mods["DummyVectorEnv"](
        [lambda: mods["OffScreenRenderEnv"](**env_args) for _ in range(num_envs)]
    )


def select_task_ids(
    benchmark,
    all_tasks: bool,
    task_id: int,
    task_start: int,
    task_end: int,
) -> Sequence[int]:
    if all_tasks or task_id < 0:
        stop = benchmark.n_tasks if task_end < 0 else min(task_end, benchmark.n_tasks)
        start = max(0, task_start)
        if start >= stop:
            raise ValueError(
                f"Invalid task range [{start}, {stop}) for benchmark with "
                f"{benchmark.n_tasks} tasks."
            )
        return list(range(start, stop))
    if task_id < 0 or task_id >= benchmark.n_tasks:
        raise ValueError(
            f"task_id={task_id} is out of range for benchmark with "
            f"{benchmark.n_tasks} tasks."
        )
    return [task_id]


def save_results(output_file: str, payload: Dict):
    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
