"""Main script for training and testing."""

import argparse
import os
from pathlib import Path
import random
import sys
import datetime

import numpy as np

os.environ.setdefault("SCENE_TRAJECTORY_DENOISER_USE_FLASH_ATTN_VARLEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from datasets import fetch_dataset_class
from modeling.policy import fetch_model_class
from utils.common_utils import str2bool, str_none
from utils.trainers import fetch_train_tester


def parse_arguments():
    parser = argparse.ArgumentParser("Parse arguments for main.py")
    # Tuples: (name, type, default)
    arguments = [
        # Dataset/loader arguments
        ('train_data_dir', Path, ''),
        ('eval_data_dir', Path, ''),
        ('train_instructions', Path, ''),
        ('val_instructions', Path, ''),
        ('dataset', str, "Calvin"),
        ('seed', int, 0),
        ('num_workers', int, 4),
        ('batch_size', int, 64),
        ('batch_size_val', int, 64),
        ('chunk_size', int, 1),
        ('memory_limit', float, 8),  # cache limit in GB
        # Logging arguments
        ('base_log_dir', Path, Path(__file__).parent / "train_logs"),
        ('exp_log_dir', Path, "exp"),
        ('run_log_dir', Path, "run"),
        # Training and testing arguments
        ('checkpoint', str_none, None),
        ('val_freq', int, 4000),
        ('lr', float, 1e-4),
        ('lr_scheduler', str, "constant"),
        ('wd', float, 5e-3),
        ('train_iters', int, 600000),
        ('use_compile', str2bool, False),
        ('find_unused_parameters', str2bool, True),
        ('use_ema', str2bool, False),
        # Model arguments: general policy type
        ('model_type', str, 'geomvla_action_denoiser'),
        ('bimanual', str2bool, False),
        ('keypose_only', str2bool, True),
        ('custom_img_size', int, None),
        ('workspace_normalizer_buffer', float, 0.04),
        # Model arguments: encoder
        ('backbone', str, "florence2"),
        # Model arguments: encoder and head
        ('embedding_dim', int, 120),  # divisible by num_attn_heads
        ('num_attn_heads', int, 8),
        ('num_vis_instr_attn_layers', int, 3),
        ('num_history', int, 1),
        # Model arguments: head
        ('num_shared_attn_layers', int, 4),
        ('relative_action', str2bool, False),
        ('rotation_format', str, 'quat_xyzw'),
        ('denoise_timesteps', int, 10),
        ('denoise_model', str, "rectified_flow"),
        # Scene Trajectory Denoiser latent conditioning.
        ('scene_trajectory_denoiser_config', str_none, None),
        ('scene_trajectory_denoiser_checkpoint', str_none, None),
        # Joint-angle denoiser (model_type=geomvla_joint_denoiser).
        ('joint_action_dim', int, 7),
        ('joint_num_layers', int, 4),
    ]
    for arg in arguments:
        parser.add_argument(f'--{arg[0]}', type=arg[1], default=arg[2])

    return parser.parse_args()


def suppress_output_on_non_main(log_dir=None):
    if int(os.environ.get("RANK", 0)) != 0:
        if os.environ.get("GEOMVLA_KEEP_NON_MAIN_OUTPUT", "0") == "1":
            return
        if log_dir is not None and os.environ.get("GEOMVLA_RANK_LOGS", "1") != "0":
            rank = int(os.environ.get("RANK", 0))
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
            rank_log_dir = Path(log_dir) / "rank_logs"
            rank_log_dir.mkdir(exist_ok=True, parents=True)
            sys.stdout = open(
                rank_log_dir / f"rank{rank}_local{local_rank}.out",
                "a",
                buffering=1,
            )
            sys.stderr = open(
                rank_log_dir / f"rank{rank}_local{local_rank}.err",
                "a",
                buffering=1,
            )
        else:
            sys.stdout = open(os.devnull, "w")
            sys.stderr = open(os.devnull, "w")


if __name__ == '__main__':
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    if torch.cuda.is_available():
        torch.set_flush_denormal(True)
    # Arguments
    args = parse_arguments()
    print("Arguments:")
    print(args)
    print("-" * 100)

    log_dir = args.base_log_dir / args.exp_log_dir / args.run_log_dir
    args.log_dir = log_dir
    log_dir.mkdir(exist_ok=True, parents=True)
    print("Logging:", log_dir)
    print(
        "Available devices (CUDA_VISIBLE_DEVICES):",
        os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    print("Device count:", torch.cuda.device_count())
    args.local_rank = int(os.environ["LOCAL_RANK"])
    suppress_output_on_non_main(log_dir)

    # DDP initialization
    torch.cuda.set_device(args.local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://', timeout=datetime.timedelta(hours=2))
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rank_seed = args.seed * 1000 + int(os.environ.get("RANK", 0))
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    torch.cuda.manual_seed_all(rank_seed)

    # Select dataset and model classes
    dataset_class = fetch_dataset_class(args.dataset)
    model_class = fetch_model_class(args.model_type)
    if args.dataset.endswith("Joint") != (args.model_type == "geomvla_joint_denoiser"):
        raise ValueError("Joint datasets require geomvla_joint_denoiser and vice versa.")

    # Run
    TrainTester = fetch_train_tester(args.dataset)
    train_tester = TrainTester(args, dataset_class, model_class)
    train_tester.main()

    # Safe program termination
    if torch.distributed.is_initialized():
        torch.cuda.empty_cache()
        torch.distributed.destroy_process_group()
