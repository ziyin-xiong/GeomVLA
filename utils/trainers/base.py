from copy import deepcopy
import inspect
import os
import random

import numpy as np
import torch
from torch import optim
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange, tqdm
import wandb

from modeling.encoder.text import fetch_tokenizers
from ..common_utils import count_parameters
from ..checkpoint import load_model_state_dict
from ..depth2cloud import fetch_depth2cloud
from ..data_preprocessors import fetch_data_preprocessor
from ..ema import EMA
from ..schedulers import fetch_scheduler
from .utils import compute_metrics

class BaseTrainTester:
    """Train/test a trajectory optimization algorithm."""

    val_eval_save_freq = 5000

    def __init__(self, args, dataset_cls, model_cls):
        """Initialize."""
        self.args = args
        self.dataset_cls = dataset_cls
        self.model_cls = model_cls

        _ckpt_save_freq = os.environ.get("CKPT_SAVE_FREQ", "").strip()
        if _ckpt_save_freq:
            self.val_eval_save_freq = int(_ckpt_save_freq)

        self.preprocessor = fetch_data_preprocessor(self.args.dataset)(
            self.args.keypose_only,
            self.args.num_history,
            custom_imsize=self.args.custom_img_size,
            depth2cloud=fetch_depth2cloud(self.args.dataset)
        )

        if dist.get_rank() == 0:
            self.writer = SummaryWriter(log_dir=args.log_dir)
            wandb.init(
                project="3d-vla",
                name=str(args.run_log_dir) if hasattr(args, 'run_log_dir') else None,
                dir=str(args.log_dir),
                resume="allow"
            )

    def get_datasets(self):
        """Initialize datasets."""
        # Initialize datasets with arguments
        dataset_params = inspect.signature(self.dataset_cls.__init__).parameters
        train_kwargs = {}
        val_kwargs = {}
        if "rotation_format" in dataset_params:
            train_kwargs["rotation_format"] = self.args.rotation_format
            val_kwargs["rotation_format"] = self.args.rotation_format

        train_dataset = self.dataset_cls(
            root=self.args.train_data_dir,
            instructions=self.args.train_instructions,
            relative_action=self.args.relative_action,
            mem_limit=self.args.memory_limit,
            chunk_size=self.args.chunk_size,
            **train_kwargs
        )
        val_dataset = self.dataset_cls(
            root=self.args.eval_data_dir,
            instructions=self.args.val_instructions,
            relative_action=self.args.relative_action,
            mem_limit=0.1,
            chunk_size=self.args.chunk_size,
            max_samples=1000,
            **val_kwargs
        )
        return train_dataset, val_dataset

    def get_loaders(self):
        """Initialize data loaders."""
        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)

        # Datasets
        train_dataset, val_dataset = self.get_datasets()
        collate_fn = base_collate_fn
        # Samplers and loaders. seed=0 reproduces the historical data order.
        seed = getattr(self.args, "seed", 0)
        g = torch.Generator()
        g.manual_seed(seed)
        loader_batch_size = self.args.batch_size // self.args.chunk_size
        val_loader_batch_size = self.args.batch_size_val // self.args.chunk_size
        if loader_batch_size < 1 or val_loader_batch_size < 1:
            raise ValueError(
                "batch_size and batch_size_val must each be at least chunk_size; "
                f"got batch_size={self.args.batch_size}, "
                f"batch_size_val={self.args.batch_size_val}, "
                f"chunk_size={self.args.chunk_size}."
            )
        worker_kwargs = {}
        if self.args.num_workers > 0:
            worker_kwargs = {"prefetch_factor": 4, "persistent_workers": True}
        train_sampler = DistributedSampler(train_dataset, drop_last=True, seed=seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=loader_batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            worker_init_fn=seed_worker,
            collate_fn=collate_fn,
            pin_memory=True,
            sampler=train_sampler,
            drop_last=True,
            generator=g,
            **worker_kwargs,
        )
        # No sampler for val!
        if dist.get_rank() == 0:
            val_loader = DataLoader(
                val_dataset,
                batch_size=val_loader_batch_size,
                shuffle=False,
                num_workers=self.args.num_workers,
                collate_fn=collate_fn,
                pin_memory=True,
                sampler=None,
                drop_last=False,
                **worker_kwargs,
            )
        else:
            val_loader = None
        return train_loader, val_loader, train_sampler

    def _install_nan_probe(self, model):
        """Register forward hooks that pinpoint the first module emitting NaN/Inf."""
        import torch as _torch

        state = {"reported": False}

        def _any_nonfinite(obj):
            if _torch.is_tensor(obj):
                if obj.is_floating_point() and obj.numel() > 0:
                    return not _torch.isfinite(obj).all().item()
                return False
            if isinstance(obj, (list, tuple)):
                return any(_any_nonfinite(o) for o in obj)
            if isinstance(obj, dict):
                return any(_any_nonfinite(o) for o in obj.values())
            return False

        def _make_hook(name, module_cls):
            def hook(_mod, inputs, output):
                if state["reported"]:
                    return
                if _any_nonfinite(output) and not _any_nonfinite(inputs):
                    state["reported"] = True
                    print(
                        f"[NAN_PROBE] First non-finite OUTPUT (finite inputs) at "
                        f"module='{name}' type={module_cls}",
                        flush=True,
                    )
            return hook

        n = 0
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # leaf modules only
                module.register_forward_hook(_make_hook(name, type(module).__name__))
                n += 1
        print(f"[NAN_PROBE] installed on {n} leaf modules", flush=True)

    def get_model(self):
        """Initialize the model."""
        # Initialize model with arguments
        model_kwargs = dict(
            backbone=self.args.backbone,
            num_vis_instr_attn_layers=self.args.num_vis_instr_attn_layers,
            embedding_dim=self.args.embedding_dim,
            num_attn_heads=self.args.num_attn_heads,
            nhist=self.args.num_history,
            nhand=2 if self.args.bimanual else 1,
            num_shared_attn_layers=self.args.num_shared_attn_layers,
            relative=self.args.relative_action,
            rotation_format=self.args.rotation_format,
            denoise_timesteps=self.args.denoise_timesteps,
            denoise_model=self.args.denoise_model,
        )
        # Inject optional kwargs based on model ctor support rather than brittle model_type string checks.
        model_init_params = inspect.signature(self.model_cls.__init__).parameters
        optional_kwargs = {
            "scene_trajectory_denoiser_config": getattr(self.args, "scene_trajectory_denoiser_config", None),
            "scene_trajectory_denoiser_checkpoint": getattr(self.args, "scene_trajectory_denoiser_checkpoint", None),
            "proprio_nhand": getattr(self.args, "proprio_nhand", None),
            "joint_action_dim": getattr(self.args, "joint_action_dim", None),
            "joint_num_layers": getattr(self.args, "joint_num_layers", None),
        }
        for key, value in optional_kwargs.items():
            if key in model_init_params:
                model_kwargs[key] = value
        _model = self.model_cls(**model_kwargs)

        if os.environ.get("RW2_NAN_PROBE", "0") == "1":
            self._install_nan_probe(_model)

        # Print basic modules' parameters
        if dist.get_rank() == 0:
            count_parameters(_model)

        # Useful for some models to ensure parameters are contiguous
        for name, param in _model.named_parameters():
            if param.requires_grad and param.ndim > 1 and not param.is_contiguous():
                print(f"Fixing layout for: {name}")
                param.data = param.contiguous()

        return _model

    def get_optimizer(self, model):
        """Initialize optimizer."""
        optimizer_grouped_parameters = [
            {"params": [], "weight_decay": 0.0, "lr": self.args.lr},
            {"params": [], "weight_decay": self.args.wd, "lr": self.args.lr}
        ]

        # Collect names of all norm parameters
        norm_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.LayerNorm,
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LocalResponseNorm,
            #torch.nn.RMSNorm
        )
        norm_param_names = set()
        for module_name, module in model.named_modules():
            if isinstance(module, norm_types):
                for param_name, _ in module.named_parameters(recurse=False):
                    norm_param_names.add(f"{module_name}.{param_name}")

        # Now split parameters based on name
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = (
                name in norm_param_names
                or name.endswith(".bias")
                or ".lora_" in name
            )
            if is_no_decay:
                optimizer_grouped_parameters[0]["params"].append(param)
            else:
                optimizer_grouped_parameters[1]["params"].append(param)
        optimizer = optim.AdamW(
            optimizer_grouped_parameters,
            betas=(0.9, 0.95)
        )
        return optimizer

    def main(self):
        """Run main training/testing pipeline."""
        # Get loaders
        train_loader, val_loader, train_sampler = self.get_loaders()

        # Get model
        model = self.get_model()
        self.tokenizer = fetch_tokenizers(self.args.backbone)
        if not self.args.checkpoint or not os.path.exists(self.args.checkpoint):
            # For scratch training, compute normalization from the current dataset.
            normalizer = self.get_workspace_normalizer()  # calculate workspace normalizer from loaded dataset
            model.workspace_normalizer.copy_(normalizer)
            dist.barrier(device_ids=[torch.cuda.current_device()])

        # Get optimizer
        optimizer = self.get_optimizer(model)
        lr_scheduler = fetch_scheduler(
            self.args.lr_scheduler, optimizer, self.args.train_iters
        )
        from torch.cuda.amp import GradScaler
        scaler = GradScaler()

        # Move model to devices
        if torch.cuda.is_available():
            model = model.cuda()
        # make sure to compile before DDP!
        if self.args.use_compile:
            model.compute_loss = torch.compile(model.compute_loss)
        model = DistributedDataParallel(
            model,
            device_ids=[self.args.local_rank],
            broadcast_buffers=False,
            gradient_as_bucket_view=(
                os.environ.get("DDP_GRADIENT_AS_BUCKET_VIEW", "1") != "0"
            ),
            find_unused_parameters=getattr(self.args, "find_unused_parameters", True),
        )

        # Initialize EMA copy only when enabled to avoid duplicating model memory.
        ema_model = deepcopy(model) if self.args.use_ema else None
        self.ema = EMA()

        # Check for a checkpoint
        start_iter, best_loss, scheduler_loaded = 0, None, False
        if self.args.checkpoint:
            start_iter, best_loss, scheduler_loaded = self.load_checkpoint(
                model, ema_model, optimizer, lr_scheduler, scaler
            )
        print(model.module.workspace_normalizer)

        # Step the lr scheduler to the current step
        if not scheduler_loaded:
            for _ in range(start_iter):
                lr_scheduler.step()

        # Step the sampler to the currect "epoch"
        samples_per_epoch = len(train_loader)
        epoch = start_iter // samples_per_epoch + 1
        train_sampler.set_epoch(epoch)  # ensures new batches are sampled

        # Training loop
        model.train()
        iter_loader = iter(train_loader)
        for step_id in trange(start_iter, self.args.train_iters):
            try:
                sample = next(iter_loader)
            except StopIteration:
                epoch += 1
                train_sampler.set_epoch(epoch)
                iter_loader = iter(train_loader)
                sample = next(iter_loader)

            self.train_one_step(model, optimizer, scaler, lr_scheduler, sample)
            if self.args.use_ema:
                self.ema.step(model, ema_model, self.args.use_ema, step_id)

            if (step_id + 1) % self.args.val_freq == 0 and dist.get_rank() == 0:
                print("Train evaluation.......")
                model.eval()
                self.evaluate_nsteps(
                    ema_model if self.args.use_ema else model,
                    train_loader, step_id,
                    val_iters=10,
                    split='train'
                )
                if (step_id + 1) % self.val_eval_save_freq == 0:  # frequently evaluate on val and save ckpt
                    print("Test evaluation.......")
                    new_loss = self.evaluate_nsteps(
                        ema_model.module if self.args.use_ema else model.module,
                        val_loader, step_id,
                        val_iters=500
                    )
                    # save model
                    best_loss = self.save_checkpoint(
                        model, ema_model, optimizer, lr_scheduler, scaler, step_id,
                        new_loss, best_loss
                    )
                model.train()
            dist.barrier(device_ids=[torch.cuda.current_device()])

        return ema_model if self.args.use_ema else model

    @torch.no_grad()
    def prepare_batch(self, sample, augment=False):
        pass  # implement in children

    def _run_model_forward(
        self,
        model,
        action,
        action_mask,
        rgbs,
        rgb2d,
        pcds,
        instr,
        prop,
        training,
        instr_mask=None,
        **model_kwargs,
    ):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(
                action, action_mask, rgbs, rgb2d, pcds, instr, prop,
                run_inference=not training,
                instr_mask=instr_mask,
                **model_kwargs,
            )

    def _model_forward(self, model, sample, training=True, **model_kwargs):
        action, action_mask, rgbs, rgb2d, pcds, instr, prop = self.prepare_batch(
            sample, augment=training
        )
        instr_mask = None
        if "instr_input_ids" in sample and "instr_attention_mask" in sample:
            instr = sample["instr_input_ids"].cuda(non_blocking=True)
            instr_mask = sample["instr_attention_mask"].cuda(non_blocking=True)
        else:
            tok_out = self.tokenizer(instr)
            if isinstance(tok_out, torch.Tensor):
                instr = tok_out.cuda(non_blocking=True)
            else:
                instr = tok_out.input_ids.cuda(non_blocking=True)
                instr_mask = tok_out.attention_mask.cuda(non_blocking=True)
        return self._run_model_forward(
            model,
            action,
            action_mask,
            rgbs,
            rgb2d,
            pcds,
            instr,
            prop,
            training,
            instr_mask=instr_mask,
            **model_kwargs,
        )  # loss if training, else action

    def train_one_step(self, model, optimizer, scaler, lr_scheduler, sample):
        """Run a single training step."""
        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        loss = self._model_forward(model, sample)

        # Backward pass
        scaler.scale(loss).backward()

        # Clip gradients
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)

        # Update
        scaler.step(optimizer)
        scaler.update()

        # Step the lr scheduler
        lr_scheduler.step()

    @torch.inference_mode()
    def evaluate_nsteps(self, model, loader, step_id, val_iters, split='val', epoch=None):
        """Run a given number of evaluation steps."""
        values = {}
        device = next(model.parameters()).device
        model.eval()

        for i, sample in tqdm(enumerate(loader)):
            if i == val_iters:
                break

            pred_action = self._model_forward(model, sample, training=False)
            gt_action = sample["action"].cuda(non_blocking=True)
            losses = compute_metrics(pred_action, gt_action, nhand=2 if self.args.bimanual else 1)

            # Gather global statistics
            for n, l in losses.items():
                key = f"{split}-losses/mean/{n}"
                if key not in values:
                    values[key] = torch.Tensor([]).to(device)
                values[key] = torch.cat([values[key], l.unsqueeze(0)])

        # Log all statistics
        values = {k: v.mean().item() for k, v in values.items()}
        if dist.get_rank() == 0:
            if step_id > -1:
                for key, val in values.items():
                    self.writer.add_scalar(key, val, step_id)
                if epoch is not None:
                    values["epoch"] = epoch
                wandb.log(values, step=step_id)

            # Also log to terminal
            print(f"Step {step_id}:")
            for key, value in values.items():
                print(f"{key}: {value:.03f}")

        return values[f'{split}-losses/mean/traj_pos_acc_001']

    def load_checkpoint(self, model, ema_model, optimizer, lr_scheduler=None, scaler=None):
        """Load from checkpoint."""
        print("=> trying checkpoint '{}'".format(self.args.checkpoint))
        if not os.path.exists(self.args.checkpoint):
            if getattr(self.args, "require_checkpoint", False):
                raise FileNotFoundError(
                    "Required resume checkpoint was not found: "
                    f"{self.args.checkpoint}"
                )
            print("Warning: checkpoint was not found, starting from scratch")
            print("The main process will compute workspace bounds")
            return 0, None, False

        model_dict = torch.load(
            self.args.checkpoint,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        load_model_state_dict(
            model,
            model_dict["weight"],
            context=f"action-training resume ({self.args.checkpoint})",
        )
        # EMA weights
        if model_dict.get("ema_weight") is not None:
            if ema_model is not None:
                load_model_state_dict(
                    ema_model,
                    model_dict["ema_weight"],
                    context=f"action-training EMA resume ({self.args.checkpoint})",
                )
        start_iter = model_dict.get("iter", 0)
        best_loss = model_dict.get("best_loss", None)
        if 'optimizer' in model_dict:
            optimizer.load_state_dict(model_dict["optimizer"])
        scheduler_loaded = False
        if (
            lr_scheduler is not None
            and model_dict.get("lr_scheduler") is not None
        ):
            lr_scheduler.load_state_dict(model_dict["lr_scheduler"])
            scheduler_loaded = True
        if (
            scaler is not None
            and model_dict.get("scaler") is not None
        ):
            scaler.load_state_dict(model_dict["scaler"])

        print("=> loaded successfully '{}' (step {})".format(
            self.args.checkpoint, model_dict.get("iter", 0)
        ))
        del model_dict
        torch.cuda.empty_cache()
        return start_iter, best_loss, scheduler_loaded

    def save_checkpoint(self, model, ema_model, optimizer, lr_scheduler, scaler,
                        step_id, new_loss, best_loss):
        """Save checkpoint if requested."""
        model_state = model.state_dict()
        ema_state = ema_model.state_dict() if self.args.use_ema else None
        current_iter = step_id + 1
        if best_loss is None or new_loss <= best_loss:
            best_loss = new_loss

        ckpt_name = f"{current_iter}.pth"
        torch.save({
            "weight": model_state,
            "ema_weight": ema_state,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "iter": current_iter,
            "best_loss": best_loss
        }, self.args.log_dir / ckpt_name)

        return best_loss


def base_collate_fn(batch):
    """Custom collate_fn, measured to be faster than default."""
    _dict = {}

    # Values for these come as lists
    list_keys = ["task", "instr"]
    for key in list_keys:
        if key not in batch[0].keys():
            continue
        _dict[key] = []
        for item in batch:
            _dict[key].extend(item[key])

    # Treat rest as tensors
    _dict.update({
        k_: (
            torch.cat([item[k_] for item in batch])
            if batch[0][k_] is not None else None
        )
        for k_ in batch[0].keys() if k_ not in list_keys
    })

    return _dict
