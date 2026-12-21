from pathlib import Path

import torch
import torch.distributed as dist
from tqdm import tqdm
import wandb


class JointTrainerMixin:
    """Train ``geomvla_joint_denoiser`` on top of a benchmark trainer.

    The benchmark trainer prepares observations and end-effector targets; this
    mixin adds the joint targets and joint proprioception, sets the joint
    normalizer, and replaces validation with joint-space metrics.
    """

    # Symmetric per-joint range [-hi, hi] of the arm-joint deltas: the 99.9th
    # percentile of |delta| on the training split times a 1.15 margin.
    JOINT_NORM_HI = None

    def get_joint_normalizer_hi(self):
        return self.JOINT_NORM_HI

    def get_model(self):
        model = super().get_model()
        if not hasattr(model, "joint_normalizer"):
            raise ValueError(
                f"{self.args.dataset} requires --model_type geomvla_joint_denoiser."
            )
        if self.args.checkpoint and Path(self.args.checkpoint).is_file():
            # The trained normalization is part of the checkpoint.
            return model
        if dist.is_initialized() and dist.get_rank() != 0:
            # DDP broadcasts the initial model state from rank zero.
            return model
        hi = self.get_joint_normalizer_hi().to(model.joint_normalizer.dtype)
        if hi.shape != model.joint_normalizer.shape[1:]:
            raise ValueError(
                f"{self.args.dataset} has {hi.numel()} arm joints; set "
                f"--joint_action_dim {hi.numel()}."
            )
        if not torch.isfinite(hi).all() or not (hi > 0).all():
            raise ValueError("Joint normalization ranges must be finite and positive.")
        with torch.no_grad():
            model.joint_normalizer.copy_(torch.stack([-hi, hi]))
        return model

    def _model_forward(self, model, sample, training=True):
        sample["joint_action"] = self.preprocessor.process_joint_action(
            sample["joint_action"]
        )
        return super()._model_forward(
            model,
            sample,
            training=training,
            gt_joint_trajectory=sample["joint_action"],
            joint_proprio=self.preprocessor.process_joint_proprio(sample["joint_proprio"]),
        )

    @torch.inference_mode()
    def evaluate_nsteps(self, model, loader, step_id, val_iters, split='val', epoch=None):
        """Arm-joint L1 (radians) and gripper accuracy on predicted joint chunks."""
        model.eval()
        arm_l1, grip_acc, count = 0.0, 0.0, 0
        for i, sample in enumerate(tqdm(loader)):
            if i == val_iters:
                break
            pred = self._model_forward(model, sample, training=False).float()
            gt = sample["joint_action"]
            n_arm = pred.shape[-1] - 1
            arm_l1 += (pred[..., :n_arm] - gt[..., :n_arm]).abs().mean().item()
            pred_open = (pred[..., -1] >= 0.5).float()
            grip_acc += (pred_open == gt[..., -1]).float().mean().item()
            count += 1
        values = {
            f"{split}-joint/arm_l1": arm_l1 / max(count, 1),
            f"{split}-joint/gripper_acc": grip_acc / max(count, 1),
        }
        if dist.get_rank() == 0:
            if step_id > -1:
                for key, val in values.items():
                    self.writer.add_scalar(key, val, step_id)
                if epoch is not None:
                    values["epoch"] = epoch
                wandb.log(values, step=step_id)
            print(f"Step {step_id}:")
            for key, value in values.items():
                print(f"{key}: {value:.04f}")
        return values[f"{split}-joint/arm_l1"]
