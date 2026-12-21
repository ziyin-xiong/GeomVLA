import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from .base import BaseTrainTester
from .joint import JointTrainerMixin


class RoboTwinTrainTester(BaseTrainTester):
    # Fixed ranges used for the current RoboTwin2.0 action-denoiser checkpoints.
    # Keep these fixed for compatibility with the released checkpoints.
    XYZ_MIN = torch.tensor([-0.28, -0.26, -0.20], dtype=torch.float32)
    XYZ_MAX = torch.tensor([ 0.28,  0.26,  0.20], dtype=torch.float32)
    # Openness: binary absolute target from zarr, where 0=closed and 1=open.
    OPENNESS_MIN = torch.tensor(0.0, dtype=torch.float32)
    OPENNESS_MAX = torch.tensor(1.0, dtype=torch.float32)
    OPENNESS_LABEL_THRESH = 0.5
    CLOSED_PROB_EXEC_THRESH = 0.5

    def _is_rank0(self):
        return (
            not dist.is_available()
            or not dist.is_initialized()
            or dist.get_rank() == 0
        )

    @torch.no_grad()
    def _compute_action_stats(self):
        if hasattr(self, "_robotwin_action_stats"):
            return self._robotwin_action_stats

        self._robotwin_action_stats = {
            "xyz_min": self.XYZ_MIN.clone(),
            "xyz_max": self.XYZ_MAX.clone(),
            "openness_min": self.OPENNESS_MIN.clone(),
            "openness_max": self.OPENNESS_MAX.clone(),
        }
        if self._is_rank0():
            msg = (
                "RoboTwin2 fixed rel_action normalization: "
                f"xyz_min={self.XYZ_MIN.tolist()}, xyz_max={self.XYZ_MAX.tolist()}, "
                f"openness=[{float(self.OPENNESS_MIN):.8f}, "
                f"{float(self.OPENNESS_MAX):.8f}]"
            )
            msg += ", quaternion=relative quat_wxyz (identity-centered rot6d internally)"
            print(msg)
        return self._robotwin_action_stats

    def get_model(self):
        if (
            not self.args.bimanual
            or not self.args.relative_action
            or self.args.rotation_format != "quat_wxyz"
        ):
            raise ValueError(
                "RoboTwin2 training expects robotwin2_to_zarr.py rel_action "
                "labels for two arms: anchor-relative xyz, quat_wxyz, and "
                "binary 0/1 openness."
            )
        model = super().get_model()
        self._configure_robotwin_model(model)
        return model

    def _configure_robotwin_model(self, model):
        if model is None:
            return
        module = model.module if hasattr(model, "module") else model
        module._continuous_openness = False
        module._signed_binary_openness_output = False
        module._binary_openness_target_mode = "closed_from_open"
        module._binary_openness_target_threshold = self.OPENNESS_LABEL_THRESH
        module._binary_openness_inference_threshold = self.CLOSED_PROB_EXEC_THRESH
        module._relative_position_mode = "anchor"
        module._relative_rotation = True
        stats = self._compute_action_stats()
        if hasattr(module, "openness_normalizer"):
            module.openness_normalizer.copy_(
                torch.stack([stats["openness_min"], stats["openness_max"]]).to(
                    device=module.openness_normalizer.device,
                    dtype=module.openness_normalizer.dtype,
                )
            )

    def _copy_openness_normalizer(self, model):
        self._configure_robotwin_model(model)

    def load_checkpoint(self, model, ema_model, optimizer, lr_scheduler=None, scaler=None):
        result = super().load_checkpoint(
            model, ema_model, optimizer, lr_scheduler, scaler
        )
        self._copy_openness_normalizer(model)
        self._copy_openness_normalizer(ema_model)
        return result

    @torch.no_grad()
    def get_workspace_normalizer(self):
        stats = self._compute_action_stats()
        min_ = stats["xyz_min"].clone()
        max_ = stats["xyz_max"].clone()
        buffer = float(self.args.workspace_normalizer_buffer)
        min_ = min_ - buffer
        max_ = max_ + buffer
        self._xyz_min = min_.clone()
        self._xyz_max = max_.clone()
        return nn.Parameter(torch.stack([min_, max_]), requires_grad=False)

    @torch.no_grad()
    def _clamp_action_xyz(self, action):
        stats = self._compute_action_stats()
        # Clamp at 2× norm range so out-of-range values hit ≤ ±2 in normalized space.
        xyz_min = (2 * stats["xyz_min"]).to(action.device, action.dtype)
        xyz_max = (2 * stats["xyz_max"]).to(action.device, action.dtype)

        out = action.clone()
        xyz = out[..., :3]
        clamped_xyz = torch.minimum(torch.maximum(xyz, xyz_min), xyz_max)
        self._last_xyz_clamp_rate = (
            (clamped_xyz != xyz).any(dim=-1).float().mean().detach()
        )
        out[..., :3] = clamped_xyz
        return out

    @staticmethod
    def _quat_l1(pred_quat, gt_quat):
        quat_l1 = (pred_quat - gt_quat).abs().sum(-1)
        quat_l1_alt = (pred_quat + gt_quat).abs().sum(-1)
        return torch.minimum(quat_l1, quat_l1_alt)

    def _compute_robotwin_metrics(self, pred, gt):
        pos_l2 = ((pred[..., :3] - gt[..., :3]) ** 2).sum(-1).sqrt()
        pred_quat = F.normalize(pred[..., 3:7], dim=-1, eps=1e-6)
        gt_quat = F.normalize(gt[..., 3:7], dim=-1, eps=1e-6)
        quat_l1 = self._quat_l1(pred_quat, gt_quat)
        gt_closed = gt[..., -1] < self.OPENNESS_LABEL_THRESH
        pred_closed = pred[..., -1] >= 0.5
        return {
            "traj_pos_l2": pos_l2.mean(),
            # 0.005 m (5 mm) tracks endpoint precision for anchor-relative TCP targets.
            "traj_pos_acc_0005": (pos_l2 < 0.005).float().mean(),
            "traj_rot_l1": quat_l1.mean(),
            "traj_rot_acc_0025": (quat_l1 < 0.025).float().mean(),
            "traj_gripper": (pred_closed == gt_closed).float().mean(),
        }

    @torch.no_grad()
    def prepare_batch(self, sample, augment=False):
        sample["action"] = self.preprocessor.process_actions(sample["action"])
        if self.args.relative_action:
            sample["action"] = self._clamp_action_xyz(sample["action"])
        proprio = self.preprocessor.process_proprio(sample["proprioception"])

        rgb_front = sample["rgb_head"]
        rgb_left = sample["rgb_left"]
        rgb_right = sample["rgb_right"]
        depth_front = sample["depth_head"]
        depth_left = sample["depth_left"]
        depth_right = sample["depth_right"]
        extrinsics = sample["extrinsics"]
        if extrinsics.size(1) != 3:
            raise ValueError(
                "RoboTwin2 expects extrinsics ordered as head/left/right, got "
                f"{tuple(extrinsics.shape)}."
            )
        extrinsics_front = extrinsics[:, 0]
        extrinsics_left = extrinsics[:, 1]
        extrinsics_right = extrinsics[:, 2]

        rgbs, pcds = self.preprocessor.process_obs(
            rgb_front,
            rgb_left,
            rgb_right,
            depth_front,
            depth_left,
            depth_right,
            extrinsics_front,
            extrinsics_left,
            extrinsics_right,
            augment=augment
        )
        return (
            sample["action"],
            torch.zeros(sample["action"].shape[:-1], dtype=bool, device='cuda'),
            rgbs,
            None,
            pcds,
            sample["instr"],
            proprio
        )

    @torch.inference_mode()
    def evaluate_nsteps(self, model, loader, step_id, val_iters, split='val', epoch=None):
        values = {}
        device = next(model.parameters()).device
        model.eval()

        for i, sample in tqdm(enumerate(loader)):
            if i == val_iters:
                break

            pred_action = self._model_forward(model, sample, training=False)
            gt_action = sample["action"].to(device, non_blocking=True)
            losses = self._compute_robotwin_metrics(pred_action, gt_action)
            clamp_rate = getattr(self, "_last_xyz_clamp_rate", None)
            if clamp_rate is not None:
                losses["traj_xyz_clamp_rate"] = clamp_rate.to(device)
            for n, l in losses.items():
                key = f"{split}-losses/mean/{n}"
                if key not in values:
                    values[key] = torch.Tensor([]).to(device)
                values[key] = torch.cat([values[key], l.unsqueeze(0)])

        values = {k: v.mean().item() for k, v in values.items()}
        if self._is_rank0():
            if step_id > -1:
                for key, val in values.items():
                    self.writer.add_scalar(key, val, step_id)
                if epoch is not None:
                    values["epoch"] = epoch
                import wandb
                wandb.log(values, step=step_id)

            print(f"Step {step_id}:")
            for key, value in values.items():
                print(f"{key}: {value:.03f}")

        return values[f'{split}-losses/mean/traj_pos_acc_0005']


class RoboTwinJointTrainer(JointTrainerMixin, RoboTwinTrainTester):
    """RoboTwin2 trainer for ``geomvla_joint_denoiser`` (dataset ``RoboTwin2Joint``)."""

    # 6 arm joints per arm, shared by both arms, radians.
    JOINT_NORM_HI = torch.tensor([0.751, 1.761, 1.563, 1.346, 1.034, 1.555])
