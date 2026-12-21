from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from modeling.encoder.text import fetch_tokenizers
from modeling.policy import fetch_model_class
from utils.checkpoint import load_policy_checkpoint

from .depth2cloud import RoboTwinDepth2Cloud


ROBOTWIN_TCP_TO_EE_OFFSET_M = 0.12
REPO_ROOT = Path(__file__).resolve().parents[2]


def _normalise_quaternion(quat):
    quat = np.asarray(quat, dtype=np.float32)
    denom = np.linalg.norm(quat, axis=-1, keepdims=True)
    return quat / np.clip(denom, 1e-8, None)


def _normalise_quaternion_positive_w(quat):
    quat = _normalise_quaternion(quat)
    sign = np.where(quat[..., :1] < 0.0, -1.0, 1.0).astype(np.float32)
    return quat * sign


def _multiply_quaternion_wxyz(quat_a, quat_b):
    w1, x1, y1, z1 = np.moveaxis(np.asarray(quat_a, dtype=np.float32), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(quat_b, dtype=np.float32), -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    ).astype(np.float32)


def _quaternion_wxyz_to_matrix_np(quat):
    quat = _normalise_quaternion(quat)
    w, x, y, z = np.moveaxis(quat, -1, 0)
    mat = np.empty(quat.shape[:-1] + (3, 3), dtype=np.float32)
    mat[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    mat[..., 0, 1] = 2.0 * (x * y - z * w)
    mat[..., 0, 2] = 2.0 * (x * z + y * w)
    mat[..., 1, 0] = 2.0 * (x * y + z * w)
    mat[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    mat[..., 1, 2] = 2.0 * (y * z - x * w)
    mat[..., 2, 0] = 2.0 * (x * z - y * w)
    mat[..., 2, 1] = 2.0 * (y * z + x * w)
    mat[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return mat


class RoboTwinEvalPreprocessor:
    def __init__(self, num_history=1, custom_imsize=224, depth2cloud=None):
        self.num_history = num_history
        self.custom_imsize = custom_imsize
        self.depth2cloud = depth2cloud

    def process_proprio(self, proprio):
        proprio = proprio.cuda(non_blocking=True)
        nhist = proprio.size(1)
        if nhist < self.num_history:
            raise ValueError(
                f"not enough proprio timesteps: got {nhist}, need {self.num_history}"
            )
        return proprio[:, -self.num_history:]

    def process_obs(self, rgbs, depth, extrinsics, intrinsics):
        pcds = self.depth2cloud(
            depth.cuda(non_blocking=True).float(),
            extrinsics.cuda(non_blocking=True).float(),
            intrinsics.cuda(non_blocking=True).float(),
        )
        rgbs = rgbs.cuda(non_blocking=True).float() / 255.0
        if self.custom_imsize is not None and self.custom_imsize != rgbs.size(-1):
            batch_size, num_cameras, _, _, _ = rgbs.shape
            rgbs = F.interpolate(
                rgbs.flatten(0, 1),
                (self.custom_imsize, self.custom_imsize),
                mode="bilinear",
                antialias=True,
            ).reshape(batch_size, num_cameras, -1, self.custom_imsize, self.custom_imsize)
            pcds = F.interpolate(
                pcds.flatten(0, 1),
                (self.custom_imsize, self.custom_imsize),
                mode="bilinear",
                antialias=True,
            ).reshape(batch_size, num_cameras, -1, self.custom_imsize, self.custom_imsize)
        return rgbs, pcds.float()


class Model:
    """RoboTwin2 online-eval wrapper for the GeomVLA action policy.

    The action denoiser predicts one open-loop chunk per arm: anchor-relative
    TCP xyz, anchor-relative quat_wxyz (q_target = q_pred * q_anchor) and
    p_close, converted into RoboTwin's bimanual ``ee`` commands. The joint-angle
    denoiser predicts 6 arm-joint deltas relative to the current joints and
    p_open per arm, converted into ``qpos`` commands.
    """

    CAMERA_NAMES = ("head_camera", "left_camera", "right_camera")

    def __init__(self, args):
        self.args = args
        self.is_joint = args.model_type == "geomvla_joint_denoiser"
        self.action_type = "qpos" if self.is_joint else "ee"
        self.tokenizer = fetch_tokenizers(self.args.backbone)
        self.policy = self.get_policy()
        self.preprocessor = RoboTwinEvalPreprocessor(
            num_history=self.args.num_history,
            custom_imsize=self.args.custom_img_size,
            depth2cloud=RoboTwinDepth2Cloud(),
        )
        self.reset()

    def get_policy(self):
        model_class = fetch_model_class(self.args.model_type)
        joint_kwargs = {}
        if self.is_joint:
            joint_kwargs = dict(
                joint_action_dim=6,
                joint_num_layers=self.args.joint_num_layers,
            )
        policy = model_class(
            backbone=self.args.backbone,
            num_vis_instr_attn_layers=self.args.num_vis_instr_attn_layers,
            embedding_dim=self.args.embedding_dim,
            num_attn_heads=self.args.num_attn_heads,
            nhist=self.args.num_history,
            nhand=2,
            num_shared_attn_layers=self.args.num_shared_attn_layers,
            relative=self.args.relative_action,
            rotation_format=self.args.rotation_format,
            denoise_timesteps=self.args.denoise_timesteps,
            denoise_model=self.args.denoise_model,
            scene_trajectory_denoiser_config=self.args.scene_trajectory_denoiser_config,
            **joint_kwargs,
        )
        policy._continuous_openness = False
        policy._signed_binary_openness_output = False
        policy._binary_openness_target_mode = "closed_from_open"
        policy._binary_openness_target_threshold = 0.5
        policy._binary_openness_inference_threshold = 0.5
        policy._relative_position_mode = "anchor"
        return policy

    def reset(self):
        self.policy.eval()
        self.policy = self.policy.to(self.args.device)
        self.reset_obs()

    def reset_obs(self):
        self._latest_obs = None
        self._proprio_history = []
        self._joint_proprio_history = []
        self._cached_intrinsics = None
        self._cached_head_extrinsics = None

    def load_pretrained_weights(self):
        print(f"Loading weights from {self.args.checkpoint}")
        load_policy_checkpoint(
            self.policy,
            self.args.checkpoint,
            benchmark="robotwin2",
        )

    def update_obs(self, observation):
        self._latest_obs = observation

    def _require_latest_obs(self):
        if self._latest_obs is None:
            raise ValueError("No RoboTwin observation cached. Call update_obs() first.")
        return self._latest_obs

    def _get_camera_dict(self, observation):
        obs = observation.get("observation", {})
        missing = [name for name in self.CAMERA_NAMES if name not in obs]
        if missing:
            raise KeyError(
                "Missing RoboTwin cameras for online eval: "
                f"{missing}. Expected {list(self.CAMERA_NAMES)}."
            )
        return obs

    def _get_intrinsics(self, camera_obs):
        if self._cached_intrinsics is None:
            self._cached_intrinsics = np.stack(
                [
                    np.asarray(camera_obs[name]["intrinsic_cv"], dtype=np.float32)
                    for name in self.CAMERA_NAMES
                ],
                axis=0,
            )
        return self._cached_intrinsics

    @staticmethod
    def _extrinsic_to_4x4(extrinsic, camera_name):
        extrinsic = np.asarray(extrinsic, dtype=np.float32)
        if extrinsic.shape == (4, 4):
            return extrinsic
        if extrinsic.shape == (3, 4):
            out = np.eye(4, dtype=np.float32)
            out[:3, :4] = extrinsic
            return out
        raise ValueError(
            f"RoboTwin camera `{camera_name}` extrinsic_cv must have shape "
            f"(3, 4) or (4, 4), got {extrinsic.shape}."
        )

    def _get_extrinsics(self, camera_obs):
        if self._cached_head_extrinsics is None:
            self._cached_head_extrinsics = self._extrinsic_to_4x4(
                camera_obs["head_camera"]["extrinsic_cv"], "head_camera"
            )
        return np.stack(
            [
                self._cached_head_extrinsics,
                self._extrinsic_to_4x4(
                    camera_obs["left_camera"]["extrinsic_cv"], "left_camera"
                ),
                self._extrinsic_to_4x4(
                    camera_obs["right_camera"]["extrinsic_cv"], "right_camera"
                ),
            ],
            axis=0,
        )

    def _extract_current_pose(self, observation):
        endpose = observation.get("endpose", {})
        required = ("left_tcp_pose", "right_tcp_pose", "left_gripper", "right_gripper")
        missing = [key for key in required if key not in endpose]
        if missing:
            raise KeyError(
                "Missing RoboTwin TCP/endpose entries for online eval: "
                f"{missing}. Enable data_type.endpose in the task config."
            )

        left_pose = np.asarray(endpose["left_tcp_pose"], dtype=np.float32)
        right_pose = np.asarray(endpose["right_tcp_pose"], dtype=np.float32)
        left_pose = np.concatenate(
            [left_pose[:3], _normalise_quaternion_positive_w(left_pose[3:7])],
            axis=0,
        )
        right_pose = np.concatenate(
            [right_pose[:3], _normalise_quaternion_positive_w(right_pose[3:7])],
            axis=0,
        )
        left_grip = 1.0 if float(endpose["left_gripper"]) >= 0.5 else 0.0
        right_grip = 1.0 if float(endpose["right_gripper"]) >= 0.5 else 0.0
        return np.stack(
            [
                np.concatenate([left_pose, [left_grip]], axis=0),
                np.concatenate([right_pose, [right_grip]], axis=0),
            ],
            axis=0,
        ).astype(np.float32)

    def _push_history(self, history, current):
        history.append(current)
        if len(history) > self.args.num_history:
            history.pop(0)
        pad_count = self.args.num_history - len(history)
        return torch.from_numpy(np.stack([history[0]] * pad_count + history, axis=0)[None])

    def _extract_proprio(self, observation):
        return self._push_history(
            self._proprio_history, self._extract_current_pose(observation)
        )

    @staticmethod
    def _extract_joint_state(observation):
        """(2, 7) per arm: 6 arm joints and the binary gripper (1 = open)."""
        vector = observation.get("joint_action", {}).get("vector")
        if vector is None:
            raise KeyError(
                "Missing RoboTwin joint_action.vector. Enable data_type.qpos in the task config."
            )
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != 14:
            raise ValueError(f"Expected a 14-dim RoboTwin qpos vector, got {vector.shape[0]}.")
        state = vector.reshape(2, 7).copy()
        state[:, 6] = (state[:, 6] >= 0.5).astype(np.float32)
        return state

    @torch.no_grad()
    def preprocess(self, observation):
        camera_obs = self._get_camera_dict(observation)
        intrinsics = self._get_intrinsics(camera_obs)
        extrinsics = self._get_extrinsics(camera_obs)
        proprio = self._extract_proprio(observation)

        rgb_arrays = []
        depth_arrays = []
        for name in self.CAMERA_NAMES:
            rgb = np.asarray(camera_obs[name]["rgb"], dtype=np.uint8).transpose(2, 0, 1)
            rgb = np.ascontiguousarray(rgb[[2, 1, 0]])
            depth = np.asarray(camera_obs[name]["depth"], dtype=np.float32) / 1000.0
            if rgb.shape[-2:] != depth.shape[-2:]:
                raise ValueError(
                    f"Online RoboTwin camera `{name}` has mismatched RGB/depth "
                    f"shapes: rgb={rgb.shape[-2:]}, depth={depth.shape[-2:]}."
                )
            rgb_arrays.append(rgb)
            depth_arrays.append(depth)

        image_shapes = {rgb.shape[-2:] for rgb in rgb_arrays}
        if len(image_shapes) != 1:
            raise ValueError(
                "Online RoboTwin evaluation expects head/left/right cameras at "
                f"the same resolution, got {sorted(image_shapes)}."
            )

        rgbs, pcds = self.preprocessor.process_obs(
            torch.from_numpy(np.stack(rgb_arrays, axis=0)[None]),
            torch.from_numpy(np.stack(depth_arrays, axis=0)[None]),
            torch.from_numpy(extrinsics[None]),
            torch.from_numpy(intrinsics[None]),
        )
        proprio = self.preprocessor.process_proprio(proprio)
        out = {"rgb": rgbs, "pcd": pcds, "proprio": proprio}
        if self.is_joint:
            joint_state = self._extract_joint_state(observation)
            out["joint_anchor"] = joint_state[:, :6]
            out["joint_proprio"] = self.preprocessor.process_proprio(
                self._push_history(self._joint_proprio_history, joint_state)
            )
        return out

    def _tokenize_instruction(self, instruction):
        instr_mask = None
        instructions = [instruction]
        tok_out = self.tokenizer(instructions)
        if isinstance(tok_out, torch.Tensor):
            instr = tok_out.to(self.args.device, non_blocking=True)
        else:
            instr = tok_out.input_ids.to(self.args.device, non_blocking=True)
            instr_mask = tok_out.attention_mask.to(self.args.device, non_blocking=True)
        return instr, instr_mask

    @staticmethod
    def _relative_to_absolute(actions, anchor):
        out = actions.copy()
        out[:, :, :3] = anchor[None, :, :3] + actions[:, :, :3]
        out[:, :, 3:7] = _normalise_quaternion_positive_w(
            _multiply_quaternion_wxyz(
                _normalise_quaternion(actions[:, :, 3:7]),
                anchor[None, :, 3:7],
            )
        )
        out[:, :, -1] = np.clip(actions[:, :, -1], 0.0, 1.0)
        return out

    @staticmethod
    def _binarize_gripper(p_close):
        # RoboTwin env convention for ee control: 0=close, 1=open.
        return np.where(np.clip(p_close, 0.0, 1.0) >= 0.5, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _tcp_targets_to_ee_commands(actions):
        # RoboTwin2 labels are TCP/gripper-center poses. TASK_ENV.take_action
        # with action_type="ee" tracks the robot EE/link frame, so shift each
        # target back along local +x before sending.
        ee_actions = actions.copy()
        rot = _quaternion_wxyz_to_matrix_np(ee_actions[:, :, 3:7])
        local_offset = np.array(
            [ROBOTWIN_TCP_TO_EE_OFFSET_M, 0.0, 0.0],
            dtype=np.float32,
        )
        ee_actions[:, :, :3] -= np.einsum("...ij,j->...i", rot, local_offset)
        return ee_actions

    @torch.no_grad()
    def _step_joint(self, obs_dict, traj_mask, instr, instr_mask):
        joints = self.policy(
            None,
            traj_mask,
            obs_dict["rgb"],
            None,
            obs_dict["pcd"],
            instr,
            obs_dict["proprio"],
            run_inference=True,
            instr_mask=instr_mask,
            joint_proprio=obs_dict["joint_proprio"],
        )[0].float().cpu().numpy()  # (T, 2, 7)
        # Every step of the chunk is relative to the joints at chunk start.
        arm = obs_dict["joint_anchor"][None] + joints[..., :6]
        grip = (joints[..., 6:] >= 0.5).astype(np.float32)  # 1 = open
        # RoboTwin qpos layout: [left_arm(6), left_grip, right_arm(6), right_grip].
        return np.concatenate([arm, grip], -1).reshape(self.args.prediction_len, 14)

    @torch.no_grad()
    def step(self, obs_dict, instruction):
        batch_size = obs_dict["rgb"].shape[0]
        traj_mask = torch.full(
            (batch_size, self.args.prediction_len, 2),
            False,
            device=self.args.device,
            dtype=torch.bool,
        )
        instr, instr_mask = self._tokenize_instruction(instruction)
        if self.is_joint:
            return self._step_joint(obs_dict, traj_mask, instr, instr_mask)
        trajectory = self.policy(
            None,
            traj_mask,
            obs_dict["rgb"],
            None,
            obs_dict["pcd"],
            instr,
            obs_dict["proprio"],
            run_inference=True,
            instr_mask=instr_mask,
        ).view(batch_size, self.args.prediction_len, 2, 8)

        rel_actions = trajectory[0].detach().cpu().numpy()
        anchor = obs_dict["proprio"][0, -1].detach().cpu().numpy()
        env_actions = self._relative_to_absolute(rel_actions, anchor)
        env_actions[:, :, -1] = self._binarize_gripper(env_actions[:, :, -1])
        env_actions = self._tcp_targets_to_ee_commands(env_actions)
        return env_actions.reshape(self.args.prediction_len, -1)

    def get_action(self, instruction):
        obs_dict = self.preprocess(self._require_latest_obs())
        return self.step(obs_dict, instruction)


def create_model(args):
    model = Model(args)
    model.load_pretrained_weights()
    return model


def build_eval_args(user_args):
    """Merge RoboTwin's deployment config with the released model settings."""
    cfg = {
        "checkpoint": None,
        "model_type": "geomvla_action_denoiser",
        "backbone": "florence2",
        "num_history": 1,
        "prediction_len": 16,
        "custom_img_size": 224,
        "embedding_dim": 1024,
        "num_attn_heads": 16,
        "num_vis_instr_attn_layers": 3,
        "num_shared_attn_layers": 16,
        "relative_action": True,
        "rotation_format": "quat_wxyz",
        "denoise_timesteps": 5,
        "denoise_model": "rectified_flow",
        "scene_trajectory_denoiser_config": str(
            REPO_ROOT / "modeling/scene_trajectory_denoiser/configs/robotwin2_florence2.yaml"
        ),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if user_args.get("model_type") == "geomvla_joint_denoiser":
        # scripts/robotwin2/train_joint.sh
        cfg.update(embedding_dim=800, num_shared_attn_layers=4, joint_num_layers=12)
    cfg.update(user_args)
    if not cfg["checkpoint"]:
        raise ValueError("RoboTwin evaluation requires a policy checkpoint.")
    return SimpleNamespace(**cfg)
