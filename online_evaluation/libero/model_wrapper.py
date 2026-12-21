import numpy as np, torch
from scipy.spatial.transform import Rotation as R
from modeling.encoder.text import fetch_tokenizers
from modeling.policy import fetch_model_class
from utils.checkpoint import load_policy_checkpoint
from utils.data_preprocessors import fetch_data_preprocessor
from utils.depth2cloud import fetch_depth2cloud
import robosuite.utils.transform_utils as T
from online_evaluation.libero.utils_with_libero import (
    convert_depth_batch_to_meters,
    compose_extrinsics,
    extract_rgb_depth,
)

class Model:
    gripper_open_threshold = 0.02
    osc_action_scale = np.asarray(
        [0.05, 0.05, 0.05, 0.5, 0.5, 0.5], dtype=np.float32
    )
    # robosuite 1.4.0 JOINT_POSITION scales [-1, 1] to +/-0.05 rad.
    joint_action_scale = 0.05

    def __init__(self, args):
        self.args = args
        self.is_joint = args.model_type == "geomvla_joint_denoiser"
        self.policy = self.get_policy()
        self._configure_binary_gripper()
        self.tokenizer = fetch_tokenizers(self.args.backbone)
        self.preprocessor = fetch_data_preprocessor("libero")(
            keypose_only=False,
            num_history=self.args.num_history,
            custom_imsize=self.args.custom_img_size,
            depth2cloud=fetch_depth2cloud("libero"),
        )
        self.reset()

    def get_policy(self):
        model_class = fetch_model_class(self.args.model_type)
        model_kwargs = dict(
            backbone=self.args.backbone,
            num_vis_instr_attn_layers=self.args.num_vis_instr_attn_layers,
            embedding_dim=self.args.embedding_dim,
            num_attn_heads=self.args.num_attn_heads,
            nhist=self.args.num_history,
            nhand=1,
            num_shared_attn_layers=self.args.num_shared_attn_layers,
            relative=self.args.relative_action,
            rotation_format=self.args.rotation_format,
            denoise_timesteps=self.args.denoise_timesteps,
            denoise_model=self.args.denoise_model,
            scene_trajectory_denoiser_config=self.args.scene_trajectory_denoiser_config,
            scene_trajectory_denoiser_checkpoint=getattr(
                self.args, "scene_trajectory_denoiser_checkpoint", None
            ),
        )
        if self.is_joint:
            model_kwargs.update(joint_action_dim=7, joint_num_layers=self.args.joint_num_layers)
        return model_class(**model_kwargs)

    def reset(self):
        self.policy.eval()
        self.policy = self.policy.to(self.args.device)
        # Rolling proprio buffer for temporal history.
        # The policy expects proprio shaped like (B, nhist, 1, proprio_dim) where the nhist dimension corresponds to real timesteps [t-nhist+1, ..., t].
        self._proprio_history = []
        self._joint_proprio_history = []
        self._last_vec_env_id = None

    def load_pretrained_weights(self):
        print(f"Loading weights from {self.args.checkpoint}")
        load_policy_checkpoint(
            self.policy,
            self.args.checkpoint,
            benchmark="libero",
        )
        self._configure_binary_gripper()

    def _configure_binary_gripper(self):
        module = self.policy.module if hasattr(self.policy, "module") else self.policy
        module._continuous_openness = False
        module._signed_binary_openness_output = True

    @staticmethod
    def _signed_gripper_command(gripper):
        """Convert model outputs to robosuite binary gripper commands.

        Original PandaGripper convention is `-1` for open and `+1` for close.
        """
        gripper = np.asarray(gripper, dtype=np.float32)
        if gripper.size and np.nanmin(gripper) >= 0.0 and np.nanmax(gripper) <= 1.0:
            return np.where(gripper >= 0.5, 1.0, -1.0).astype(np.float32)
        return np.where(gripper >= 0.0, 1.0, -1.0).astype(np.float32)

    @classmethod
    def _robosuite_gripper_command(cls, gripper):
        return cls._signed_gripper_command(gripper)

    @staticmethod
    def _current_arm_joints(obs_list):
        return np.stack([
            np.asarray(obs["robot0_joint_pos"], dtype=np.float32)
            for obs in obs_list
        ])

    def _extract_joint_proprio(self, obs_list):
        arm = self._current_arm_joints(obs_list)
        gripper = np.asarray([
            abs(obs["robot0_gripper_qpos"][0]) > self.gripper_open_threshold
            for obs in obs_list
        ], dtype=np.float32)[:, None]
        current = np.concatenate([arm, gripper], axis=-1)
        self._joint_proprio_history.append(current)
        self._joint_proprio_history = self._joint_proprio_history[-self.args.num_history:]
        history = self._joint_proprio_history
        pad = [history[0]] * (self.args.num_history - len(history))
        joints = torch.from_numpy(np.stack(pad + history, axis=1)[:, :, None, :])
        return arm, self.preprocessor.process_joint_proprio(joints)

    def _extract_proprio(self, obs_list):
        proprio_list = []  # (B, proprio_dim), one per parallel env
        for obs in obs_list:
            eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            quat_xyzw = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)
            openness = np.abs(np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[0])
            binary_openness = float(openness > self.gripper_open_threshold)

            if self.args.rotation_format == "euler":
                rot = R.from_quat(quat_xyzw).as_euler("xyz").astype(np.float32)
            elif self.args.rotation_format == "axisangle":
                rot = T.quat2axisangle(quat_xyzw).astype(np.float32)
            else:
                rot = quat_xyzw.astype(np.float32)
            proprio = np.concatenate([eef_pos, rot, [binary_openness]], axis=0)
            proprio_list.append(proprio)

        proprio_current = np.asarray(proprio_list, dtype=np.float32)  # (B, proprio_dim)
        # Maintain a rolling history across environment steps so the policy sees real
        # proprio at [t-2, t-1, t] (for num_history=3), instead of repeating the current proprio across history slots.
        self._proprio_history.append(proprio_current)
        if len(self._proprio_history) > self.args.num_history:
            self._proprio_history.pop(0)
        # If we don't have enough past frames yet, pad with the oldest available proprio so the tensor shape stays consistent.
        if len(self._proprio_history) < self.args.num_history:
            pad_count = self.args.num_history - len(self._proprio_history)
            pad_item = self._proprio_history[0]
            history = [pad_item] * pad_count + self._proprio_history
        else:
            history = self._proprio_history
        # (B, nhist, proprio_dim) -> (B, nhist, 1, proprio_dim)
        proprio_np = np.stack(history, axis=1)[:, :, None, :]
        return torch.from_numpy(proprio_np)

    @torch.no_grad()
    def preprocess(self, obs_list, vec_env, intrinsics_cache, agent_extrinsics_cache):
        # `evaluate_one_task` recreates `vec_env` per task; clear history so temporal conditioning doesn't leak across tasks.
        if getattr(self, "_last_vec_env_id", None) != id(vec_env):
            self._proprio_history = []
            self._joint_proprio_history = []
            self._last_vec_env_id = id(vec_env)

        rgb_batch, depth_batch = extract_rgb_depth(obs_list)
        depth_batch = convert_depth_batch_to_meters(vec_env, depth_batch)
        # Only wrist camera pose changes over time; intrinsics and agentview pose are cached.
        from online_evaluation.libero.utils_with_libero import get_wrist_extrinsics

        wrist_extrinsics = get_wrist_extrinsics(vec_env)
        extrinsics = compose_extrinsics(agent_extrinsics_cache, wrist_extrinsics)
        intrinsics = intrinsics_cache
        proprio = self._extract_proprio(obs_list)

        if rgb_batch.shape[-2:] != (224, 224) or depth_batch.shape[-2:] != (224, 224):
            raise ValueError(
                "LIBERO online evaluation expects 224x224 RGBD from agentview and wrist, "
                f"got rgb={rgb_batch.shape[-2:]}, depth={depth_batch.shape[-2:]}."
            )

        rgbs = torch.from_numpy(rgb_batch)
        depths = torch.from_numpy(depth_batch)
        extrinsics = torch.from_numpy(extrinsics)
        intrinsics = torch.from_numpy(intrinsics)

        rgbs, pcds = self.preprocessor.process_obs(
            rgbs, None, depths, extrinsics, intrinsics, augment=False
        )
        proprio = self.preprocessor.process_proprio(proprio)
        model_input = {"rgb": rgbs, "pcd": pcds, "proprio": proprio}
        if self.is_joint:
            model_input["joint_anchor"], model_input["joint_proprio"] = (
                self._extract_joint_proprio(obs_list)
            )
        return model_input

    @torch.no_grad()
    def step(self, obs_dict, instruction):
        batch_size = obs_dict["rgb"].shape[0]
        action_dim = 8 if self.is_joint else (
            7 if self.args.rotation_format in ("axisangle", "euler") else 8
        )
        traj_mask = torch.full(
            (batch_size, self.args.prediction_len, 1),
            False,
            device=self.args.device,
            dtype=torch.bool,
        )

        instructions = [instruction] * batch_size
        tok_out = self.tokenizer(instructions)
        instr_mask = None
        if isinstance(tok_out, torch.Tensor):
            instr = tok_out.to(self.args.device, non_blocking=True)
        else:
            instr = tok_out.input_ids.to(self.args.device, non_blocking=True)
            instr_mask = tok_out.attention_mask.to(self.args.device, non_blocking=True)

        joint_kwargs = {}
        if self.is_joint:
            joint_kwargs["joint_proprio"] = obs_dict["joint_proprio"]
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
            **joint_kwargs,
        ).view(batch_size, self.args.prediction_len, 1, action_dim)

        # Return the whole predicted chunk so the eval loop can execute it sequentially.
        actions = trajectory[:, :, 0, :].detach().float().cpu().numpy()
        if self.is_joint:
            # Convert anchor-relative joint deltas to absolute targets.
            actions[..., :7] += obs_dict["joint_anchor"][:, None, :]
            actions[..., :7] = np.clip(
                actions[..., :7],
                [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
                [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
            )
            actions[..., 7] = np.where(actions[..., 7] >= 0.5, -1.0, 1.0)
            return actions
        if self.args.relative_action:
            return self._relative_action_chunk_to_osc(actions)
        return self._postprocess_absolute_gripper_chunk(actions)

    def joint_target_to_command(self, target, obs_list):
        command = target.copy()
        delta = target[..., :7] - self._current_arm_joints(obs_list)
        command[..., :7] = np.clip(delta / self.joint_action_scale, -1.0, 1.0)
        return command

    def _postprocess_absolute_gripper_chunk(self, actions: np.ndarray) -> np.ndarray:
        out = actions.copy()
        out[..., -1:] = self._robosuite_gripper_command(out[..., -1:])
        return out.astype(np.float32)

    def _relative_action_chunk_to_osc(self, rel_actions: np.ndarray) -> np.ndarray:
        if self.args.rotation_format != "axisangle":
            raise ValueError(
                "LIBERO relative OSC_POSE evaluation expects axisangle rotation_format "
                f"for unnormalized OSC deltas, got {self.args.rotation_format!r}."
            )
        osc = np.zeros_like(rel_actions, dtype=np.float32)
        osc[..., :6] = np.clip(
            rel_actions[..., :6] / self.osc_action_scale[None, None, :],
            -1.0,
            1.0,
        )
        osc[..., 6] = self._robosuite_gripper_command(rel_actions[..., 6:7]).reshape(
            rel_actions.shape[0], rel_actions.shape[1]
        )
        return osc


def create_model(args):
    model = Model(args)
    model.load_pretrained_weights()
    return model
