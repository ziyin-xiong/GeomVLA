import logging

import numpy as np
import torch

from modeling.policy import fetch_model_class
from modeling.encoder.text import fetch_tokenizers
from utils.checkpoint import load_policy_checkpoint
from utils.depth2cloud import fetch_depth2cloud
from utils.data_preprocessors import fetch_data_preprocessor


logger = logging.getLogger(__name__)

# Panda arm joint limits from calvin_env/conf/robot/panda.yaml.
PANDA_JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
PANDA_JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


class Model:

    def __init__(self, args):
        self.args = args
        self.is_joint = args.model_type == "geomvla_joint_denoiser"
        self.policy = self.get_policy()
        self.preprocessor = fetch_data_preprocessor("calvin")(
            keypose_only=False,
            num_history=1,
            custom_imsize=args.custom_img_size,
            depth2cloud=fetch_depth2cloud("calvin")
        )
        self.reset()

    def get_policy(self):
        """Initialize the model."""
        self.tokenizer = fetch_tokenizers(self.args.backbone)
        model_class = fetch_model_class(self.args.model_type)
        joint_kwargs = {}
        if self.is_joint:
            joint_kwargs = dict(
                joint_action_dim=7,
                joint_num_layers=self.args.joint_num_layers,
            )
        return model_class(
            backbone=self.args.backbone,
            num_vis_instr_attn_layers=self.args.num_vis_instr_attn_layers,
            embedding_dim=self.args.embedding_dim,
            num_attn_heads=self.args.num_attn_heads,
            nhist=1,
            nhand=1,
            num_shared_attn_layers=self.args.num_shared_attn_layers,
            relative=self.args.relative_action,
            rotation_format=self.args.rotation_format,
            denoise_timesteps=self.args.denoise_timesteps,
            denoise_model=self.args.denoise_model,
            scene_trajectory_denoiser_config=self.args.scene_trajectory_denoiser_config,
            **joint_kwargs,
        )

    def reset(self):
        """Set model to evaluation mode."""
        device = self.args.device
        self.policy.eval()
        self.policy = self.policy.to(device)

    def load_pretrained_weights(self):
        print(f'Loading weights from {self.args.checkpoint}')
        load_policy_checkpoint(
            self.policy,
            self.args.checkpoint,
            benchmark="calvin",
        )

    @torch.no_grad()
    def preprocess(self, obs, env):
        proprio_world = torch.from_numpy(np.concatenate([
            obs['robot_obs'][:6],
            (obs['robot_obs'][[-1]] + 1) / 2
        ], -1))[None, None, None].float()
        real_proprio = self.preprocessor.process_actions(proprio_world)
        proprio = real_proprio

        # rgbs, pcds are (B=1, ncam=2, 3, H, W)
        rgbs, pcds = self.preprocessor.process_obs(
            torch.from_numpy(obs["rgb_obs"]["rgb_static"].transpose(2, 0, 1)[None, None]),
            torch.from_numpy(obs["rgb_obs"]["rgb_gripper"].transpose(2, 0, 1)[None, None]),
            torch.from_numpy(obs["depth_obs"]["depth_static"][None, None]),
            torch.from_numpy(obs["depth_obs"]["depth_gripper"][None, None]),
            torch.from_numpy(np.linalg.inv(np.array(env.cameras[1].view_matrix).reshape((4, 4)).T)[None]),
            augment=False
        )
        out = {'rgb': rgbs, 'pcd': pcds, 'proprio': proprio}
        if self.is_joint:
            # 7 arm joints (radians) + gripper (1 = open), as in proprioception_joint.
            out['joint_anchor'] = obs['robot_obs'][7:14].astype(np.float64)
            out['joint_proprio'] = self.preprocessor.process_joint_proprio(
                torch.from_numpy(np.concatenate([
                    obs['robot_obs'][7:14],
                    (obs['robot_obs'][[-1]] + 1) / 2
                ], -1))[None, None, None].float()
            )
        return out

    @torch.no_grad()
    def step(self, obs, instruction):
        """
        Args:
            obs: {
                rgb: (B=1, ncam=2, 3, H, W),
                pcd: (B=1, ncam=2, 3, H, W),
                proprio: (B=1, nhist=1, nhand=1, 7)
            }
            instruction: str, the instruction of the task

        Returns:
            action: (1, T, 7) absolute xyz + euler + gripper, or for the joint
                denoiser (1, T, 8) absolute arm joints + gripper
        """
        device = self.args.device

        # Process inputs
        trajectory_mask = torch.full((1, self.args.pred_len, 1), False, device=device)

        tok_out = self.tokenizer([instruction])
        instr_mask = None
        if isinstance(tok_out, torch.Tensor):
            instr = tok_out.to(device, non_blocking=True)
        else:
            instr = tok_out.input_ids.to(device, non_blocking=True)
            instr_mask = tok_out.attention_mask.to(device, non_blocking=True)

        if self.is_joint:
            return self._step_joint(obs, instr, instr_mask, trajectory_mask)

        # Forward pass
        trajectory = self.policy(
            None,
            trajectory_mask,  # (1, T, 1)
            obs['rgb'],  # (1, 2, 3, h, w)
            None,
            obs['pcd'],  # (1, 2, 3, h, w)
            instr,
            obs['proprio'],  # (1, nhist, 1, 7)
            run_inference=True,
            instr_mask=instr_mask,
        ).view(1, self.args.pred_len, 1, 7)
        trajectory = trajectory.data.cpu().numpy()[:,:,0,:]  # (1, T, 7)
        trajectory[..., -1] = 2 * (trajectory[..., -1] >= 0.5).astype(int) - 1  # openness

        # Back to absolute actions
        if bool(self.args.relative_action):
            trajectory = self._to_abs(
                trajectory,
                obs['proprio'][:, [-1], 0].cpu().numpy()
            )

        return trajectory

    def _step_joint(self, obs, instr, instr_mask, trajectory_mask):
        joints = self.policy(
            None,
            trajectory_mask,
            obs['rgb'],
            None,
            obs['pcd'],
            instr,
            obs['proprio'],
            run_inference=True,
            instr_mask=instr_mask,
            joint_proprio=obs['joint_proprio'],
        ).view(1, self.args.pred_len, 8)
        joints = joints.float().cpu().numpy()
        # Every step of the chunk is relative to the joints at chunk start.
        arm = np.clip(
            obs['joint_anchor'] + joints[..., :7], PANDA_JOINT_LOWER, PANDA_JOINT_UPPER
        )
        gripper = 2 * (joints[..., 7:] >= 0.5).astype(int) - 1
        return np.concatenate([arm, gripper], -1)

    @staticmethod
    def _to_abs(action, proprio):
        assert action.shape[-1] == 7 and len(action.shape) == 3
        assert proprio.shape[-1] == 7 and len(proprio.shape) == 3
        abs_pos_orn = proprio[..., :6] + np.cumsum(action[..., :6], -2)
        return np.concatenate([abs_pos_orn, action[..., 6:]], -1)


def create_model(args):
    model = Model(args)
    model.load_pretrained_weights()
    return model
