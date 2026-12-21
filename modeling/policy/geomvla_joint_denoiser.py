"""Joint-angle denoiser built on the GeomVLA action denoiser.

The end-effector action denoiser is kept and trained with its usual position and
rotation flow loss. Its per-waypoint hidden state, read once at the noise end of
the flow (t=1) and detached, conditions a separate rectified-flow head that
predicts anchor-relative arm-joint deltas and a gripper-open probability.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..utils.layers import AttentionModule
from ..utils.position_encodings import SinusoidalPosEmb
from .geomvla_action_denoiser import GeomVLAActionDenoiser


class JointFlowHead(nn.Module):
    """Rectified-flow head over joint-space action tokens.

    One token per (horizon step, hand) carries a temporal position embedding.
    Each layer cross-attends to the conditioning context (scene, language and the
    end-effector hidden state) and then self-attends; both are AdaLN-conditioned
    on the denoising timestep and the joint proprioception. Joint angles are not
    spatial, so no 3D rotary embedding is used.
    """

    def __init__(self, embedding_dim, joint_action_dim, num_attn_heads,
                 num_layers=4, joint_nhist=1, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.joint_action_dim = joint_action_dim

        self.joint_in = nn.Linear(joint_action_dim, embedding_dim)
        self.step_emb = SinusoidalPosEmb(embedding_dim)
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim), nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.proprio_emb = nn.Sequential(
            nn.Linear(embedding_dim * joint_nhist, embedding_dim), nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

        self.cross_layers = nn.ModuleList([
            AttentionModule(1, embedding_dim, 4 * embedding_dim, dropout,
                            num_attn_heads, rotary_pe=False, use_adaln=True,
                            is_self=False)
            for _ in range(num_layers)
        ])
        self.self_layers = nn.ModuleList([
            AttentionModule(1, embedding_dim, 4 * embedding_dim, dropout,
                            num_attn_heads, rotary_pe=False, use_adaln=True,
                            is_self=True)
            for _ in range(num_layers)
        ])

        self.joint_predictor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.ReLU(),
            nn.Linear(embedding_dim, joint_action_dim),
        )
        self.gripper_predictor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.ReLU(),
            nn.Linear(embedding_dim, 1),
        )

    def forward(self, noised_joints, timesteps, context_feats, proprio_feats):
        """
        Args:
            noised_joints: (B, T, joint_action_dim), T = horizon * nhand
            timesteps: (B,)
            context_feats: (B, M, C)
            proprio_feats: (B, nhist * nhand, C)

        Returns:
            (B, T, joint_action_dim + 1): joint velocity and gripper logit
        """
        B, T, _ = noised_joints.shape
        x = self.joint_in(noised_joints)
        step_pos = self.step_emb(
            torch.arange(T, device=x.device)
        )[None].expand(B, -1, -1)
        ada = self.time_emb(timesteps) + self.proprio_emb(proprio_feats.flatten(1))
        for i in range(self.num_layers):
            x = self.cross_layers[i](
                x, context_feats,
                seq1_sem_pos=step_pos,
                ada_sgnl=ada,
            )[-1]
            x = self.self_layers[i](
                x, x,
                seq1_sem_pos=step_pos,
                ada_sgnl=ada,
            )[-1]
        return torch.cat(
            (self.joint_predictor(x), self.gripper_predictor(x)), -1
        )


class GeomVLAJointDenoiser(GeomVLAActionDenoiser):
    """GeomVLA action denoiser with a joint-angle head.

    Joint targets are ``(B, T, nhand, joint_action_dim + 1)``: anchor-relative
    arm-joint deltas followed by a binary gripper command (1 = open). Joint
    proprioception has the same last dimension and shape
    ``(B, nhist, nhand, joint_action_dim + 1)``.
    """

    JOINT_NORM_CLAMP = 2.0
    JOINT_ACTION_WEIGHT = 30.0

    def __init__(self,
                 backbone="florence2",
                 output_level="res3",
                 upsample=False,
                 num_vis_instr_attn_layers=2,
                 embedding_dim=60,
                 num_attn_heads=9,
                 nhist=3,
                 nhand=1,
                 num_shared_attn_layers=4,
                 relative=False,
                 rotation_format='quat_xyzw',
                 denoise_timesteps=100,
                 denoise_model="rectified_flow",
                 scene_trajectory_denoiser_config=None,
                 scene_trajectory_denoiser_checkpoint=None,
                 proprio_nhand=None,
                 joint_action_dim=7,
                 joint_num_layers=4):
        super().__init__(
            backbone=backbone,
            output_level=output_level,
            upsample=upsample,
            num_vis_instr_attn_layers=num_vis_instr_attn_layers,
            embedding_dim=embedding_dim,
            num_attn_heads=num_attn_heads,
            nhist=nhist,
            nhand=nhand,
            num_shared_attn_layers=num_shared_attn_layers,
            relative=relative,
            rotation_format=rotation_format,
            denoise_timesteps=denoise_timesteps,
            denoise_model=denoise_model,
            scene_trajectory_denoiser_config=scene_trajectory_denoiser_config,
            scene_trajectory_denoiser_checkpoint=scene_trajectory_denoiser_checkpoint,
            proprio_nhand=proprio_nhand,
        )
        self.joint_action_dim = int(joint_action_dim)
        self.joint_proprio_in = nn.Linear(self.joint_action_dim + 1, embedding_dim)
        self.joint_head = JointFlowHead(
            embedding_dim=embedding_dim,
            joint_action_dim=self.joint_action_dim,
            num_attn_heads=num_attn_heads,
            num_layers=joint_num_layers,
            joint_nhist=int(nhist) * int(nhand),
        )
        # Per-joint [min, max] of the arm-joint deltas; set by the trainer.
        self.joint_normalizer = nn.Parameter(
            torch.stack([
                -torch.ones(self.joint_action_dim),
                torch.ones(self.joint_action_dim),
            ]),
            requires_grad=False,
        )

    def normalize_joints(self, x):
        lo, hi = self.joint_normalizer[0], self.joint_normalizer[1]
        x = (x - lo) / (hi - lo).clamp_min(1e-6) * 2.0 - 1.0
        return x.clamp(-self.JOINT_NORM_CLAMP, self.JOINT_NORM_CLAMP)

    def unnormalize_joints(self, x):
        lo, hi = self.joint_normalizer[0], self.joint_normalizer[1]
        return (x + 1.0) / 2.0 * (hi - lo).clamp_min(1e-6) + lo

    def _eef_hidden(self, fixed_inputs, B, traj_len, nhand, device, dtype):
        """End-effector head hidden state at the noise end of the flow.

        Returns a detached (B, traj_len, nhand, C) tensor, so the joint loss does
        not backpropagate into the end-effector head.
        """
        out_dim = 6 if self._rotation_format in ('euler', 'axisangle') else 9
        noise_traj = torch.randn(
            B, traj_len, nhand, out_dim, device=device, dtype=dtype
        )
        timesteps = torch.ones(B, device=device, dtype=dtype)
        with torch.no_grad():
            _, h_eef = self.policy_forward_pass(
                noise_traj, timesteps, fixed_inputs, return_hidden=True
            )
        return h_eef.detach()

    def _joint_context(self, fixed_inputs, h_eef):
        # Scene tokens already include the scene-trajectory (motion) update.
        (
            _query_trajectory,
            rgb3d_feats, _pcd,
            _rgb2d_feats, _rgb2d_pos,
            instr_feats, _instr_pos,
            _proprio_feats,
            _motion_tokens, _motion_pos,
        ) = fixed_inputs
        return torch.cat([rgb3d_feats, instr_feats, h_eef.flatten(1, 2)], dim=1)

    def _embed_joint_proprio(self, joint_proprio):
        B = joint_proprio.shape[0]
        flat = joint_proprio.reshape(B, -1, self.joint_action_dim + 1)
        return self.joint_proprio_in(flat.to(self.joint_proprio_in.weight.dtype))

    def _joint_flow_loss(self, fixed_inputs, h_eef, gt_joint, joint_proprio):
        gt_arm = self.normalize_joints(gt_joint[..., :self.joint_action_dim])
        gt_grip = gt_joint[..., self.joint_action_dim:]
        B = gt_arm.shape[0]

        noise = torch.randn_like(gt_arm)
        t = self.position_scheduler.sample_noise_step(B, gt_arm.device)
        zt = self.position_scheduler.add_noise(gt_arm, noise, t)

        pred = self.joint_head(
            zt.flatten(1, 2), t,
            self._joint_context(fixed_inputs, h_eef),
            self._embed_joint_proprio(joint_proprio),
        )
        target = self.position_scheduler.prepare_target(
            noise.flatten(1, 2), gt_arm.flatten(1, 2)
        )
        arm_loss = F.l1_loss(pred[..., :self.joint_action_dim], target)
        grip_loss = F.binary_cross_entropy_with_logits(
            pred[..., self.joint_action_dim:], gt_grip.flatten(1, 2)
        )
        return self.JOINT_ACTION_WEIGHT * arm_loss + grip_loss

    def compute_loss(self, gt_trajectory, trajectory_mask, rgb3d, rgb2d, pcd,
                     instruction, proprio, instr_mask=None,
                     gt_joint_trajectory=None, joint_proprio=None):
        if gt_joint_trajectory.shape[:-1] != gt_trajectory.shape[:-1]:
            raise ValueError("Cartesian and joint training targets must use the same waypoints.")
        if gt_joint_trajectory.shape[-1] != self.joint_action_dim + 1:
            raise ValueError("Joint targets must contain the arm joints plus gripper.")
        fixed_inputs = self.encode_inputs(
            rgb3d, rgb2d, pcd, instruction, proprio, instr_mask=instr_mask,
        )
        # The gripper is predicted by the joint head only.
        eef_loss = self.flow_loss_given_fixed(
            gt_trajectory, trajectory_mask, fixed_inputs, include_openness=False
        )
        B, H, nhand, _ = gt_joint_trajectory.shape
        h_eef = self._eef_hidden(
            fixed_inputs, B, H, nhand, gt_joint_trajectory.device, eef_loss.dtype
        )
        joint_loss = self._joint_flow_loss(
            fixed_inputs, h_eef, gt_joint_trajectory, joint_proprio
        )
        return eef_loss + joint_loss

    @torch.no_grad()
    def compute_trajectory(self, trajectory_mask, rgb3d, rgb2d, pcd, instruction,
                           proprio, instr_mask=None, joint_proprio=None):
        fixed_inputs = self.encode_inputs(
            rgb3d, rgb2d, pcd, instruction, proprio, instr_mask=instr_mask,
        )
        B, H, nhand = trajectory_mask.shape
        device = trajectory_mask.device
        h_eef = self._eef_hidden(
            fixed_inputs, B, H, nhand, device, self.joint_proprio_in.weight.dtype
        )
        context = self._joint_context(fixed_inputs, h_eef)
        proprio_emb = self._embed_joint_proprio(joint_proprio)

        zt = torch.randn(B, H * nhand, self.joint_action_dim, device=device)
        self.position_scheduler.set_timesteps(self.n_steps, device=device)
        pred = None
        for t_ind, t in enumerate(self.position_scheduler.timesteps):
            pred = self.joint_head(
                zt, t * torch.ones(B, device=device), context, proprio_emb
            )
            zt = self.position_scheduler.step(
                pred[..., :self.joint_action_dim], t_ind, zt
            ).prev_sample
        arm = self.unnormalize_joints(zt)
        grip = pred[..., self.joint_action_dim:].sigmoid()
        return torch.cat((arm, grip), -1).unflatten(1, (H, nhand))

    def forward(self, gt_trajectory, trajectory_mask, rgb3d, rgb2d, pcd,
                instruction, proprio, run_inference=False, instr_mask=None,
                gt_joint_trajectory=None, joint_proprio=None):
        """
        Returns:
            - loss: scalar, if run_inference is False
            - joints: (B, T, nhand, joint_action_dim + 1) at inference, arm-joint
              deltas relative to the current joints followed by P(gripper open)
        """
        if joint_proprio is None:
            raise ValueError("GeomVLAJointDenoiser requires joint_proprio.")
        if joint_proprio.shape[:-1] != proprio.shape[:-1]:
            raise ValueError("Cartesian and joint proprioception must use the same history and hands.")
        if joint_proprio.shape[-1] != self.joint_action_dim + 1:
            raise ValueError("Joint proprioception must contain the arm joints plus gripper.")
        if run_inference:
            return self.compute_trajectory(
                trajectory_mask, rgb3d, rgb2d, pcd, instruction, proprio,
                instr_mask=instr_mask, joint_proprio=joint_proprio,
            )
        if gt_joint_trajectory is None:
            raise ValueError("GeomVLAJointDenoiser training requires gt_joint_trajectory.")
        return self.compute_loss(
            gt_trajectory, trajectory_mask, rgb3d, rgb2d, pcd, instruction,
            proprio, instr_mask=instr_mask,
            gt_joint_trajectory=gt_joint_trajectory, joint_proprio=joint_proprio,
        )
