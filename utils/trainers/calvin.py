import torch
from torch import nn
from .base import BaseTrainTester
from .joint import JointTrainerMixin


class CALVINTrainTester(BaseTrainTester):

    def get_model(self):
        if self.args.bimanual or not self.args.relative_action or self.args.rotation_format != "euler":
            raise ValueError(
                "CALVIN action training expects a single arm, relative actions, "
                "and rotation_format='euler'."
            )
        return super().get_model()

    @torch.no_grad()
    def get_workspace_normalizer(self):
        # Fixed range used for the current CALVIN action-denoiser checkpoints.
        # Keep this hardcoded unless retraining/evaluating a new stats-normalized checkpoint.
        return nn.Parameter(torch.tensor([
            [-0.02, -0.02, -0.02, -0.05, -0.05, -0.05],
            [ 0.02,  0.02,  0.02,  0.05,  0.05,  0.05]
        ]), requires_grad=False)

    @torch.no_grad()
    def prepare_batch(self, sample, augment=False):
        sample["action"] = self.preprocessor.process_actions(sample["action"])
        proprio = self.preprocessor.process_proprio(sample["proprioception"])
        rgbs, pcds = self.preprocessor.process_obs(
            sample["rgb"], sample["rgb2d"],
            sample["depth"], sample["wrist_depth"], sample["extrinsics_wrist"],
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


class CALVINJointTrainer(JointTrainerMixin, CALVINTrainTester):
    """CALVIN trainer for ``geomvla_joint_denoiser`` (dataset ``CalvinJoint``)."""

    # 7 Panda arm joints, radians.
    JOINT_NORM_HI = torch.tensor([0.466, 0.284, 0.373, 0.524, 0.329, 0.269, 0.706])
