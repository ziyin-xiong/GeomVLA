from .base import BaseDataset

class CALVINDataset(BaseDataset):
    """CALVIN dataset.

    Model convention: xyz + XYZ Euler angles + gripper.
    """
    cameras = ("front", "wrist")
    action_rotation_format = "euler"
    camera_inds = None
    max_samples = None  # max number of chunks

    def __init__(
        self,
        root,
        instructions,
        relative_action=False,
        mem_limit=8,
        actions_only=False,
        chunk_size=8,
        max_samples=None,
        rotation_format="euler",
    ):
        super().__init__(
            root=root,
            instructions=instructions,
            relative_action=relative_action,
            mem_limit=mem_limit,
            actions_only=actions_only,
            chunk_size=chunk_size
        )
        self.max_samples = max_samples
        self.rotation_format = rotation_format
        if rotation_format != self.action_rotation_format:
            raise ValueError(
                "CALVIN actions use xyz + XYZ Euler angles + gripper; "
                f"got rotation_format={rotation_format!r}."
            )
    
    def __len__(self):
        total_samples = len(self.annos['action']) // self.chunk_size
        if self.max_samples is not None:
            return min(self.max_samples, total_samples)
        return total_samples
    
    def _get_task(self, idx):
        return ['calvin'] * self.chunk_size

    def _get_instr(self, idx):
        return [
            self._instructions[int(t_)]
            for t_ in self.annos['instr_id'][idx:idx + self.chunk_size]
        ]

    def _get_proprioception(self, idx):
        original_proprio = self._get_attr_by_idx(idx, 'proprioception', False)  # (B, T_his=1, nhand=1, dim=7)
        return original_proprio

    def _get_action(self, idx):
        if self._relative_action and 'rel_action' in self.annos:
            rel_action = self._get_attr_by_idx(idx, 'rel_action', False)  # （B, T_pred=10, nhand=1, 7）
            return rel_action
        original_action = self._get_attr_by_idx(idx, 'action', False)  # (B, T_pred, nhand=1, 7)
        if self._relative_action:
            raise ValueError("CALVIN relative_action=True requires zarr key 'rel_action'.")
        return original_action
    
    def __getitem__(self, idx):
        """
        C is the chunk size.
        Returns:
            - task: ['calvin'] * C
            - instr: [str], len C
            - rgb: (C, 1, 3, 200, 200)
            - depth: (C, 1, 200, 200)
            - rgb2d: (C, 1, 3, 84, 84)
            - wrist_depth: (C, 1, 84, 84)
            - extrinsics_wrist: (C, 4, 4)
            - proprioception: (C, 1, 1, 3+3+1)
            - action: (C, T=10, 1, 3+3+1)
        """
        idx *= self.chunk_size
        if self._actions_only:
            return {"action": self._get_action(idx)}
        return {
            "task": self._get_task(idx),
            "instr": self._get_instr(idx),
            "rgb": self._get_attr_by_idx(idx, 'rgb_front'),
            "depth": self._get_attr_by_idx(idx, 'depth_front'),
            "rgb2d": self._get_attr_by_idx(idx, 'rgb_wrist'),
            "wrist_depth": self._get_attr_by_idx(idx, 'depth_wrist'),
            "extrinsics_wrist": self._get_attr_by_idx(idx, 'extrinsics_wrist'),
            "proprioception": self._get_attr_by_idx(idx, 'proprioception'),
            "action": self._get_action(idx),
        }


class CALVINJointDataset(CALVINDataset):
    """CALVIN with joint-space targets for ``geomvla_joint_denoiser``.

    Besides the end-effector ``rel_action`` the zarr stores:
      - ``rel_joint_action``: (N, T, 1, 8), the 7 arm-joint deltas relative to
        the current joints (radians) and the binary gripper command (1 = open);
      - ``proprioception_joint``: (N, 1, 1, 8), the 7 arm joints and the gripper.
    """

    required_keys = ("rel_action", "rel_joint_action", "proprioception_joint")

    def __init__(
        self,
        root,
        instructions,
        relative_action=False,
        mem_limit=8,
        actions_only=False,
        chunk_size=8,
        max_samples=None,
        rotation_format="euler",
    ):
        super().__init__(
            root=root,
            instructions=instructions,
            relative_action=relative_action,
            mem_limit=mem_limit,
            actions_only=actions_only,
            chunk_size=chunk_size,
            max_samples=max_samples,
            rotation_format=rotation_format,
        )
        if not relative_action:
            raise ValueError("CALVIN joint training requires relative_action=True.")
        missing = [key for key in self.required_keys if key not in self.annos]
        if missing:
            raise KeyError(f"CALVIN joint zarr is missing required keys: {missing}.")

    def __len__(self):
        total_samples = len(self.annos['rel_action']) // self.chunk_size
        if self.max_samples is not None:
            return min(self.max_samples, total_samples)
        return total_samples

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        start = idx * self.chunk_size
        sample["joint_action"] = self._get_attr_by_idx(start, 'rel_joint_action')
        if not self._actions_only:
            sample["joint_proprio"] = self._get_attr_by_idx(start, 'proprioception_joint')
        return sample
