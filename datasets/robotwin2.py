from .base import BaseDataset

class RoboTwin2Dataset(BaseDataset):
    """RoboTwin2 dataset.

    Model convention: anchor-relative xyz + relative quat_wxyz +
    binary openness for each hand.
    """
    cameras = ("head", "left", "right")
    action_rotation_format = "quat_wxyz"
    camera_inds = None
    max_samples = None  # max number of chunks
    required_keys = (
        "rgb_head", "rgb_left", "rgb_right",
        "depth_head", "depth_left", "depth_right",
        "extrinsics", "proprioception", "rel_action", "instr_id",
    )

    def __init__(
        self,
        root,
        instructions,
        relative_action=False,
        mem_limit=8,
        actions_only=False,
        chunk_size=8,
        max_samples=None,
        rotation_format="quat_wxyz",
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
        if not relative_action:
            raise ValueError(
                "RoboTwin2 zarr only stores rel_action from robotwin2_to_zarr.py; "
                "set relative_action=True."
            )
        if rotation_format != self.action_rotation_format:
            raise ValueError(
                "RoboTwin2 rel_action stores anchor-relative xyz and "
                f"{self.action_rotation_format}, and binary 0/1 openness. Use "
                f"rotation_format={self.action_rotation_format!r}, "
                f"got {rotation_format!r}."
            )
        self.rotation_format = rotation_format
        missing = [key for key in self.required_keys if key not in self.annos]
        if missing:
            raise KeyError(
                "RoboTwin2 zarr is missing required keys: "
                f"{missing}. Expected schema with precomputed rel_action and "
                "proprioception."
            )
    
    def __len__(self):
        total_samples = len(self.annos['rel_action']) // self.chunk_size
        if self.max_samples is not None:
            return min(self.max_samples, total_samples)
        return total_samples
    
    def _get_task(self, idx):
        return ['robotwin2'] * self.chunk_size

    def _get_instr(self, idx):
        if not hasattr(self, "_instruction_texts"):
            instructions = self._instructions
            if isinstance(instructions, dict):
                instructions = instructions.get("instructions", [])
            if isinstance(instructions, list):
                self._instruction_texts = [
                    item["text"] if isinstance(item, dict) else item
                    for item in instructions
                ]
            else:
                self._instruction_texts = None

        if 'instr_id' in self.annos and self._instruction_texts:
            instr_ids = self.annos['instr_id'][idx:idx + self.chunk_size]
            texts = self._instruction_texts
            fallback = texts[0]
            out = []
            text_count = len(texts)
            for instr_id in instr_ids:
                instr_idx = int(instr_id[0]) if hasattr(instr_id, "__len__") else int(instr_id)
                out.append(texts[instr_idx] if 0 <= instr_idx < text_count else fallback)
            return out
        return ['instruction'] * self.chunk_size

    def _get_proprioception(self, idx):
        proprio = self._get_attr_by_idx(idx, 'proprioception', False)  # (B, T_his=1, nhand=2, dim=8)
        return proprio

    def _get_action(self, idx):
        # robotwin2_to_zarr.py stores:
        #   xyz      = each future_xyz - current_proprio_xyz
        #   rotation = future quat_wxyz relative to the current pose
        #   openness = binary future openness, 0=closed and 1=open
        rel_action = self._get_attr_by_idx(idx, 'rel_action', False)  # (C, T_action, 2, 8)
        return rel_action

    def __getitem__(self, idx):
        """
        C is the chunk size.
        Returns:
            - task: ['robotwin2'] * C
            - instr: [str], len C
            - rgb_head: (C, 1, 3, 224, 224)
            - rgb_left: (C, 1, 3, 80, 80)
            - rgb_right: (C, 1, 3, 80, 80)
            - depth_head: (C, 1, 224, 224)
            - depth_left: (C, 1, 80, 80)
            - depth_right: (C, 1, 80, 80)
            - extrinsics: (C, 3, 4, 4)
            - proprioception: (C, 1, 2, 3+4+1)
            - action: (C, T=16, 2, 3+4+1)
        """
        idx *= self.chunk_size
        proprio = self._get_attr_by_idx(idx, 'proprioception')  # (C, history_len, 2, 8)
        action = self._get_action(idx)
        if self._actions_only:
            return {"action": action}
        return {
            "task": self._get_task(idx),
            "instr": self._get_instr(idx),
            "rgb_head": self._get_attr_by_idx(idx, 'rgb_head'),
            "rgb_left": self._get_attr_by_idx(idx, 'rgb_left'),
            "rgb_right": self._get_attr_by_idx(idx, 'rgb_right'),
            "depth_head": self._get_attr_by_idx(idx, 'depth_head'),
            "depth_left": self._get_attr_by_idx(idx, 'depth_left'),
            "depth_right": self._get_attr_by_idx(idx, 'depth_right'),
            "extrinsics": self._get_attr_by_idx(idx, 'extrinsics'),
            "proprioception": proprio,
            "action": action,
        }


class RoboTwin2JointDataset(RoboTwin2Dataset):
    """RoboTwin2 with joint-space targets for ``geomvla_joint_denoiser``.

    Besides the end-effector ``rel_action`` the zarr stores, per arm:
      - ``rel_joint_action``: (N, T, 2, 7), the 6 arm-joint deltas relative to
        the current joints (radians) and the binary gripper command (1 = open);
      - ``proprioception_joint``: (N, history, 2, 7), the 6 arm joints and the
        gripper; the current state is the last history entry.
    """

    required_keys = RoboTwin2Dataset.required_keys + (
        "rel_joint_action",
        "proprioception_joint",
    )

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        start = idx * self.chunk_size
        sample["joint_action"] = self._get_attr_by_idx(start, 'rel_joint_action')
        if not self._actions_only:
            sample["joint_proprio"] = self._get_attr_by_idx(start, 'proprioception_joint')
        return sample
