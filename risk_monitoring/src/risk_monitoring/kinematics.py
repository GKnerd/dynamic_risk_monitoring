from typing import List

import numpy as np
import pinocchio as pin


class RobotModel:
    """
    Forward kinematics of the robot from its URDF: positions and velocities (J(q) q_dot) of named frames, expressed
    in the frame the base pose is given in.
    """

    def __init__(self, robot_description: str, base_pose: np.ndarray, frames: List[str]):
        """
        :param robot_description: URDF text. Meshes are not needed.
        :param base_pose: (4, 4) pose of the robot root in the common frame.
        :param frames: the frames whose motion is computed.
        """
        self.model  = pin.buildModelFromXML(robot_description)
        self.data   = self.model.createData()
        unknown = [name for name in frames if not self.model.existFrame(name)]
        if unknown:
            raise ValueError(f"Frames {unknown} are not in the robot description.")
        self.frames     = frames
        self._frame_ids = [self.model.getFrameId(name) for name in frames]
        self._rotation  = base_pose[:3, :3]
        self._origin    = base_pose[:3, 3]

        joints = [i for i in range(1, self.model.njoints) if self.model.joints[i].nq == 1]
        if len(joints) != self.model.njoints - 1:
            raise ValueError("Only joints with one value (revolute, prismatic) are supported.")
        # Joint names in the order of the configuration vector q
        self.joint_names = [self.model.names[i] for i in joints]
        self._q_columns  = [self.model.joints[i].idx_q for i in joints]
        self._v_columns  = [self.model.joints[i].idx_v for i in joints]

    def frame_motion(self, q: np.ndarray, q_dot: np.ndarray):
        """
        `q`, `q_dot` (K, n): joint positions and velocities in the order of `joint_names`. Returns the positions and
        the linear velocities of the frames, each (K, F, 3).
        """
        positions  = np.empty((len(q), len(self.frames), 3))
        velocities = np.empty_like(positions)
        config, rate = np.zeros(self.model.nq), np.zeros(self.model.nv)
        for k in range(len(q)):
            config[self._q_columns], rate[self._v_columns] = q[k], q_dot[k]
            pin.forwardKinematics(self.model, self.data, config, rate)
            pin.updateFramePlacements(self.model, self.data)
            for f, frame_id in enumerate(self._frame_ids):
                positions[k, f]  = self.data.oMf[frame_id].translation
                velocities[k, f] = pin.getFrameVelocity(self.model, self.data, frame_id,
                                                        pin.LOCAL_WORLD_ALIGNED).linear
        return positions @ self._rotation.T + self._origin, velocities @ self._rotation.T
